"""Train the TinyLLM reference model on token IDs produced by your tokenizer.

Input: a directory with train.bin and val.bin, each a flat array of little-endian uint16 token IDs
(write them from your tokenizer's output). Output, in --out: ckpt.pt (resumable), losses.csv and
config.json.

  python train.py --data data/ --out run1 --vocab-size 1024
  python train.py --data data/ --out run1 --vocab-size 1024 --resume     # after a disconnection
"""

import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch

from model import Config, TinyLLM


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--vocab-size", type=int, required=True)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--context", type=int, default=256)
    p.add_argument("--conv-width", type=int, default=4)
    p.add_argument("--window", type=int, default=0)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--amp", action="store_true", help="FP16 autocast on CUDA (faster on a T4)")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_tokens(path, vocab_size):
    tokens = np.fromfile(path, dtype="<u2")
    assert tokens.size > 0, f"{path} is empty"
    assert tokens.max() < vocab_size, f"{path} has token {tokens.max()} >= vocab size {vocab_size}"
    return torch.from_numpy(tokens.astype(np.int64))


def get_batch(tokens, batch, context, device, generator):
    starts = torch.randint(0, tokens.numel() - context - 1, (batch,), generator=generator)
    x = torch.stack([tokens[s:s + context] for s in starts])
    y = torch.stack([tokens[s + 1:s + 1 + context] for s in starts])
    return x.to(device), y.to(device)


def learning_rate(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate(model, tokens, args, generator):
    model.eval()
    losses = []
    for _ in range(args.eval_batches):
        x, y = get_batch(tokens, args.batch, args.context, args.device, generator)
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp and args.device == "cuda"):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    train = load_tokens(os.path.join(args.data, "train.bin"), args.vocab_size)
    val = load_tokens(os.path.join(args.data, "val.bin"), args.vocab_size)
    for name, t in (("train", train), ("val", val)):
        assert t.numel() > args.context + 1, f"{name}.bin needs more than {args.context + 1} tokens"

    cfg = Config(args.vocab_size, args.d_model, args.layers, args.heads, args.context, args.conv_width, args.window)
    model = TinyLLM(cfg).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and args.device == "cuda")
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    start_step = 0
    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=args.device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        print(f"resumed at step {start_step}")

    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**cfg.to_dict(), "train_args": vars(args)}, f, indent=2)
    print(f"{model.num_parameters() / 1e6:.2f} M parameters, {train.numel()} train tokens, "
          f"{val.numel()} val tokens, device {args.device}")

    generator = torch.Generator().manual_seed(args.seed + start_step)
    eval_generator = torch.Generator()
    log_path = os.path.join(args.out, "losses.csv")
    new_log = not (args.resume and os.path.exists(log_path))
    log = open(log_path, "w" if new_log else "a", newline="")
    writer = csv.writer(log)
    if new_log:
        writer.writerow(["step", "train_loss", "val_loss", "lr", "elapsed_s", "tokens_seen"])

    model.train()
    started = time.time()
    running = 0.0
    count = 0
    for step in range(start_step, args.steps):
        lr = learning_rate(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(train, args.batch, args.context, args.device, generator)
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp and args.device == "cuda"):
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        running += loss.item()
        count += 1

        done = step + 1
        if done % args.eval_every == 0 or done == args.steps:
            eval_generator.manual_seed(args.seed)
            val_loss = evaluate(model, val, args, eval_generator)
            train_loss = running / count
            running = 0.0
            count = 0
            elapsed = time.time() - started
            writer.writerow([done, f"{train_loss:.4f}", f"{val_loss:.4f}", f"{lr:.6f}", f"{elapsed:.1f}",
                             done * args.batch * args.context])
            log.flush()
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": done,
                        "config": cfg.to_dict()}, ckpt_path)
            print(f"step {done:5d}  train {train_loss:.4f}  val {val_loss:.4f}  lr {lr:.2e}  {elapsed:.0f} s")
    log.close()


if __name__ == "__main__":
    main()
