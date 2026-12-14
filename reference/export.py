"""Export TinyLLM weights for your engine, and the reference outputs your tests compare against.

Trained model (from train.py):
  python export.py --ckpt run1/ckpt.pt --prompts data/val.bin --out export/trained
Scaling configuration with random weights (same weights for your engine and for PyTorch):
  python export.py --random --vocab-size 1024 --d-model 1024 --layers 12 --heads 16 \
                   --context 2048 --window 0 --out export/scale_1024x12
  (without --prompts, the reference prompts are random token IDs)

Writes in --out:
  weights.bin       the format printed by `python export.py --format`
  model.pt          the same weights for PyTorch (used by bench_torch.py)
  reference.json    for each prompt: its token IDs, the logits of its last position,
                    and its first 50 greedy tokens (with a KV cache, as your engine does)
"""

import argparse
import json
import os
import struct
import sys

import numpy as np
import torch

from model import WEIGHT_ORDER_DOC, Config, TinyLLM, ordered_tensors

MAGIC = b"TLLM"
VERSION = 1
GREEDY_TOKENS = 50


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--format", action="store_true", help="print the weights file format and exit")
    p.add_argument("--ckpt")
    p.add_argument("--random", action="store_true")
    p.add_argument("--vocab-size", type=int, default=1024)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--context", type=int, default=256)
    p.add_argument("--conv-width", type=int, default=4)
    p.add_argument("--window", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompts", help="uint16 token file to cut the reference prompts from")
    p.add_argument("--prompt-lengths", default="1,8,32,128,max")
    p.add_argument("--out", required="--format" not in sys.argv)
    return p.parse_args()


def build_model(args):
    if args.ckpt:
        ckpt = torch.load(args.ckpt, map_location="cpu")
        model = TinyLLM(Config(**ckpt["config"]))
        model.load_state_dict(ckpt["model"])
        return model
    if not args.random:
        sys.exit("give --ckpt or --random")
    torch.manual_seed(args.seed)
    cfg = Config(args.vocab_size, args.d_model, args.layers, args.heads, args.context, args.conv_width, args.window)
    return TinyLLM(cfg)


def write_weights(model, path):
    cfg = model.cfg
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", VERSION))
        f.write(struct.pack("<7i", cfg.vocab_size, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.context,
                            cfg.conv_width, cfg.window))
        for t in ordered_tensors(model):
            f.write(t.detach().to(torch.float32).contiguous().numpy().astype("<f4").tobytes())


def reference_prompts(args, cfg):
    lengths = [cfg.context if x == "max" else min(int(x), cfg.context) for x in args.prompt_lengths.split(",")]
    rng = np.random.default_rng(args.seed)
    if args.prompts:
        tokens = np.fromfile(args.prompts, dtype="<u2").astype(np.int64)
    else:
        tokens = rng.integers(0, cfg.vocab_size, size=4 * cfg.context + 1)
    prompts = []
    for n in lengths:
        start = int(rng.integers(0, max(1, tokens.size - n)))
        prompts.append(tokens[start:start + n].tolist())
    return prompts


@torch.no_grad()
def main():
    args = parse_args()
    if args.format:
        print(WEIGHT_ORDER_DOC)
        return
    os.makedirs(args.out, exist_ok=True)
    model = build_model(args).eval()
    cfg = model.cfg
    write_weights(model, os.path.join(args.out, "weights.bin"))
    torch.save({"config": cfg.to_dict(), "model": model.state_dict()}, os.path.join(args.out, "model.pt"))

    entries = []
    for prompt in reference_prompts(args, cfg):
        idx = torch.tensor([prompt])
        logits, _ = model(idx)
        greedy = model.generate_greedy(idx, min(GREEDY_TOKENS, cfg.context - len(prompt) + 1))
        entries.append({
            "prompt": prompt,
            "last_logits": [float(v) for v in logits[0, -1]],
            "greedy": greedy[0].tolist(),
        })
    with open(os.path.join(args.out, "reference.json"), "w") as f:
        json.dump({"config": cfg.to_dict(), "entries": entries}, f)
    size = os.path.getsize(os.path.join(args.out, "weights.bin"))
    print(f"{model.num_parameters() / 1e6:.2f} M parameters, weights.bin {size / 1e6:.1f} MB, "
          f"{len(entries)} reference prompts -> {args.out}")


if __name__ == "__main__":
    main()
