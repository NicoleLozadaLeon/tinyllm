"""PyTorch timings for the scoreboard of the TinyLLM project (scenarios S1 to S7).

  python bench_torch.py --trained export/trained/model.pt --scale export/scale_1024x12/model.pt \
                        --corpus data/corpus.txt --device cuda --csv torch_scoreboard.csv
  python bench_torch.py --trained export/trained/model.pt --device cpu --threads 2

Every time is the median of --runs runs after --warmup runs, in milliseconds, with the GPU
synchronized before the clock stops. On CUDA each scenario is timed in eager mode and, when
torch.compile works on the machine, compiled with mode="reduce-overhead".
"""

import argparse
import csv
import statistics
import time

import torch
import torch.nn.functional as F

from model import Config, TinyLLM, allowed_mask

TOP_P = 0.9


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trained", help="model.pt of the trained model (S1, S5, S7)")
    p.add_argument("--scale", help="model.pt of a scaling configuration (S2, S3, S4)")
    p.add_argument("--corpus", help="text file for the tokenizer scenario (S6)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--only", default="S1,S2,S3,S4,S5,S6,S7")
    p.add_argument("--csv")
    return p.parse_args()


def load(path, device):
    ckpt = torch.load(path, map_location="cpu")
    model = TinyLLM(Config(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def median_ms(fn, args, setup=None):
    times = []
    for i in range(args.warmup + args.runs):
        if setup:
            setup()
        sync(args.device)
        t0 = time.perf_counter()
        fn()
        sync(args.device)
        if i >= args.warmup:
            times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times), min(times), max(times)


def sample_top_p(logits, generator=None):
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, order = torch.sort(probs, dim=-1, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    sorted_probs = torch.where(cumulative - sorted_probs < TOP_P, sorted_probs, torch.zeros_like(sorted_probs))
    choice = torch.multinomial(sorted_probs, 1, generator=generator)
    return order.gather(-1, choice)


def variants(fn, args):
    yield "eager", fn
    if args.device == "cuda" and not args.no_compile:
        try:
            compiled = torch.compile(fn, mode="reduce-overhead")
            yield "compiled", compiled
        except Exception as e:
            print(f"  torch.compile unavailable: {e}")


class Results:
    def __init__(self):
        self.rows = []

    def add(self, scenario, case, mode, stats, unit="ms"):
        med, lo, hi = stats
        self.rows.append([scenario, case, mode, f"{med:.4f}", f"{lo:.4f}", f"{hi:.4f}", unit])
        print(f"  {scenario:3s} {case:42s} {mode:9s} median {med:10.4f} {unit}  (min {lo:.4f}, max {hi:.4f})")


def decode_scenario(name, model, batch, context_len, args, res):
    cfg = model.cfg
    context_len = min(context_len, cfg.context)
    prompt = torch.randint(0, cfg.vocab_size, (batch, context_len - 1), device=args.device)
    cache = model.new_cache(batch, args.device)
    model.prefill(prompt, cache)
    token = torch.zeros(batch, 1, dtype=torch.long, device=args.device)

    def reset():
        cache["pos"] = context_len - 1

    def step():
        logits = model.decode_step(token, cache)
        return sample_top_p(logits[:, -1])

    for mode, fn in variants(step, args):
        try:
            res.add(name, f"batch {batch}, context {context_len}", mode, median_ms(fn, args, reset), "ms/token")
        except Exception as e:
            print(f"  {name} {mode} failed: {e}")


def prefill_scenario(model, prompt_len, args, res):
    cfg = model.cfg
    prompt_len = min(prompt_len, cfg.context)
    prompt = torch.randint(0, cfg.vocab_size, (1, prompt_len), device=args.device)
    cache = model.new_cache(1, args.device)
    for mode, fn in variants(lambda: model.prefill(prompt, cache), args):
        try:
            res.add("S3", f"prompt {prompt_len}", mode, median_ms(fn, args), "ms to first token")
        except Exception as e:
            print(f"  S3 {mode} failed: {e}")


def attention_scenario(cfg, n, window, args, res):
    shape = (1, cfg.n_heads, n, cfg.head_dim)
    q, k, v = (torch.randn(shape, device=args.device) for _ in range(3))
    mask = allowed_mask(n, n, 0, window, args.device)

    def full():
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    def banded():
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    fn = full if window == 0 else banded
    label = f"N {n}, " + ("full causal" if window == 0 else f"window {window}")
    for mode, f in variants(fn, args):
        try:
            res.add("S4", label, mode, median_ms(f, args))
        except Exception as e:
            print(f"  S4 {mode} failed: {e}")


def sampling_scenario(vocab, batch, args, res):
    logits = torch.randn(batch, vocab, device=args.device)
    for mode, fn in variants(lambda: sample_top_p(logits), args):
        try:
            res.add("S5", f"top-p {TOP_P}, vocab {vocab}, batch {batch}", mode, median_ms(fn, args))
        except Exception as e:
            print(f"  S5 {mode} failed: {e}")


def tokenizer_scenario(corpus, vocab, args, res):
    try:
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    except ImportError:
        print("  S6 skipped: pip install tokenizers")
        return
    text = open(corpus, encoding="utf-8").read()

    def train():
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        trainer = trainers.BpeTrainer(vocab_size=vocab, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                      show_progress=False)
        tok.train_from_iterator([text], trainer)

    saved = args.runs
    args.runs = min(args.runs, 3)
    res.add("S6", f"HF tokenizers BPE, vocab {vocab}, {len(text) / 1e6:.1f} MB", "cpu", median_ms(train, args))
    args.runs = saved


def serving_scenario(model, clients, prompt_len, new_tokens, args, res):
    cfg = model.cfg
    new_tokens = min(new_tokens, cfg.context // 2)
    prompt_len = min(prompt_len, cfg.context - new_tokens)
    prompts = torch.randint(0, cfg.vocab_size, (clients, prompt_len), device=args.device)

    def generate():
        cache = model.new_cache(clients, args.device)
        logits = model.prefill(prompts, cache)
        for _ in range(new_tokens):
            token = sample_top_p(logits[:, -1])
            logits = model.decode_step(token, cache)

    med, lo, hi = median_ms(generate, args)
    total = clients * new_tokens
    res.add("S7", f"{clients} clients, prompt {prompt_len}, {new_tokens} new tokens", "eager",
            (total / (med / 1e3), total / (hi / 1e3), total / (lo / 1e3)), "tokens/s")


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    only = set(args.only.split(","))
    torch.manual_seed(0)
    res = Results()
    print(f"device {args.device}, threads {torch.get_num_threads()}, torch {torch.__version__}"
          + (f", {torch.cuda.get_device_name()}" if args.device == "cuda" else ""))
    with torch.no_grad():
        trained = load(args.trained, args.device) if args.trained else None
        scale = load(args.scale, args.device) if args.scale else None
        if trained and "S1" in only:
            for ctx in (32, 256):
                decode_scenario("S1", trained, 1, ctx, args, res)
        if scale and "S2" in only:
            for batch in (1, 16):
                decode_scenario("S2", scale, batch, scale.cfg.context, args, res)
        if scale and "S3" in only:
            for n in (512, 2048):
                prefill_scenario(scale, n, args, res)
        if "S4" in only:
            cfg = scale.cfg if scale else Config(d_model=1024, n_heads=16, context=2048)
            for n in (512, 1024, 2048):
                for window in (0, 128):
                    attention_scenario(cfg, n, window, args, res)
        if "S5" in only:
            vocab = trained.cfg.vocab_size if trained else 1024
            for batch in (1, 64):
                sampling_scenario(vocab, batch, args, res)
        if args.corpus and "S6" in only:
            tokenizer_scenario(args.corpus, trained.cfg.vocab_size if trained else 1024, args, res)
        if trained and "S7" in only:
            serving_scenario(trained, 16, 64, 64, args, res)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["scenario", "case", "mode", "median", "min", "max", "unit"])
            w.writerows(res.rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
