# Reference code (PyTorch)

The PyTorch side of the TinyLLM project: the model your engine must match, its training, the export
of the weights and of the reference outputs, and the PyTorch timings for the scoreboard. Everything
runs on Colab (T4) or on a CPU.

```
pip install torch numpy tokenizers
```

## 1. Your tokens

Encode the corpus with **your** tokenizer and write the token IDs as flat little-endian `uint16`
arrays: `data/train.bin` and `data/val.bin` (for example, the last 10 % of the corpus for
validation). In C++, write the `std::vector<uint16_t>` with `fwrite`; in NumPy,
`np.asarray(ids, dtype="<u2").tofile("data/train.bin")`.

## 2. Train

```
python train.py --data data --out run1 --vocab-size 1024
```

The defaults are the starting configuration of the brief (d_model 256, 6 layers, 4 heads,
context 256, conv width 4, no window) and a budget of 3000 steps of 32 × 256 tokens. Every option
can be changed (`--steps`, `--d-model`, `--layers`, `--window`, `--lr`, `--amp` …). The script
writes `run1/ckpt.pt` at every evaluation, `run1/losses.csv` (train and validation loss, learning
rate, time, tokens seen) and `run1/config.json`. If Colab disconnects, run the same command with
`--resume`. Keep `run1/` on Google Drive.

## 3. Export

```
python export.py --ckpt run1/ckpt.pt --prompts data/val.bin --out export/trained
python export.py --random --d-model 1024 --layers 12 --heads 16 --context 2048 --out export/scale_1024x12
python export.py --format
```

Each export directory holds `weights.bin` (the format printed by `--format`), `model.pt` (the same
weights for PyTorch) and `reference.json`: for prompts of 1, 8, 32, 128 tokens and the full
context, the prompt's token IDs, the logits of its last position, and its first greedy tokens
(at most 50) computed with the KV cache. Your engine reads `weights.bin` and is tested against
`reference.json`.

## 4. PyTorch timings

```
python bench_torch.py --trained export/trained/model.pt --scale export/scale_1024x12/model.pt \
                      --corpus data/corpus.txt --device cuda --csv torch_scoreboard.csv
python bench_torch.py --trained export/trained/model.pt --device cpu --threads 2
```

It times the scenarios S1 to S7 of the scoreboard (medians after a warm-up, the GPU synchronized
before the clock stops), in eager mode and, on CUDA, with `torch.compile(mode="reduce-overhead")`
when it works. `--only S1,S4` runs a subset. Read the code before comparing: your engine must do
the same work for the comparison to be fair.

## The model in short

`model.py` is the specification. `TinyLLM.forward` is the full forward pass; `prefill` and
`decode_step` are the same computation with a KV cache (and, for the convolution, the last
`conv_width − 1` normalized inputs of each layer), which is what your engine does at inference.
