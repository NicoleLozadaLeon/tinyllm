# TinyLLM: inference engine in C++ / CUDA

A small language model trained with PyTorch (`reference/`) and served by our own engine:
byte-level BPE tokenizer (CPU-seq, CPU-mt, GPU), forward pass with KV cache (CPU-seq, CPU-mt,
GPU-naive, GPU-opt), sampling (greedy, temperature, top-k, top-p) and a concurrent server with
continuous batching.

## Build

```bash
cmake -S . -B build && cmake --build build -j          # CPU only: .cu files compiled as C++ (cuda_compat.h)
cmake -S . -B build-gpu -DUSE_CUDA=ON && cmake --build build-gpu -j   # real CUDA (default arch 75 = T4)
bash run_all_tests.sh                                   # CPU build + ctest, TSan, GPU build + compute-sanitizer
```

## Layout

| Path | Contents |
|---|---|
| `include/tinyllm/` | public headers: tokenizer, weights, ops, engine, sampling, kernels, server, util |
| `src/tokenizer/` | BPE: `bpe_cpu.cpp` (seq), `bpe_mt.cpp` (threads), `bpe_gpu.cu` |
| `src/engine/` | weights loader, CPU ops and engine, GPU kernels (naive / opt), GPU engine, kernel wrappers |
| `src/sampling/` | CPU sampler and GPU sampling kernel |
| `src/server/` | request queue, scheduler with continuous batching, metrics |
| `apps/` | `tok_train`, `tok_encode`, `generate`, `serve_demo`, `bench_*` |
| `tests/` | `test_tokenizer`, `test_kernels`, `test_sampling`, `test_reference`, `test_server` |
| `reference/` | PyTorch model, training, export, PyTorch baselines (given), helpers |
| `tools/` | corpus download, plots, scoreboard, environment |
| `notebooks/` | `make_notebook.py` writes the Colab notebook |
| `results/` | CSV files of the measurements |
| `report/` | report and figures |

## Reproduce on Colab

Open `notebooks/tinyllm_colab.ipynb` (T4 runtime) and run the cells H1-H14 in order. Data,
checkpoints and exports live on Google Drive (`MyDrive/tinyllm`), not in git.

## Environment variables

| Variable | Use |
|---|---|
| `TINYLLM_EXPORT` | export folder for `test_reference` (one subfolder per export) |
| `TINYLLM_REF` | exports to test, default `start_random,trained` |
| `TINYLLM_CPU_MAX_PROMPT` | CPU engines skip longer prompts in `test_reference` (default 256) |
| `TINYLLM_CORPUS` | whole-corpus check in `test_tokenizer` |
| `TINYLLM_MACHINE` | machine label in the CSV files |
