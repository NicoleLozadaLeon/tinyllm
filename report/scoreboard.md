| Scenario | Case | Ours (best impl) | Torch-GPU | Torch-compiled | Torch-GPU / ours |
|---|---|---|---|---|---|
| S1 | batch 1, context 32 | 0.5207 ms/token (gpu-opt) | 4.907 | 2.927 | 9.42x |
| S1 | batch 1, context 256 | 0.5829 ms/token (gpu-opt) | 7.806 | 2.118 | 13.39x |
| S2 | batch 1, context 2048 | 5.778 ms/token (gpu-opt) | 9.821 | 15.53 | 1.70x |
| S2 | batch 16, context 2048 | 35.84 ms/token (gpu-opt) | 42.1 | 42.11 | 1.17x |
| S3 | prompt 512 | 126.7 ms to first token (gpu-opt) | 52.23 | 51.89 | 0.41x |
| S3 | prompt 2048 | 966.3 ms to first token (gpu-opt) | 248.6 | 241.5 | 0.26x |
| S4 | N 512, full causal | 4.657 ms (gpu-opt) | 0.3826 | 0.4569 | 0.08x |
| S4 | N 512, window 128 | 2.167 ms (gpu-opt) | 0.4684 | 0.6734 | 0.22x |
| S4 | N 1024, full causal | 12.63 ms (gpu-opt) | 0.7468 | 1.002 | 0.06x |
| S4 | N 1024, window 128 | 3.715 ms (gpu-opt) | 1.419 | 1.663 | 0.38x |
| S4 | N 2048, full causal | 48.12 ms (gpu-opt) | 2.761 | 3.565 | 0.06x |
| S4 | N 2048, window 128 | 7.626 ms (gpu-opt) | 6.322 | 6.673 | 0.83x |
| S5 | top-p 0.9, vocab 1024, batch 1 | 0.0561 ms (gpu-opt) | 0.3914 | 0.2831 | 6.98x |
| S5 | top-p 0.9, vocab 1024, batch 64 | 0.08602 ms (gpu-opt) | 0.5539 | 0.2956 | 6.44x |
| S6 | HF tokenizers BPE, vocab 1024, 2.1 MB | 281.4 ms (bpe-gpu) | 1343 | - | 4.77x |
| S7 | 16 clients, prompt 64, 64 new tokens | 6178 tokens/s (gpu-opt) | 2853 | - | 2.17x |
