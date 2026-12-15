| Scenario | Case | Ours (best impl) | Torch-GPU | Torch-compiled | Torch-GPU / ours |
|---|---|---|---|---|---|
| S1 | batch 1, context 32 | 0.5078 ms/token (gpu-opt) | 4.907 | 2.927 | 9.66x |
| S1 | batch 1, context 256 | 0.5766 ms/token (gpu-opt) | 7.806 | 2.118 | 13.54x |
| S2 | batch 1, context 2048 | 5.963 ms/token (gpu-opt) | 9.821 | 15.53 | 1.65x |
| S2 | batch 16, context 2048 | 39.46 ms/token (gpu-opt) | 42.1 | 42.11 | 1.07x |
| S3 | prompt 512 | 104.8 ms to first token (gpu-opt) | 52.23 | 51.89 | 0.50x |
| S3 | prompt 2048 | 480.2 ms to first token (gpu-opt) | 248.6 | 241.5 | 0.52x |
| S4 | N 512, full causal | 0.3917 ms (gpu-opt) | 0.3826 | 0.4569 | 0.98x |
| S4 | N 512, window 128 | 0.2874 ms (gpu-opt) | 0.4684 | 0.6734 | 1.63x |
| S4 | N 1024, full causal | 1.24 ms (gpu-opt) | 0.7468 | 1.002 | 0.60x |
| S4 | N 1024, window 128 | 0.4066 ms (gpu-opt) | 1.419 | 1.663 | 3.49x |
| S4 | N 2048, full causal | 4.328 ms (gpu-opt) | 2.761 | 3.565 | 0.64x |
| S4 | N 2048, window 128 | 0.8156 ms (gpu-opt) | 6.322 | 6.673 | 7.75x |
| S5 | top-p 0.9, vocab 1024, batch 1 | 0.04674 ms (gpu-opt) | 0.3914 | 0.2831 | 8.37x |
| S5 | top-p 0.9, vocab 1024, batch 64 | 0.08069 ms (gpu-opt) | 0.5539 | 0.2956 | 6.86x |
| S6 | HF tokenizers BPE, vocab 1024, 2.1 MB | 276.2 ms (bpe-gpu) | 1343 | - | 4.86x |
| S7 | 16 clients, prompt 64, 64 new tokens | 6640 tokens/s (gpu-opt) | 2853 | - | 2.33x |
