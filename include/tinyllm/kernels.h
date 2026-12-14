#pragma once
// One host function per GPU kernel (decision D16): HOST pointers in and out. Inside: allocation,
// copy to the device, the launch, copy back. They return two times: the kernel alone (CUDA events)
// and end to end (copies + kernel, without cudaMalloc). The unit tests compare them with the CPU
// ops; bench_kernels times them (section 6.2.1 of the brief).
#include <cstddef>

#include "tinyllm/engine.h"
#include "tinyllm/sampling.h"

namespace tinyllm {

struct KernelTimes {
  float kernelMs = 0.f;
  float endToEndMs = 0.f;
};

KernelTimes gpuLayerNorm(const float* x, const float* g, const float* b, int rows, int d, float* y, Variant v);
// epilogue: 0 y = xW^T + b, 1 y = gelu(xW^T + b), 2 y += xW^T + b (y is read too)
KernelTimes gpuLinear(const float* x, const float* W, const float* bias, int rows, int in, int out, float* y,
                      int epilogue, Variant v);
KernelTimes gpuGelu(float* x, size_t n);
KernelTimes gpuCausalConv(const float* xn, const float* W, const float* b, int rows, int d, int width, float* y);
// one sequence: q [n][d], K and V [heads][n][headDim]
KernelTimes gpuAttentionPrefill(const float* q, const float* K, const float* V, int n, int nHeads, int headDim,
                                int window, float* out, Variant v);
// batch of requests: q [batch][d]; K and V [batch][heads][context][headDim]; positions[b] = last key
KernelTimes gpuAttentionDecode(const float* q, const float* K, const float* V, const int* positions, int batch,
                               int nHeads, int headDim, int context, int window, float* out, Variant v);
// Naive: copies the logits back and samples on the CPU. Opt: samples on the GPU, copies the ids.
KernelTimes gpuSample(const float* logits, int rows, int vocab, const SamplingParams* params, const float* u,
                      int* tokens, Variant v);

}  // namespace tinyllm
