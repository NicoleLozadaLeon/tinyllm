#pragma once
// Device helpers shared by the kernels. Include after cuda_compat.h.
#include <math.h>

// "#pragma unroll" for nvcc; nothing for g++ (it would warn about an unknown pragma)
#ifdef __CUDACC__
#define UNROLL _Pragma("unroll")
#else
#define UNROLL
#endif

namespace tinyllm::gpu {

constexpr int kBlock = 256;   // threads per block of the 1D kernels

__device__ inline float geluOf(float v) {
  return 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
}

// Tree reductions over the whole block in shared memory (ec2/08). Every thread of the block must
// call them; `partial` has blockDim.x elements; blockDim.x is a power of two.
__device__ inline float blockSum(float v, float* partial) {
  const int t = threadIdx.x;
  partial[t] = v;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (t < stride) partial[t] += partial[t + stride];
    __syncthreads();
  }
  const float total = partial[0];
  __syncthreads();   // partial is reused right after
  return total;
}

__device__ inline float blockMax(float v, float* partial) {
  const int t = threadIdx.x;
  partial[t] = v;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (t < stride) partial[t] = fmaxf(partial[t], partial[t + stride]);
    __syncthreads();
  }
  const float total = partial[0];
  __syncthreads();
  return total;
}

// Warp reductions with shuffles (ec2/08): every lane gets the result.
__device__ inline float warpSum(float v) {
  for (int offset = 16; offset > 0; offset /= 2) v += __shfl_xor_sync(0xffffffffu, v, offset);
  return v;
}

__device__ inline float warpMax(float v) {
  for (int offset = 16; offset > 0; offset /= 2) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  return v;
}

inline unsigned blocksFor(size_t n, int block = kBlock) {
  return static_cast<unsigned>((n + block - 1) / block);
}

}  // namespace tinyllm::gpu
