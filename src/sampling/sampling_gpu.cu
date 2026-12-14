// GPU sampling (O9): one block of 1024 threads per row of logits (vocab <= 1024).
//   max + sum reductions (ec2/08) -> bitonic sort in shared memory (ec2/12) -> inclusive scan of the
//   sorted probabilities (ec2/09) -> top-k / top-p cut -> the first kept token whose cumulative
//   probability is > u * kept mass. The same rule as sampleToken() on the CPU.
#include "cuda_compat.h"
#include "engine/device_math.cuh"
#include "engine/gpu_ops.h"
#include "tinyllm/tokenizer.h"

namespace tinyllm::gpu {

namespace {

constexpr int kSortSize = kMaxVocab;   // 1024 = one element per thread

// a comes before b: higher probability first, then the smaller id (like std::stable_sort on the CPU)
__device__ inline bool before(float pa, int ia, float pb, int ib) {
  return pa > pb || (pa == pb && ia < ib);
}

__global__ void sampleKernel(const float* logits, int vocab, const SamplingParams* params, const float* u, int* tokens) {
  __shared__ float prob[kSortSize];
  __shared__ int id[kSortSize];
  __shared__ float partial[kSortSize];
  __shared__ int lastKept;
  __shared__ int chosen;
  const int t = threadIdx.x;
  const int row = blockIdx.x;
  const SamplingParams p = params[row];
  const float* lr = logits + static_cast<size_t>(row) * vocab;

  if (p.greedy || p.temperature <= 0.f) {   // the same branch for the whole block
    prob[t] = t < vocab ? lr[t] : -INFINITY;
    id[t] = t;
    __syncthreads();
    for (int stride = kSortSize / 2; stride > 0; stride /= 2) {   // argmax, smallest id on ties
      if (t < stride && before(prob[t + stride], id[t + stride], prob[t], id[t])) {
        prob[t] = prob[t + stride];
        id[t] = id[t + stride];
      }
      __syncthreads();
    }
    if (t == 0) tokens[row] = id[0];
    return;
  }

  // softmax numerators exp((l - max) / T); the normalization cancels in the rule below
  const float scaled = t < vocab ? lr[t] / p.temperature : -INFINITY;
  const float m = blockMax(scaled, partial);
  prob[t] = t < vocab ? expf(scaled - m) : 0.f;
  id[t] = t;
  __syncthreads();

  // bitonic sort of 1024 (probability desc, id asc)
  for (int k = 2; k <= kSortSize; k *= 2) {
    for (int j = k / 2; j > 0; j /= 2) {
      const int other = t ^ j;
      if (other > t) {
        const bool up = (t & k) == 0;
        const bool swap = up ? before(prob[other], id[other], prob[t], id[t])
                             : before(prob[t], id[t], prob[other], id[other]);
        if (swap) {
          const float tp = prob[t];
          prob[t] = prob[other];
          prob[other] = tp;
          const int ti = id[t];
          id[t] = id[other];
          id[other] = ti;
        }
      }
      __syncthreads();
    }
  }

  // inclusive scan of the probabilities inside top-k (Hillis-Steele)
  const int kept = p.topK > 0 && p.topK < vocab ? p.topK : vocab;
  partial[t] = t < kept ? prob[t] : 0.f;
  __syncthreads();
  for (int offset = 1; offset < kSortSize; offset *= 2) {
    const float add = t >= offset ? partial[t - offset] : 0.f;
    __syncthreads();
    partial[t] += add;
    __syncthreads();
  }
  const float cumulative = partial[t];
  const float keptMass = partial[kept - 1];

  // top-p: keep t while the mass before it is < topP * keptMass (a prefix of the sorted order)
  const bool keep = t < kept && (p.topP >= 1.f || cumulative - prob[t] < p.topP * keptMass);
  if (t == 0) {
    lastKept = 0;
    chosen = kSortSize;
  }
  __syncthreads();
  if (keep) atomicMax(&lastKept, t);
  __syncthreads();
  const float target = u[row] * partial[lastKept];
  if (keep && cumulative > target) atomicMin(&chosen, t);
  __syncthreads();
  if (t == 0) tokens[row] = id[chosen < kSortSize ? chosen : lastKept];
}

}  // namespace

void sampleRows(const float* logits, int rows, int vocab, const SamplingParams* params, const float* u, int* tokens) {
  launch(sampleKernel, dim3(rows), dim3(kSortSize), logits, vocab, params, u, tokens);
}

}  // namespace tinyllm::gpu
