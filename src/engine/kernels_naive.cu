// GPU-naive kernels: the first correct version of every operation, one thread per output.
// Also the kernels that both variants share (embed, conv, KV store, elementwise).
#include "cuda_compat.h"
#include "engine/device_math.cuh"
#include "engine/gpu_ops.h"

namespace tinyllm::gpu {

namespace {

__global__ void embedKernel(const float* tokEmb, const float* posEmb, const int* ids, const int* positions, int rows,
                            int d, float* x) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(rows) * d) return;
  const int r = static_cast<int>(i / d), c = static_cast<int>(i % d);
  const int p = positions ? positions[r] : r;
  x[i] = tokEmb[static_cast<size_t>(ids[r]) * d + c] + posEmb[static_cast<size_t>(p) * d + c];
}

// one thread per (t, c): 4 reads of global memory per output
__global__ void causalConvKernel(const float* xn, const float* W, const float* b, int rows, int d, int width, float* y) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(rows) * d) return;
  const int t = static_cast<int>(i / d), c = static_cast<int>(i % d);
  float s = b[c];
  for (int j = 0; j < width; ++j) {
    const int src = t - (width - 1) + j;
    if (src >= 0) s += W[c * width + j] * xn[static_cast<size_t>(src) * d + c];
  }
  y[i] = s;
}

__global__ void saveConvHistoryKernel(const float* xn, int rows, int d, int width, float* history) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (width - 1) * d) return;
  const int j = i / d, c = i % d;
  const int src = rows - (width - 1) + j;
  history[i] = src >= 0 ? xn[static_cast<size_t>(src) * d + c] : 0.f;
}

// one thread per (request, channel): it owns that channel of that slot's history, so no race
__global__ void convStepKernel(const float* xn, float* histLayer, size_t histStride, const int* slots, int batch,
                               const float* W, const float* b, int d, int width, float* y) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= batch * d) return;
  const int r = i / d, c = i % d;
  float* hist = histLayer + slots[r] * histStride;
  const float xnew = xn[i];
  float s = b[c];
  for (int j = 0; j < width - 1; ++j) s += W[c * width + j] * hist[j * d + c];
  s += W[c * width + width - 1] * xnew;
  for (int j = 0; j + 1 < width - 1; ++j) hist[j * d + c] = hist[(j + 1) * d + c];
  if (width > 1) hist[(width - 2) * d + c] = xnew;
  y[i] = s;
}

__global__ void geluKernel(float* x, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] = geluOf(x[i]);
}

__global__ void addKernel(float* x, const float* y, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] += y[i];
}

__global__ void storeKvKernel(const float* qkv, int rows, const int* slots, int fixedSlot, const int* positions,
                              int nHeads, int headDim, int context, size_t slotStride, float* kvLayer) {
  const int d = nHeads * headDim;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(rows) * d) return;
  const int r = static_cast<int>(i / d), c = static_cast<int>(i % d);
  const int h = c / headDim, e = c % headDim;
  const int slot = slots ? slots[r] : fixedSlot;
  const int p = positions ? positions[r] : r;
  float* K = kvLayer + slot * slotStride;
  float* V = K + static_cast<size_t>(context) * d;
  const size_t dst = (static_cast<size_t>(h) * context + p) * headDim + e;
  K[dst] = qkv[static_cast<size_t>(r) * 3 * d + d + c];
  V[dst] = qkv[static_cast<size_t>(r) * 3 * d + 2 * d + c];
}

// one block per row; two block reductions (mean, then variance)
__global__ void layerNormKernel(const float* x, const float* g, const float* b, int d, float* y) {
  __shared__ float partial[kBlock];
  const float* xr = x + static_cast<size_t>(blockIdx.x) * d;
  float* yr = y + static_cast<size_t>(blockIdx.x) * d;
  float s = 0.f;
  for (int c = threadIdx.x; c < d; c += blockDim.x) s += xr[c];
  const float mean = blockSum(s, partial) / d;
  float v = 0.f;
  for (int c = threadIdx.x; c < d; c += blockDim.x) v += (xr[c] - mean) * (xr[c] - mean);
  const float inv = 1.f / sqrtf(blockSum(v, partial) / d + 1e-5f);
  for (int c = threadIdx.x; c < d; c += blockDim.x) yr[c] = (xr[c] - mean) * inv * g[c] + b[c];
}

// one thread per output (r, o): each thread reads a whole row of W (no reuse, no coalescing)
__global__ void linearKernel(const float* x, const float* W, const float* bias, int rows, int in, int out, float* y) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(rows) * out) return;
  const int r = static_cast<int>(i / out), o = static_cast<int>(i % out);
  const float* xr = x + static_cast<size_t>(r) * in;
  const float* wr = W + static_cast<size_t>(o) * in;
  float s = bias ? bias[o] : 0.f;
  for (int k = 0; k < in; ++k) s += xr[k] * wr[k];
  y[i] = s;
}

__device__ inline bool allowedKey(int qPos, int k, int window) {
  return k <= qPos && (window == 0 || qPos - k < window);
}

// scores[h][i][j] = q_i . k_j / sqrt(hd), or -inf outside the causal / window band
__global__ void scoresKernel(const float* q, int qStride, const float* K, int n, int nHeads, int headDim, int context,
                             int window, float* scores) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(nHeads) * n * n) return;
  const int h = static_cast<int>(i / (static_cast<size_t>(n) * n));
  const int qi = static_cast<int>(i / n % n), kj = static_cast<int>(i % n);
  float s = -INFINITY;
  if (allowedKey(qi, kj, window)) {
    const float* qv = q + static_cast<size_t>(qi) * qStride + h * headDim;
    const float* kv = K + (static_cast<size_t>(h) * context + kj) * headDim;
    s = 0.f;
    for (int e = 0; e < headDim; ++e) s += qv[e] * kv[e];
    s *= 1.f / sqrtf(static_cast<float>(headDim));
  }
  scores[i] = s;
}

// one block per row of scores: P = softmax(row), in place
__global__ void softmaxKernel(float* scores, int n) {
  __shared__ float partial[kBlock];
  float* row = scores + static_cast<size_t>(blockIdx.x) * n;
  float m = -INFINITY;
  for (int j = threadIdx.x; j < n; j += blockDim.x) m = fmaxf(m, row[j]);
  m = blockMax(m, partial);
  float s = 0.f;
  for (int j = threadIdx.x; j < n; j += blockDim.x) {
    const float p = expf(row[j] - m);   // exp(-inf) = 0 for masked keys
    row[j] = p;
    s += p;
  }
  const float inv = 1.f / blockSum(s, partial);
  for (int j = threadIdx.x; j < n; j += blockDim.x) row[j] *= inv;
}

// out[i][h*hd + e] = sum_j P[h][i][j] V[h][j][e]; one thread per output
__global__ void pvKernel(const float* scores, const float* V, int n, int nHeads, int headDim, int context, float* out) {
  const int d = nHeads * headDim;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(n) * d) return;
  const int qi = static_cast<int>(i / d), c = static_cast<int>(i % d);
  const int h = c / headDim, e = c % headDim;
  const float* p = scores + (static_cast<size_t>(h) * n + qi) * n;
  const float* Vh = V + static_cast<size_t>(h) * context * headDim;
  float acc = 0.f;
  for (int j = 0; j <= qi; ++j) acc += p[j] * Vh[static_cast<size_t>(j) * headDim + e];
  out[i] = acc;
}

// one block per (request, head): scores in shared memory, block max / sum, then P V
__global__ void attentionDecodeKernel(const float* q, int qStride, const float* kvLayer, size_t slotStride,
                                      const int* slots, const int* positions, int nHeads, int headDim, int context,
                                      int window, float* out) {
  __shared__ float score[kMaxContext];
  __shared__ float partial[kBlock];
  const int b = blockIdx.x / nHeads, h = blockIdx.x % nHeads;
  const int d = nHeads * headDim;
  const float* K = kvLayer + slots[b] * slotStride + static_cast<size_t>(h) * context * headDim;
  const float* V = K + static_cast<size_t>(context) * d;
  const float* qv = q + static_cast<size_t>(b) * qStride + h * headDim;
  const int pos = positions[b];
  const int first = window > 0 ? imax(0, pos - window + 1) : 0;
  const float scale = 1.f / sqrtf(static_cast<float>(headDim));

  float m = -INFINITY;
  for (int k = first + threadIdx.x; k <= pos; k += blockDim.x) {
    float s = 0.f;
    for (int e = 0; e < headDim; ++e) s += qv[e] * K[static_cast<size_t>(k) * headDim + e];
    score[k] = s * scale;
    m = fmaxf(m, score[k]);
  }
  m = blockMax(m, partial);
  float sum = 0.f;
  for (int k = first + threadIdx.x; k <= pos; k += blockDim.x) {
    score[k] = expf(score[k] - m);
    sum += score[k];
  }
  const float inv = 1.f / blockSum(sum, partial);   // ends with __syncthreads: every score is written
  for (int e = threadIdx.x; e < headDim; e += blockDim.x) {
    float acc = 0.f;
    for (int k = first; k <= pos; ++k) acc += score[k] * V[static_cast<size_t>(k) * headDim + e];
    out[static_cast<size_t>(b) * d + h * headDim + e] = acc * inv;
  }
}

}  // namespace

void embed(const float* tokEmb, const float* posEmb, const int* ids, const int* positions, int rows, int d, float* x) {
  launch(embedKernel, dim3(blocksFor(static_cast<size_t>(rows) * d)), dim3(kBlock), tokEmb, posEmb, ids, positions,
         rows, d, x);
}

void causalConv(const float* xn, const float* W, const float* b, int rows, int d, int width, float* y) {
  launch(causalConvKernel, dim3(blocksFor(static_cast<size_t>(rows) * d)), dim3(kBlock), xn, W, b, rows, d, width, y);
}

void saveConvHistory(const float* xn, int rows, int d, int width, float* history) {
  if (width < 2) return;
  launch(saveConvHistoryKernel, dim3(blocksFor(static_cast<size_t>(width - 1) * d)), dim3(kBlock), xn, rows, d, width,
         history);
}

void convStep(const float* xn, float* histLayer, size_t histStride, const int* slots, int batch, const float* W,
              const float* b, int d, int width, float* y) {
  launch(convStepKernel, dim3(blocksFor(static_cast<size_t>(batch) * d)), dim3(kBlock), xn, histLayer, histStride,
         slots, batch, W, b, d, width, y);
}

void gelu(float* x, size_t n) {
  launch(geluKernel, dim3(blocksFor(n)), dim3(kBlock), x, n);
}

void add(float* x, const float* y, size_t n) {
  launch(addKernel, dim3(blocksFor(n)), dim3(kBlock), x, y, n);
}

void storeKv(const float* qkv, int rows, const int* slots, int fixedSlot, const int* positions, int nHeads,
             int headDim, int context, size_t slotStride, float* kvLayer) {
  const size_t n = static_cast<size_t>(rows) * nHeads * headDim;
  launch(storeKvKernel, dim3(blocksFor(n)), dim3(kBlock), qkv, rows, slots, fixedSlot, positions, nHeads, headDim,
         context, slotStride, kvLayer);
}

void layerNormNaive(const float* x, const float* g, const float* b, int rows, int d, float* y) {
  launch(layerNormKernel, dim3(rows), dim3(kBlock), x, g, b, d, y);
}

void linearNaive(const float* x, const float* W, const float* bias, int rows, int in, int out, float* y) {
  launch(linearKernel, dim3(blocksFor(static_cast<size_t>(rows) * out)), dim3(kBlock), x, W, bias, rows, in, out, y);
}

void attentionPrefillNaive(const float* q, int qStride, const float* K, const float* V, int n, int nHeads,
                           int headDim, int context, int window, float* scores, float* out) {
  const size_t s = static_cast<size_t>(nHeads) * n * n;
  launch(scoresKernel, dim3(blocksFor(s)), dim3(kBlock), q, qStride, K, n, nHeads, headDim, context, window, scores);
  launch(softmaxKernel, dim3(nHeads * n), dim3(kBlock), scores, n);
  launch(pvKernel, dim3(blocksFor(static_cast<size_t>(n) * nHeads * headDim)), dim3(kBlock), static_cast<const float*>(scores),
         V, n, nHeads, headDim, context, out);
}

void attentionDecodeNaive(const float* q, int qStride, const float* kvLayer, size_t slotStride, const int* slots,
                          const int* positions, int batch, int nHeads, int headDim, int context, int window,
                          float* out) {
  launch(attentionDecodeKernel, dim3(batch * nHeads), dim3(kBlock), q, qStride, kvLayer, slotStride, slots, positions,
         nHeads, headDim, context, window, out);
}

}  // namespace tinyllm::gpu
