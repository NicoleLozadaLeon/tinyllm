// GPU-opt kernels. Each one is a step of section 12 of the plan (O1..O7):
//   O1+O2+O3  linear: tiled GEMM in shared memory (corner turning of W), 4x4 outputs per thread,
//             fused epilogue (bias + GELU, or bias + residual add)
//   O4        linear with <= 4 rows (decode): one warp per output feature, coalesced reads of W
//   O5        attention prefill: flash attention, online softmax, skips tiles outside the band
//             (v1: 16 query rows per block; v2: 64 rows per block with register tiles, used for heads <= 64)
//   O6        attention decode: 8 warps split the keys, then merge their softmax states
//   O7        LayerNorm: one warp per row, the row stays in registers
#include "cuda_compat.h"
#include "engine/device_math.cuh"
#include "engine/gpu_ops.h"

namespace tinyllm::gpu {

namespace {

// ---------------------------------------------------------------- O7 LayerNorm, one warp per row
constexpr int kLnMaxPerLane = 32;   // d <= 32 * 32 = 1024

__global__ void layerNormWarpKernel(const float* x, const float* g, const float* b, int rows, int d, float* y) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32;
  if (row >= rows) return;   // the whole warp leaves together
  const float* xr = x + static_cast<size_t>(row) * d;
  float v[kLnMaxPerLane];
  float s = 0.f;
UNROLL
  for (int i = 0; i < kLnMaxPerLane; ++i) {
    const int c = lane + 32 * i;
    v[i] = c < d ? xr[c] : 0.f;
    s += v[i];
  }
  const float mean = warpSum(s) / d;
  float var = 0.f;
UNROLL
  for (int i = 0; i < kLnMaxPerLane; ++i) {
    const int c = lane + 32 * i;
    if (c < d) var += (v[i] - mean) * (v[i] - mean);
  }
  const float inv = 1.f / sqrtf(warpSum(var) / d + 1e-5f);
  float* yr = y + static_cast<size_t>(row) * d;
UNROLL
  for (int i = 0; i < kLnMaxPerLane; ++i) {
    const int c = lane + 32 * i;
    if (c < d) yr[c] = (v[i] - mean) * inv * g[c] + b[c];
  }
}

// ---------------------------------------------------------------- O1-O3 tiled GEMM
constexpr int kTileM = 64;   // rows of x per block
constexpr int kTileN = 64;   // output features per block
constexpr int kTileK = 16;
constexpr int kGemmThreads = 256;   // 16 x 16 threads, 4 x 4 outputs each

__device__ inline void storeOutput(float* y, size_t i, float v, int epilogue) {
  if (epilogue == kGelu) {
    y[i] = geluOf(v);
  } else if (epilogue == kAccumulate) {
    y[i] += v;
  } else {
    y[i] = v;
  }
}

__global__ void gemmKernel(const float* x, const float* W, const float* bias, int rows, int in, int out, float* y,
                           int epilogue) {
  // +1 column: the stores of the transposed tiles do not hit the same bank
  __shared__ float xs[kTileK][kTileM + 1];
  __shared__ float ws[kTileK][kTileN + 1];
  const int t = threadIdx.x;
  const int tx = t % 16, ty = t / 16;
  const int rowBase = blockIdx.y * kTileM, colBase = blockIdx.x * kTileN;
  float acc[4][4] = {};

  for (int k0 = 0; k0 < in; k0 += kTileK) {
    // each thread loads 4 elements of each tile; consecutive threads read consecutive k (coalesced)
    for (int l = 0; l < 4; ++l) {
      const int idx = t + l * kGemmThreads;
      const int r = idx / kTileK, k = idx % kTileK;
      const int gr = rowBase + r, gk = k0 + k;
      xs[k][r] = gr < rows && gk < in ? x[static_cast<size_t>(gr) * in + gk] : 0.f;
      const int go = colBase + r;   // W is [out][in]: the tile of W is read by rows and stored transposed
      ws[k][r] = go < out && gk < in ? W[static_cast<size_t>(go) * in + gk] : 0.f;
    }
    __syncthreads();
UNROLL
    for (int k = 0; k < kTileK; ++k) {
      float a[4], w[4];
UNROLL
      for (int i = 0; i < 4; ++i) a[i] = xs[k][ty + 16 * i];
UNROLL
      for (int j = 0; j < 4; ++j) w[j] = ws[k][tx + 16 * j];
UNROLL
      for (int i = 0; i < 4; ++i)
UNROLL
        for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * w[j];
    }
    __syncthreads();
  }
  // interleaved outputs: for a fixed (i, j) the 16 tx of a half-warp write 16 consecutive columns
  for (int i = 0; i < 4; ++i) {
    const int r = rowBase + ty + 16 * i;
    if (r >= rows) continue;
    for (int j = 0; j < 4; ++j) {
      const int o = colBase + tx + 16 * j;
      if (o < out) storeOutput(y, static_cast<size_t>(r) * out + o, acc[i][j] + (bias ? bias[o] : 0.f), epilogue);
    }
  }
}

// ---------------------------------------------------------------- intermediate GEMM steps
// Only for measuring the optimizations one at a time (bench_kernels --only linear-steps):
//   step 1 (O1): 16x16 tiles in shared memory, one output per thread. The tile of W is stored as it
//                is read ([out][k]), so in the inner loop the 16 tx of a half-warp read ws[tx][k],
//                16 floats apart: 16 addresses on only 2 banks (8-way bank conflict).
//   step 2 (O2): the same, with corner turning: the tile of W is stored transposed ([k][out], one
//                column of padding), so the inner loop reads consecutive floats (no conflict).
// gemmKernel above is step 3 (64x64 tiles, 4x4 outputs per thread in registers) and, with the
// fused epilogue, step 4 (= GPU-opt).
constexpr int kStepTile = 16;

__global__ void gemmTiled16Kernel(const float* x, const float* W, const float* bias, int rows, int in, int out,
                                  float* y, int cornerTurning) {
  __shared__ float xs[kStepTile][kStepTile];       // [row][k]
  __shared__ float ws[kStepTile][kStepTile];       // step 1: [out][k], no padding
  __shared__ float wt[kStepTile][kStepTile + 1];   // step 2: [k][out], +1 column for the transposed stores
  const int tx = threadIdx.x % kStepTile, ty = threadIdx.x / kStepTile;
  const int r = blockIdx.y * kStepTile + ty;       // output row of this thread
  const int o = blockIdx.x * kStepTile + tx;       // output feature of this thread
  const int oLoad = blockIdx.x * kStepTile + ty;   // row of W this thread loads
  float acc = 0.f;
  for (int k0 = 0; k0 < in; k0 += kStepTile) {
    const int gk = k0 + tx;   // consecutive tx read consecutive k: coalesced
    xs[ty][tx] = r < rows && gk < in ? x[static_cast<size_t>(r) * in + gk] : 0.f;
    const float wv = oLoad < out && gk < in ? W[static_cast<size_t>(oLoad) * in + gk] : 0.f;
    if (cornerTurning) {
      wt[tx][ty] = wv;
    } else {
      ws[ty][tx] = wv;
    }
    __syncthreads();
    if (cornerTurning) {   // the same branch for the whole block
UNROLL
      for (int k = 0; k < kStepTile; ++k) acc += xs[ty][k] * wt[k][tx];
    } else {
UNROLL
      for (int k = 0; k < kStepTile; ++k) acc += xs[ty][k] * ws[tx][k];
    }
    __syncthreads();
  }
  if (r < rows && o < out) y[static_cast<size_t>(r) * out + o] = acc + (bias ? bias[o] : 0.f);
}

// ---------------------------------------------------------------- O4 GEMV for decode
constexpr int kGemvRows = 4;

__global__ void gemvKernel(const float* x, const float* W, const float* bias, int rows, int in, int out, float* y,
                           int epilogue) {
  const int o = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32;
  if (o >= out) return;   // whole warp
  const float* wr = W + static_cast<size_t>(o) * in;
  float acc[kGemvRows] = {};
  for (int k = lane; k < in; k += 32) {   // the 32 lanes read 32 consecutive floats of the row
    const float wv = wr[k];
UNROLL
    for (int r = 0; r < kGemvRows; ++r) {
      if (r < rows) acc[r] += x[static_cast<size_t>(r) * in + k] * wv;
    }
  }
UNROLL
  for (int r = 0; r < kGemvRows; ++r) {
    if (r < rows) {   // rows is the same for the whole warp
      const float s = warpSum(acc[r]);
      if (lane == 0) storeOutput(y, static_cast<size_t>(r) * out + o, s + (bias ? bias[o] : 0.f), epilogue);
    }
  }
}

// ---------------------------------------------------------------- O5 flash attention (prefill)
constexpr int kFlashRows = 16;          // query rows per block (4 per warp)
constexpr int kFlashKeys = 32;          // keys per tile: one per lane
constexpr int kFlashThreads = 128;
constexpr int kDimsPerLane = kMaxHeadDim / 32;

__device__ inline bool allowed(int qPos, int k, int window) {
  return k <= qPos && (window == 0 || qPos - k < window);
}

__global__ void flashAttentionKernel(const float* q, int qStride, const float* K, const float* V, int n, int headDim,
                                     int context, int window, int d, float* out) {
  __shared__ float qs[kFlashRows][kMaxHeadDim];
  __shared__ float ks[kFlashKeys][kMaxHeadDim + 1];
  __shared__ float vs[kFlashKeys][kMaxHeadDim];
  const int h = blockIdx.y;
  const int q0 = blockIdx.x * kFlashRows;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const float scale = 1.f / sqrtf(static_cast<float>(headDim));
  const float* Kh = K + static_cast<size_t>(h) * context * headDim;
  const float* Vh = V + static_cast<size_t>(h) * context * headDim;

  for (int i = threadIdx.x; i < kFlashRows * headDim; i += blockDim.x) {
    const int r = i / headDim, e = i % headDim;
    qs[r][e] = q0 + r < n ? q[static_cast<size_t>(q0 + r) * qStride + h * headDim + e] : 0.f;
  }

  float m[4], l[4], acc[4][kDimsPerLane];
  for (int r = 0; r < 4; ++r) {
    m[r] = -INFINITY;
    l[r] = 0.f;
    for (int e = 0; e < kDimsPerLane; ++e) acc[r][e] = 0.f;
  }

  // only the key tiles that touch the band of this block of queries
  const int lastQuery = imin(q0 + kFlashRows, n) - 1;
  const int firstKey = window > 0 ? imax(0, q0 - window + 1) : 0;
  for (int k0 = firstKey / kFlashKeys * kFlashKeys; k0 <= lastQuery; k0 += kFlashKeys) {
    __syncthreads();   // the previous tile is no longer used (and qs is ready the first time)
    for (int i = threadIdx.x; i < kFlashKeys * headDim; i += blockDim.x) {
      const int j = i / headDim, e = i % headDim;
      const bool inside = k0 + j < n;
      ks[j][e] = inside ? Kh[static_cast<size_t>(k0 + j) * headDim + e] : 0.f;
      vs[j][e] = inside ? Vh[static_cast<size_t>(k0 + j) * headDim + e] : 0.f;
    }
    __syncthreads();

    for (int r = 0; r < 4; ++r) {
      const int row = warp * 4 + r;
      const int qPos = q0 + row;
      if (qPos >= n) continue;   // the same for the whole warp
      const int key = k0 + lane;
      const bool ok = key < n && allowed(qPos, key, window);
      float s = -INFINITY;
      if (ok) {
        s = 0.f;
        for (int e = 0; e < headDim; ++e) s += qs[row][e] * ks[lane][e];
        s *= scale;
      }
      const float tileMax = warpMax(s);
      if (tileMax == -INFINITY) continue;   // no allowed key in this tile for this row
      const float newM = fmaxf(m[r], tileMax);
      const float p = ok ? expf(s - newM) : 0.f;
      const float correction = expf(m[r] - newM);   // 0 the first time (m = -inf)
      l[r] = l[r] * correction + warpSum(p);
      for (int e = 0; e < kDimsPerLane; ++e) acc[r][e] *= correction;
      for (int j = 0; j < kFlashKeys; ++j) {
        const float pj = __shfl_sync(0xffffffffu, p, j);
        for (int e = 0; e < kDimsPerLane; ++e) {
          const int dim = lane + 32 * e;
          if (dim < headDim) acc[r][e] += pj * vs[j][dim];
        }
      }
      m[r] = newM;
    }
  }

  for (int r = 0; r < 4; ++r) {
    const int qPos = q0 + warp * 4 + r;
    if (qPos >= n) continue;
    for (int e = 0; e < kDimsPerLane; ++e) {
      const int dim = lane + 32 * e;
      if (dim < headDim) out[static_cast<size_t>(qPos) * d + h * headDim + dim] = acc[r][e] / l[r];
    }
  }
}

// ---------------------------------------------------------------- O5b flash attention v2 (prefill)
// The kernel above gives every K/V tile to only 16 query rows and does two warp reductions per
// row and per tile of 32 keys: little reuse of K and V (section 6.3 of the report). This version
// tiles attention like the GEMM: 64 query rows per block, 256 threads as 16 x 16, and every thread
// owns 4 rows x 2 keys of the scores and 4 rows x 4 dims of the output in registers.
//   S = Q K^T    4x2 register tile per thread (rows ty + 16 i, keys tx + 16 c: conflict-free reads)
//   softmax      online, per row; the 16 threads of a row are one half-warp: xor shuffles 8, 4, 2, 1
//   O += P V     P goes through shared memory; 4x4 register tile per thread (dims tx + 16 c)
// Shared memory: Q 64x65 + K 32x65 + V 32x64 + P 64x33 floats = 41.5 KB (< 48 KB static), so it
// serves head dimensions <= 64 (all our models); larger heads keep the kernel above.
constexpr int kF2Rows = 64;
constexpr int kF2Keys = 32;
constexpr int kF2Dim = 64;
constexpr int kF2Threads = 256;

__device__ inline float halfWarpMax(float v) {   // over the 16 lanes of a half-warp
  for (int offset = 8; offset > 0; offset /= 2) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  return v;
}

__device__ inline float halfWarpSum(float v) {
  for (int offset = 8; offset > 0; offset /= 2) v += __shfl_xor_sync(0xffffffffu, v, offset);
  return v;
}

__global__ void flashAttention2Kernel(const float* q, int qStride, const float* K, const float* V, int n,
                                      int headDim, int context, int window, int d, float* out) {
  __shared__ float qs[kF2Rows][kF2Dim + 1];
  __shared__ float ks[kF2Keys][kF2Dim + 1];
  __shared__ float vs[kF2Keys][kF2Dim];
  __shared__ float ps[kF2Rows][kF2Keys + 1];
  const int h = blockIdx.y;
  const int q0 = blockIdx.x * kF2Rows;
  const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  const float scale = 1.f / sqrtf(static_cast<float>(headDim));
  const float* Kh = K + static_cast<size_t>(h) * context * headDim;
  const float* Vh = V + static_cast<size_t>(h) * context * headDim;

  for (int i = threadIdx.x; i < kF2Rows * kF2Dim; i += kF2Threads) {
    const int r = i / kF2Dim, e = i % kF2Dim;
    qs[r][e] = q0 + r < n && e < headDim ? q[static_cast<size_t>(q0 + r) * qStride + h * headDim + e] : 0.f;
  }

  float m[4], l[4], acc[4][4];
UNROLL
  for (int i = 0; i < 4; ++i) {
    m[i] = -INFINITY;
    l[i] = 0.f;
UNROLL
    for (int c = 0; c < 4; ++c) acc[i][c] = 0.f;
  }

  const int lastQuery = imin(q0 + kF2Rows, n) - 1;
  const int firstKey = window > 0 ? imax(0, q0 - window + 1) : 0;
  for (int k0 = firstKey / kF2Keys * kF2Keys; k0 <= lastQuery; k0 += kF2Keys) {
    __syncthreads();   // ks, vs and ps of the previous tile are no longer read (qs is ready the first time)
    for (int i = threadIdx.x; i < kF2Keys * kF2Dim; i += kF2Threads) {
      const int j = i / kF2Dim, e = i % kF2Dim;
      const bool inside = k0 + j < n && e < headDim;
      ks[j][e] = inside ? Kh[static_cast<size_t>(k0 + j) * headDim + e] : 0.f;
      vs[j][e] = inside ? Vh[static_cast<size_t>(k0 + j) * headDim + e] : 0.f;
    }
    __syncthreads();

    float s[4][2] = {};
    for (int e = 0; e < headDim; ++e) {
      float a[4], b[2];
UNROLL
      for (int i = 0; i < 4; ++i) a[i] = qs[ty + 16 * i][e];
UNROLL
      for (int c = 0; c < 2; ++c) b[c] = ks[tx + 16 * c][e];
UNROLL
      for (int i = 0; i < 4; ++i)
UNROLL
        for (int c = 0; c < 2; ++c) s[i][c] += a[i] * b[c];
    }

UNROLL
    for (int i = 0; i < 4; ++i) {
      const int row = ty + 16 * i;
      const int qPos = q0 + row;
      float tileMax = -INFINITY;
UNROLL
      for (int c = 0; c < 2; ++c) {
        const int key = k0 + tx + 16 * c;
        const bool ok = qPos < n && key < n && allowed(qPos, key, window);
        s[i][c] = ok ? s[i][c] * scale : -INFINITY;
        tileMax = fmaxf(tileMax, s[i][c]);
      }
      tileMax = halfWarpMax(tileMax);   // every lane of the row gets the same value
      const float newM = fmaxf(m[i], tileMax);
      float rowSum = 0.f;
UNROLL
      for (int c = 0; c < 2; ++c) {
        const float p = s[i][c] == -INFINITY ? 0.f : expf(s[i][c] - newM);
        ps[row][tx + 16 * c] = p;
        rowSum += p;
      }
      rowSum = halfWarpSum(rowSum);
      const float correction = newM == -INFINITY ? 1.f : expf(m[i] - newM);   // 0 the first time
      l[i] = l[i] * correction + rowSum;
UNROLL
      for (int c = 0; c < 4; ++c) acc[i][c] *= correction;
      m[i] = newM;
    }
    __syncthreads();

    for (int j = 0; j < kF2Keys; ++j) {
      float p[4], v[4];
UNROLL
      for (int i = 0; i < 4; ++i) p[i] = ps[ty + 16 * i][j];
UNROLL
      for (int c = 0; c < 4; ++c) v[c] = vs[j][tx + 16 * c];
UNROLL
      for (int i = 0; i < 4; ++i)
UNROLL
        for (int c = 0; c < 4; ++c) acc[i][c] += p[i] * v[c];
    }
  }

UNROLL
  for (int i = 0; i < 4; ++i) {
    const int qPos = q0 + ty + 16 * i;
    if (qPos >= n || l[i] == 0.f) continue;
UNROLL
    for (int c = 0; c < 4; ++c) {
      const int dim = tx + 16 * c;
      if (dim < headDim) out[static_cast<size_t>(qPos) * d + h * headDim + dim] = acc[i][c] / l[i];
    }
  }
}

// ---------------------------------------------------------------- O6 attention decode
constexpr int kDecodeWarps = 8;

__global__ void attentionDecodeOptKernel(const float* q, int qStride, const float* kvLayer, size_t slotStride,
                                         const int* slots, const int* positions, int nHeads, int headDim, int context,
                                         int window, float* out) {
  __shared__ float qv[kMaxHeadDim];
  __shared__ float warpM[kDecodeWarps], warpL[kDecodeWarps];
  __shared__ float warpAcc[kDecodeWarps][kMaxHeadDim];
  const int b = blockIdx.x / nHeads, h = blockIdx.x % nHeads;
  const int d = nHeads * headDim;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const float* K = kvLayer + slots[b] * slotStride + static_cast<size_t>(h) * context * headDim;
  const float* V = K + static_cast<size_t>(context) * d;
  const int pos = positions[b];
  const int first = window > 0 ? imax(0, pos - window + 1) : 0;
  const float scale = 1.f / sqrtf(static_cast<float>(headDim));
  for (int e = threadIdx.x; e < headDim; e += blockDim.x) qv[e] = q[static_cast<size_t>(b) * qStride + h * headDim + e];
  __syncthreads();

  float m = -INFINITY, l = 0.f, acc[kDimsPerLane] = {};
  // warp w takes the tiles of 32 keys w, w + 8, w + 16, ...
  for (int k0 = first + warp * 32; k0 <= pos; k0 += kDecodeWarps * 32) {
    const int key = k0 + lane;
    const bool ok = key <= pos;
    float s = -INFINITY;
    if (ok) {
      s = 0.f;
      const float* kr = K + static_cast<size_t>(key) * headDim;
      for (int e = 0; e < headDim; ++e) s += qv[e] * kr[e];
      s *= scale;
    }
    const float newM = fmaxf(m, warpMax(s));
    const float p = ok ? expf(s - newM) : 0.f;
    const float correction = expf(m - newM);
    l = l * correction + warpSum(p);
    for (int e = 0; e < kDimsPerLane; ++e) acc[e] *= correction;
    for (int j = 0; j < 32; ++j) {
      const float pj = __shfl_sync(0xffffffffu, p, j);
      if (k0 + j > pos) break;   // the same for every lane
      const float* vr = V + static_cast<size_t>(k0 + j) * headDim;
      for (int e = 0; e < kDimsPerLane; ++e) {
        const int dim = lane + 32 * e;
        if (dim < headDim) acc[e] += pj * vr[dim];
      }
    }
    m = newM;
  }
  if (lane == 0) {
    warpM[warp] = m;
    warpL[warp] = l;
  }
  for (int e = 0; e < kDimsPerLane; ++e) {
    const int dim = lane + 32 * e;
    if (dim < headDim) warpAcc[warp][dim] = acc[e];
  }
  __syncthreads();
  // merge the 8 partial softmax states (warps without keys have m = -inf and weigh 0)
  for (int dim = threadIdx.x; dim < headDim; dim += blockDim.x) {
    float M = -INFINITY;
    for (int w = 0; w < kDecodeWarps; ++w) M = fmaxf(M, warpM[w]);
    float L = 0.f, o = 0.f;
    for (int w = 0; w < kDecodeWarps; ++w) {
      if (warpM[w] == -INFINITY) continue;
      const float c = expf(warpM[w] - M);
      L += warpL[w] * c;
      o += warpAcc[w][dim] * c;
    }
    out[static_cast<size_t>(b) * d + h * headDim + dim] = o / L;
  }
}

}  // namespace

void layerNormOpt(const float* x, const float* g, const float* b, int rows, int d, float* y) {
  if (d > 32 * kLnMaxPerLane) {
    layerNormNaive(x, g, b, rows, d, y);
    return;
  }
  launch(layerNormWarpKernel, dim3(blocksFor(static_cast<size_t>(rows) * 32)), dim3(kBlock), x, g, b, rows, d, y);
}

void linearOpt(const float* x, const float* W, const float* bias, int rows, int in, int out, float* y, int epilogue) {
  if (rows <= kGemvRows) {
    launch(gemvKernel, dim3(blocksFor(static_cast<size_t>(out) * 32)), dim3(kBlock), x, W, bias, rows, in, out, y,
           epilogue);
  } else {
    const dim3 grid((out + kTileN - 1) / kTileN, (rows + kTileM - 1) / kTileM);
    launch(gemmKernel, grid, dim3(kGemmThreads), x, W, bias, rows, in, out, y, epilogue);
  }
}

void linearTiled16(const float* x, const float* W, const float* bias, int rows, int in, int out, float* y,
                   bool cornerTurning) {
  const dim3 grid((out + kStepTile - 1) / kStepTile, (rows + kStepTile - 1) / kStepTile);
  launch(gemmTiled16Kernel, grid, dim3(kStepTile * kStepTile), x, W, bias, rows, in, out, y, cornerTurning ? 1 : 0);
}

void linearGemm64(const float* x, const float* W, const float* bias, int rows, int in, int out, float* y,
                  int epilogue) {
  const dim3 grid((out + kTileN - 1) / kTileN, (rows + kTileM - 1) / kTileM);
  launch(gemmKernel, grid, dim3(kGemmThreads), x, W, bias, rows, in, out, y, epilogue);
}

void attentionPrefillFlash16(const float* q, int qStride, const float* K, const float* V, int n, int nHeads,
                             int headDim, int context, int window, float* out) {
  const dim3 grid((n + kFlashRows - 1) / kFlashRows, nHeads);
  launch(flashAttentionKernel, grid, dim3(kFlashThreads), q, qStride, K, V, n, headDim, context, window,
         nHeads * headDim, out);
}

void attentionPrefillOpt(const float* q, int qStride, const float* K, const float* V, int n, int nHeads, int headDim,
                         int context, int window, float* out) {
  if (headDim > kF2Dim) {   // the 41.5 KB of shared memory of v2 serve heads up to 64
    attentionPrefillFlash16(q, qStride, K, V, n, nHeads, headDim, context, window, out);
    return;
  }
  const dim3 grid((n + kF2Rows - 1) / kF2Rows, nHeads);
  launch(flashAttention2Kernel, grid, dim3(kF2Threads), q, qStride, K, V, n, headDim, context, window,
         nHeads * headDim, out);
}

void attentionDecodeOpt(const float* q, int qStride, const float* kvLayer, size_t slotStride, const int* slots,
                        const int* positions, int batch, int nHeads, int headDim, int context, int window, float* out) {
  launch(attentionDecodeOptKernel, dim3(batch * nHeads), dim3(kDecodeWarps * 32), q, qStride, kvLayer, slotStride,
         slots, positions, nHeads, headDim, context, window, out);
}

}  // namespace tinyllm::gpu
