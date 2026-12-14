#pragma once
// CPU operations of the model (the exact spec of reference/model.py). They are the CPU-seq and
// CPU-mt engines and the reference of every GPU kernel test. pool == nullptr runs sequentially.
#include <cstddef>

#include "tinyllm/threadpool.h"
#include "tinyllm/weights.h"

namespace tinyllm::cpu {

// x[r] = tokEmb[ids[r]] + posEmb[positions ? positions[r] : r]
void embed(const Weights& w, const int* ids, const int* positions, int rows, float* x);
// (x - mean) / sqrt(var + 1e-5) * gamma + beta, biased variance, per row
void layerNorm(const float* x, const float* gamma, const float* beta, int rows, int d, float* y, ThreadPool* pool);
// y[r][o] = bias[o] + sum_i x[r][i] * W[o][i]   (W is [out][in], like nn.Linear; bias may be nullptr)
void linear(const float* x, const float* W, const float* bias, int rows, int in, int out, float* y, ThreadPool* pool);
// exact GELU: 0.5 x (1 + erf(x / sqrt 2))
void gelu(float* x, size_t n, ThreadPool* pool);
void addInPlace(float* x, const float* y, size_t n);
// prefill conv: y[t][c] = b[c] + sum_j W[c][j] * xn[t - (width-1) + j][c], with xn = 0 before t = 0
void causalConv(const float* xn, const float* W, const float* b, int rows, int d, int width, float* y);
// the last width-1 rows of xn (zeros in front if rows < width-1): the conv history after a prefill
void convHistory(const float* xn, int rows, int d, int width, float* history);
// decode conv: one new normalized row; history (width-1 rows) is shifted by one
void convStep(const float* xnew, float* history, const float* W, const float* b, int d, int width, float* y);
// Attention of `rows` queries at positions firstPos.. over a cache K, V of one sequence, layout
// [head][context][headDim]. Query row r starts at q + r * qStride (q of head h at + h * headDim).
// Key k is allowed for query position p if k <= p and (window == 0 or p - k < window).
void attention(const float* q, int qStride, const float* K, const float* V, int context, int rows, int firstPos,
               int nHeads, int headDim, int window, float* out, ThreadPool* pool);

}  // namespace tinyllm::cpu
