#include <algorithm>
#include <cmath>
#include <vector>

#include "tinyllm/ops.h"

namespace tinyllm::cpu {

namespace {

// runs fn over [0, n) on the pool, or inline when there is no pool
template <class Fn>
void forRange(ThreadPool* pool, size_t n, Fn fn) {
  if (pool) {
    pool->parallelFor(n, [&](size_t begin, size_t end, int) { fn(begin, end); });
  } else {
    fn(0, n);
  }
}

}  // namespace

void embed(const Weights& w, const int* ids, const int* positions, int rows, float* x) {
  const int d = w.cfg.dModel;
  for (int r = 0; r < rows; ++r) {
    const float* tok = w.tokEmb + static_cast<size_t>(ids[r]) * d;
    const float* pos = w.posEmb + static_cast<size_t>(positions ? positions[r] : r) * d;
    for (int c = 0; c < d; ++c) x[static_cast<size_t>(r) * d + c] = tok[c] + pos[c];
  }
}

void layerNorm(const float* x, const float* gamma, const float* beta, int rows, int d, float* y, ThreadPool* pool) {
  forRange(pool, rows, [&](size_t begin, size_t end) {
    for (size_t r = begin; r < end; ++r) {
      const float* xr = x + r * d;
      double sum = 0;
      for (int c = 0; c < d; ++c) sum += xr[c];
      const double mean = sum / d;
      double var = 0;
      for (int c = 0; c < d; ++c) var += (xr[c] - mean) * (xr[c] - mean);
      const float inv = static_cast<float>(1.0 / std::sqrt(var / d + 1e-5));
      const float m = static_cast<float>(mean);
      for (int c = 0; c < d; ++c) y[r * d + c] = (xr[c] - m) * inv * gamma[c] + beta[c];
    }
  });
}

void linear(const float* x, const float* W, const float* bias, int rows, int in, int out, float* y, ThreadPool* pool) {
  // Each part owns a range of output features. Rows go 4 at a time so that every row of W read
  // from memory is used 4 times while it is in L1.
  forRange(pool, out, [&](size_t oBegin, size_t oEnd) {
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
      const float* x0 = x + static_cast<size_t>(r) * in;
      const float* x1 = x0 + in;
      const float* x2 = x1 + in;
      const float* x3 = x2 + in;
      for (size_t o = oBegin; o < oEnd; ++o) {
        const float* wr = W + o * in;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int i = 0; i < in; ++i) {
          const float wv = wr[i];
          s0 += x0[i] * wv;
          s1 += x1[i] * wv;
          s2 += x2[i] * wv;
          s3 += x3[i] * wv;
        }
        const float b = bias ? bias[o] : 0.f;
        y[static_cast<size_t>(r) * out + o] = s0 + b;
        y[static_cast<size_t>(r + 1) * out + o] = s1 + b;
        y[static_cast<size_t>(r + 2) * out + o] = s2 + b;
        y[static_cast<size_t>(r + 3) * out + o] = s3 + b;
      }
    }
    for (; r < rows; ++r) {
      const float* xr = x + static_cast<size_t>(r) * in;
      for (size_t o = oBegin; o < oEnd; ++o) {
        const float* wr = W + o * in;
        float s = 0;
        for (int i = 0; i < in; ++i) s += xr[i] * wr[i];
        y[static_cast<size_t>(r) * out + o] = s + (bias ? bias[o] : 0.f);
      }
    }
  });
}

void gelu(float* x, size_t n, ThreadPool* pool) {
  forRange(pool, n, [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) x[i] = 0.5f * x[i] * (1.f + std::erf(x[i] * 0.70710678118654752f));
  });
}

void addInPlace(float* x, const float* y, size_t n) {
  for (size_t i = 0; i < n; ++i) x[i] += y[i];
}

void causalConv(const float* xn, const float* W, const float* b, int rows, int d, int width, float* y) {
  for (int t = 0; t < rows; ++t) {
    for (int c = 0; c < d; ++c) {
      float s = b[c];
      for (int j = 0; j < width; ++j) {
        const int src = t - (width - 1) + j;
        if (src >= 0) s += W[c * width + j] * xn[static_cast<size_t>(src) * d + c];
      }
      y[static_cast<size_t>(t) * d + c] = s;
    }
  }
}

void convHistory(const float* xn, int rows, int d, int width, float* history) {
  for (int j = 0; j < width - 1; ++j) {
    const int src = rows - (width - 1) + j;
    for (int c = 0; c < d; ++c) history[j * d + c] = src >= 0 ? xn[static_cast<size_t>(src) * d + c] : 0.f;
  }
}

void convStep(const float* xnew, float* history, const float* W, const float* b, int d, int width, float* y) {
  for (int c = 0; c < d; ++c) {
    float s = b[c];
    for (int j = 0; j < width - 1; ++j) s += W[c * width + j] * history[j * d + c];
    s += W[c * width + width - 1] * xnew[c];
    y[c] = s;
    for (int j = 0; j + 1 < width - 1; ++j) history[j * d + c] = history[(j + 1) * d + c];
    if (width > 1) history[(width - 2) * d + c] = xnew[c];
  }
}

void attention(const float* q, int qStride, const float* K, const float* V, int context, int rows, int firstPos,
               int nHeads, int headDim, int window, float* out, ThreadPool* pool) {
  const float scale = 1.f / std::sqrt(static_cast<float>(headDim));
  const int d = nHeads * headDim;
  forRange(pool, static_cast<size_t>(rows) * nHeads, [&](size_t begin, size_t end) {
    std::vector<float> score(context);
    for (size_t task = begin; task < end; ++task) {
      const int h = static_cast<int>(task % nHeads);
      const int r = static_cast<int>(task / nHeads);
      const int qPos = firstPos + r;
      const int first = window > 0 ? std::max(0, qPos - window + 1) : 0;
      const float* qv = q + static_cast<size_t>(r) * qStride + h * headDim;
      const float* Kh = K + static_cast<size_t>(h) * context * headDim;
      const float* Vh = V + static_cast<size_t>(h) * context * headDim;

      float maxScore = -INFINITY;
      for (int k = first; k <= qPos; ++k) {
        const float* kr = Kh + static_cast<size_t>(k) * headDim;
        float s = 0;
        for (int i = 0; i < headDim; ++i) s += qv[i] * kr[i];
        score[k] = s * scale;
        maxScore = std::max(maxScore, score[k]);
      }
      float sum = 0;
      for (int k = first; k <= qPos; ++k) {
        score[k] = std::exp(score[k] - maxScore);
        sum += score[k];
      }
      float* o = out + static_cast<size_t>(r) * d + h * headDim;
      std::fill(o, o + headDim, 0.f);
      for (int k = first; k <= qPos; ++k) {
        const float p = score[k] / sum;
        const float* vr = Vh + static_cast<size_t>(k) * headDim;
        for (int i = 0; i < headDim; ++i) o[i] += p * vr[i];
      }
    }
  });
}

}  // namespace tinyllm::cpu
