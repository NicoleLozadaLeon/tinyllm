// Every GPU kernel (naive and opt) against its CPU version, on small odd sizes (they also run on
// the CPU emulation). Prints max_abs_err for each case.
#include "check.h"
#include "tinyllm/kernels.h"
#include "tinyllm/ops.h"

using namespace tinyllm;
using check::randomVector;

namespace {

const char* nameOf(Variant v) {
  return v == Variant::Naive ? "naive" : "opt";
}

void expectClose(const std::vector<float>& gpu, const std::vector<float>& cpu, float tol, const std::string& what) {
  const float err = check::maxAbsDiff(gpu.data(), cpu.data(), cpu.size());
  const float scale = std::max(1.f, check::maxAbs(cpu.data(), cpu.size()));
  check::expect(err <= tol * scale, what + "  max_abs_err " + check::fmt("%.2e", err));
}

void testLayerNorm(Variant v) {
  for (int d : {96, 256, 1000}) {
    const int rows = 7;
    const auto x = randomVector(rows * d, 1, 3.f), g = randomVector(d, 2), b = randomVector(d, 3);
    std::vector<float> cpu(rows * d), gpu(rows * d);
    cpu::layerNorm(x.data(), g.data(), b.data(), rows, d, cpu.data(), nullptr);
    gpuLayerNorm(x.data(), g.data(), b.data(), rows, d, gpu.data(), v);
    expectClose(gpu, cpu, 1e-5f, std::string("layerNorm ") + nameOf(v) + " d=" + std::to_string(d));
  }
}

void testLinear(Variant v) {
  const struct { int rows, in, out; } shapes[] = {{1, 64, 48}, {3, 96, 130}, {4, 33, 17}, {7, 64, 200}, {70, 96, 130}};
  for (const auto& s : shapes) {
    const auto x = randomVector(s.rows * s.in, 4), W = randomVector(s.out * s.in, 5, 0.1f), b = randomVector(s.out, 6);
    const auto y0 = randomVector(s.rows * s.out, 7);
    for (int epilogue : {0, 1, 2}) {
      std::vector<float> cpu(s.rows * s.out), gpu = y0;
      cpu::linear(x.data(), W.data(), b.data(), s.rows, s.in, s.out, cpu.data(), nullptr);
      if (epilogue == 1) cpu::gelu(cpu.data(), cpu.size(), nullptr);
      if (epilogue == 2) cpu::addInPlace(cpu.data(), y0.data(), cpu.size());
      gpuLinear(x.data(), W.data(), b.data(), s.rows, s.in, s.out, gpu.data(), epilogue, v);
      expectClose(gpu, cpu, 1e-5f,
                  std::string("linear ") + nameOf(v) + " " + std::to_string(s.rows) + "x" + std::to_string(s.in) + "->" +
                      std::to_string(s.out) + " epilogue " + std::to_string(epilogue));
    }
  }
}

// the intermediate GEMM steps of bench_kernels --only linear-steps (shapes that are not multiples
// of the 16 or 64 tiles, to cover the edges)
void testLinearSteps() {
  const struct { int rows, in, out; } shapes[] = {{5, 64, 48}, {17, 33, 70}, {70, 96, 130}};
  for (const auto& s : shapes) {
    const auto x = randomVector(s.rows * s.in, 14), W = randomVector(s.out * s.in, 15, 0.1f), b = randomVector(s.out, 16);
    const auto y0 = randomVector(s.rows * s.out, 17);
    for (int epilogue : {0, 1, 2}) {
      std::vector<float> cpu(s.rows * s.out);
      cpu::linear(x.data(), W.data(), b.data(), s.rows, s.in, s.out, cpu.data(), nullptr);
      if (epilogue == 1) cpu::gelu(cpu.data(), cpu.size(), nullptr);
      if (epilogue == 2) cpu::addInPlace(cpu.data(), y0.data(), cpu.size());
      for (int step = 0; step < kLinearSteps; ++step) {
        std::vector<float> gpu = y0;
        gpuLinearStep(x.data(), W.data(), b.data(), s.rows, s.in, s.out, gpu.data(), epilogue, step);
        expectClose(gpu, cpu, 1e-5f,
                    "linear step " + std::to_string(step) + " " + std::to_string(s.rows) + "x" + std::to_string(s.in) +
                        "->" + std::to_string(s.out) + " epilogue " + std::to_string(epilogue));
      }
    }
  }
}

void testGeluAndConv() {
  auto x = randomVector(1000, 8, 2.f);
  std::vector<float> cpu = x;
  cpu::gelu(cpu.data(), cpu.size(), nullptr);
  gpuGelu(x.data(), x.size());
  expectClose(x, cpu, 1e-6f, "gelu");

  const int rows = 9, d = 40, width = 4;
  const auto xn = randomVector(rows * d, 9), W = randomVector(d * width, 10), b = randomVector(d, 11);
  std::vector<float> c(rows * d), g(rows * d);
  cpu::causalConv(xn.data(), W.data(), b.data(), rows, d, width, c.data());
  gpuCausalConv(xn.data(), W.data(), b.data(), rows, d, width, g.data());
  expectClose(g, c, 1e-6f, "causal conv (prefill)");
}

void testAttentionPrefill(Variant v) {
  const int heads = 2, hd = 64, d = heads * hd;
  for (int n : {1, 5, 37, 70}) {
    for (int window : {0, 8}) {
      const auto q = randomVector(n * d, 12), K = randomVector(n * d, 13), V = randomVector(n * d, 14);
      std::vector<float> cpu(n * d), gpu(n * d);
      cpu::attention(q.data(), d, K.data(), V.data(), n, n, 0, heads, hd, window, cpu.data(), nullptr);
      gpuAttentionPrefill(q.data(), K.data(), V.data(), n, heads, hd, window, gpu.data(), v);
      expectClose(gpu, cpu, 1e-5f, std::string("attention prefill ") + nameOf(v) + " n=" + std::to_string(n) +
                                       " window=" + std::to_string(window));
    }
  }
}

// flash attention v1 and v2 (v2 is Opt for heads <= 64; v1 is still used for larger heads), on
// head sizes 32 and 64 and on more than one block of 64 queries
void testAttentionSteps() {
  for (int hd : {32, 64}) {
    const int heads = 2, d = heads * hd;
    for (int n : {1, 37, 70, 130}) {
      for (int window : {0, 8, 100}) {
        const auto q = randomVector(n * d, 18), K = randomVector(n * d, 19), V = randomVector(n * d, 20);
        std::vector<float> cpu(n * d);
        cpu::attention(q.data(), d, K.data(), V.data(), n, n, 0, heads, hd, window, cpu.data(), nullptr);
        for (int step = 1; step < kAttentionSteps; ++step) {
          std::vector<float> gpu(n * d);
          gpuAttentionPrefillStep(q.data(), K.data(), V.data(), n, heads, hd, window, gpu.data(), step);
          expectClose(gpu, cpu, 1e-5f, "attention step " + std::to_string(step) + " hd=" + std::to_string(hd) +
                                           " n=" + std::to_string(n) + " window=" + std::to_string(window));
        }
      }
    }
  }
}

void testAttentionDecode(Variant v) {
  const int heads = 2, hd = 64, d = heads * hd, context = 80, batch = 3;
  const std::vector<int> positions = {0, 33, 79};
  const auto q = randomVector(batch * d, 15);
  const auto K = randomVector(static_cast<size_t>(batch) * context * d, 16);
  const auto V = randomVector(static_cast<size_t>(batch) * context * d, 17);
  for (int window : {0, 8}) {
    std::vector<float> cpu(batch * d), gpu(batch * d);
    for (int b = 0; b < batch; ++b) {
      const size_t off = static_cast<size_t>(b) * context * d;
      cpu::attention(q.data() + b * d, d, K.data() + off, V.data() + off, context, 1, positions[b], heads, hd, window,
                     cpu.data() + b * d, nullptr);
    }
    gpuAttentionDecode(q.data(), K.data(), V.data(), positions.data(), batch, heads, hd, context, window, gpu.data(), v);
    expectClose(gpu, cpu, 1e-5f, std::string("attention decode ") + nameOf(v) + " window=" + std::to_string(window));
  }
}

void testSampling() {
  const int rows = 24, vocab = 1024;
  const auto logits = randomVector(static_cast<size_t>(rows) * vocab, 18, 2.f);
  std::vector<SamplingParams> params(rows);
  std::vector<float> u(rows);
  for (int r = 0; r < rows; ++r) {
    params[r] = r % 4 == 0 ? SamplingParams{} : SamplingParams{false, 0.5f + 0.1f * (r % 5), r % 3 == 0 ? 50 : 0,
                                                                r % 2 ? 0.9f : 1.f};
    u[r] = (r * 0.37f) - static_cast<int>(r * 0.37f);
  }
  std::vector<int> cpu(rows), naive(rows), opt(rows);
  for (int r = 0; r < rows; ++r) cpu[r] = sampleToken(logits.data() + static_cast<size_t>(r) * vocab, vocab, params[r], u[r]);
  gpuSample(logits.data(), rows, vocab, params.data(), u.data(), naive.data(), Variant::Naive);
  gpuSample(logits.data(), rows, vocab, params.data(), u.data(), opt.data(), Variant::Opt);
  check::expect(naive == cpu, "sampling naive (CPU after the copy) = CPU");
  int same = 0;
  for (int r = 0; r < rows; ++r) same += opt[r] == cpu[r];
  // the GPU sums in another order: a u right on a boundary may pick the neighbour
  check::expect(same >= rows - 1, "sampling opt (GPU) = CPU on " + std::to_string(same) + "/" + std::to_string(rows) + " rows");
}

}  // namespace

int main() {
  std::printf("GPU backend: %s\n", gpuIsEmulated() ? "CPU emulation" : gpuName().c_str());
  for (Variant v : {Variant::Naive, Variant::Opt}) {
    testLayerNorm(v);
    testLinear(v);
    testAttentionPrefill(v);
    testAttentionDecode(v);
  }
  testLinearSteps();
  testAttentionSteps();
  testGeluAndConv();
  testSampling();
  return check::failures();
}
