// Kernel by kernel (section 6.2.1): every operation on CPU-seq, CPU-mt, GPU-naive and GPU-opt, for
// several sizes. GPU rows have two scopes: "kernel" (CUDA events) and "e2e" (copies + kernel).
//   ./build-gpu/bench_kernels --only linear,attention --sizes 1,8,32,128,512,2048 --d 1024 \
//       --impls cpu-seq,cpu-mt,gpu-naive,gpu-opt --runs 10 --csv results/bench_kernels.csv
// Ops: layernorm, linear (shapes qkv, proj, fc1, fc2, unembed), gelu, conv, attention (prefill,
// size = sequence length), attention-decode (size = context, --batch), sample (size = batch),
// linear-steps (the GEMM one optimization at a time: naive, 16x16 tiles, corner turning, 64x64 + 4x4, fused epilogue),
// attention-steps (naive, flash v1 with 16 query rows per block, flash v2 with 64 rows and register tiles).
// --scenario-scoreboard FILE also writes S4 (attention) and S5 (sample) in the bench_torch format.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <functional>
#include <random>

#include "tinyllm/app_common.h"
#include "tinyllm/kernels.h"
#include "tinyllm/ops.h"

using namespace tinyllm;

namespace {

struct RunTime {
  double ms = 0;          // CPU: the whole call; GPU: end to end
  double kernelMs = -1;   // GPU only
};

std::vector<float> randomVector(size_t n, unsigned seed, float scale = 1.f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.f, scale);
  std::vector<float> v(n);
  for (float& x : v) x = normal(rng);
  return v;
}

class Bench {
 public:
  explicit Bench(const Args& args) : args_(args), threads_(threadsFromArgs(args)), pool_(threads_) {
    runs_ = args.getInt("runs", 10);
    warmup_ = args.getInt("warmup", 3);
    csv_ = args.get("csv", "");
    scoreboard_ = args.get("scenario-scoreboard", "");
  }

  // times fn(impl) for every implementation and writes the rows
  void run(const std::string& op, const std::string& caseName, long size,
           const std::function<RunTime(const std::string& impl)>& fn, const std::string& scenario = "",
           const std::string& scenarioCase = "", const std::vector<std::string>& implsOverride = {}) {
    const std::vector<std::string> impls =
        implsOverride.empty() ? args_.getList("impls", "cpu-seq,cpu-mt,gpu-naive,gpu-opt") : implsOverride;
    for (const std::string& impl : impls) {
      if (impl.rfind("gpu", 0) == 0 && gpuIsEmulated() && size > args_.getInt("emulation-max", 64)) continue;
      std::vector<double> total, kernel;
      for (int i = 0; i < warmup_ + runs_; ++i) {
        const RunTime t = fn(impl);
        if (i < warmup_) continue;
        total.push_back(t.ms);
        if (t.kernelMs >= 0) kernel.push_back(t.kernelMs);
        const int th = impl == "cpu-mt" ? threads_ : 1;
        if (!csv_.empty()) {
          appendCsv(csv_, {machineName(), impl, op, caseName, kernel.empty() ? "total" : "e2e", size, th, i - warmup_,
                           t.ms, "ms"});
          if (t.kernelMs >= 0) {
            appendCsv(csv_, {machineName(), impl, op, caseName, "kernel", size, th, i - warmup_, t.kernelMs, "ms"});
          }
        }
      }
      const Stats s = statsOf(total);
      const Stats k = statsOf(kernel);
      if (kernel.empty()) {
        std::printf("%-16s %-28s %-9s size %6ld  %10.4f ms\n", op.c_str(), caseName.c_str(), impl.c_str(), size, s.median);
      } else {
        std::printf("%-16s %-28s %-9s size %6ld  kernel %10.4f ms  e2e %10.4f ms\n", op.c_str(), caseName.c_str(),
                    impl.c_str(), size, k.median, s.median);
      }
      std::fflush(stdout);
      if (!scoreboard_.empty() && !scenario.empty()) {
        appendScoreboard(scoreboard_, scenario, scenarioCase, impl, kernel.empty() ? s : k, "ms");
      }
    }
  }

  ThreadPool* pool(const std::string& impl) {
    return impl == "cpu-mt" ? &pool_ : nullptr;
  }
  static Variant variant(const std::string& impl) {
    return impl == "gpu-naive" ? Variant::Naive : Variant::Opt;
  }
  static bool isGpu(const std::string& impl) {
    return impl.rfind("gpu", 0) == 0;
  }
  static RunTime fromGpu(const KernelTimes& t) {
    return {t.endToEndMs, t.kernelMs};
  }
  template <class F>
  static RunTime timeCpu(F f) {
    const auto start = Clock::now();
    f();
    return {msSince(start), -1};
  }

 private:
  const Args& args_;
  int threads_;
  ThreadPool pool_;
  int runs_ = 10, warmup_ = 3;
  std::string csv_, scoreboard_;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args(argc, argv);
    Bench bench(args);
    const int d = args.getInt("d", 1024);
    const int heads = args.getInt("heads", 16);
    const int hd = d / heads;
    const int vocab = args.getInt("vocab", 1024);
    const std::vector<int> sizes = args.getInts("sizes", "1,8,32,128,512,2048");
    const std::vector<std::string> ops = args.getList("only", "layernorm,linear,gelu,conv,attention,attention-decode,sample");
    auto wants = [&](const std::string& op) { return std::find(ops.begin(), ops.end(), op) != ops.end(); };
    std::printf("GPU: %s\n", gpuName().c_str());

    const std::vector<float> gamma = randomVector(4 * d, 1, 0.1f), beta = randomVector(4 * d, 2, 0.1f);
    for (int n : sizes) {
      const std::vector<float> x = randomVector(static_cast<size_t>(n) * 4 * d, 3);
      std::vector<float> y(static_cast<size_t>(n) * std::max(4 * d, vocab));

      if (wants("layernorm")) {
        bench.run("layernorm", "d" + std::to_string(d), n, [&](const std::string& impl) {
          if (Bench::isGpu(impl)) return Bench::fromGpu(gpuLayerNorm(x.data(), gamma.data(), beta.data(), n, d, y.data(), Bench::variant(impl)));
          return Bench::timeCpu([&] { cpu::layerNorm(x.data(), gamma.data(), beta.data(), n, d, y.data(), bench.pool(impl)); });
        });
      }
      if (wants("linear")) {
        const struct { const char* name; int in, out; } shapes[] = {
            {"qkv", d, 3 * d}, {"proj", d, d}, {"fc1", d, 4 * d}, {"fc2", 4 * d, d}, {"unembed", d, vocab}};
        for (const auto& shape : shapes) {
          const std::vector<float> W = randomVector(static_cast<size_t>(shape.out) * shape.in, 4, 0.02f);
          const std::vector<float> b = randomVector(shape.out, 5, 0.02f);
          const std::string label = std::string(shape.name) + " " + std::to_string(shape.in) + "x" + std::to_string(shape.out);
          bench.run("linear", label, n, [&](const std::string& impl) {
            if (Bench::isGpu(impl)) {
              return Bench::fromGpu(gpuLinear(x.data(), W.data(), b.data(), n, shape.in, shape.out, y.data(), 0, Bench::variant(impl)));
            }
            return Bench::timeCpu([&] { cpu::linear(x.data(), W.data(), b.data(), n, shape.in, shape.out, y.data(), bench.pool(impl)); });
          });
        }
      }
      if (wants("linear-steps")) {   // GPU-opt one optimization at a time (gpuLinearStep), fc1 + GELU and fc2 + residual
        const char* stepNames[kLinearSteps] = {"gpu-s0-naive", "gpu-s1-tiled16", "gpu-s2-corner-turning",
                                               "gpu-s3-regtile64", "gpu-s4-fused-epilogue"};
        const std::vector<std::string> steps(stepNames, stepNames + kLinearSteps);
        const struct { const char* name; int in, out, epilogue; } shapes[] = {
            {"fc1+gelu", d, 4 * d, 1}, {"fc2+residual", 4 * d, d, 2}};
        for (const auto& shape : shapes) {
          const std::vector<float> W = randomVector(static_cast<size_t>(shape.out) * shape.in, 4, 0.02f);
          const std::vector<float> b = randomVector(shape.out, 5, 0.02f);
          const std::string label = std::string(shape.name) + " " + std::to_string(shape.in) + "x" + std::to_string(shape.out);
          bench.run("linear-steps", label, n, [&](const std::string& impl) {
            const int step = static_cast<int>(std::find(steps.begin(), steps.end(), impl) - steps.begin());
            return Bench::fromGpu(gpuLinearStep(x.data(), W.data(), b.data(), n, shape.in, shape.out, y.data(), shape.epilogue, step));
          }, "", "", steps);
        }
      }
      if (wants("gelu")) {
        const size_t count = static_cast<size_t>(n) * 4 * d;
        bench.run("gelu", "4d=" + std::to_string(4 * d), n, [&](const std::string& impl) {
          std::copy(x.begin(), x.begin() + count, y.begin());
          if (Bench::isGpu(impl)) return Bench::fromGpu(gpuGelu(y.data(), count));
          return Bench::timeCpu([&] { cpu::gelu(y.data(), count, bench.pool(impl)); });
        });
      }
      if (wants("conv")) {
        const std::vector<float> W = randomVector(static_cast<size_t>(d) * 4, 6, 0.5f);
        bench.run("conv", "d" + std::to_string(d) + " width 4", n, [&](const std::string& impl) {
          if (Bench::isGpu(impl)) return Bench::fromGpu(gpuCausalConv(x.data(), W.data(), beta.data(), n, d, 4, y.data()));
          return Bench::timeCpu([&] { cpu::causalConv(x.data(), W.data(), beta.data(), n, d, 4, y.data()); });
        });
      }
      if (wants("attention")) {
        const size_t count = static_cast<size_t>(n) * d;
        const std::vector<float> q = randomVector(count, 7), K = randomVector(count, 8), V = randomVector(count, 9);
        std::vector<float> out(count);
        for (int window : args.getInts("windows", "0,128")) {
          const std::string label = "H" + std::to_string(heads) + " hd" + std::to_string(hd) + " w" + std::to_string(window);
          const std::string s4 = "N " + std::to_string(n) + ", " + (window == 0 ? "full causal" : "window " + std::to_string(window));
          bench.run("attention", label, n, [&](const std::string& impl) {
            if (Bench::isGpu(impl)) {
              return Bench::fromGpu(gpuAttentionPrefill(q.data(), K.data(), V.data(), n, heads, hd, window, out.data(), Bench::variant(impl)));
            }
            return Bench::timeCpu([&] {
              cpu::attention(q.data(), d, K.data(), V.data(), n, n, 0, heads, hd, window, out.data(), bench.pool(impl));
            });
          }, "S4", s4);
        }
      }
      if (wants("attention-steps")) {   // naive -> flash v1 (16 rows) -> flash v2 (64 rows, register tiles)
        const char* stepNames[kAttentionSteps] = {"gpu-s0-naive", "gpu-s1-flash16", "gpu-s2-flash64"};
        const std::vector<std::string> steps(stepNames, stepNames + kAttentionSteps);
        const size_t count = static_cast<size_t>(n) * d;
        const std::vector<float> q = randomVector(count, 7), K = randomVector(count, 8), V = randomVector(count, 9);
        std::vector<float> out(count);
        for (int window : args.getInts("windows", "0,128")) {
          const std::string label = "H" + std::to_string(heads) + " hd" + std::to_string(hd) + " w" + std::to_string(window);
          bench.run("attention-steps", label, n, [&](const std::string& impl) {
            const int step = static_cast<int>(std::find(steps.begin(), steps.end(), impl) - steps.begin());
            return Bench::fromGpu(gpuAttentionPrefillStep(q.data(), K.data(), V.data(), n, heads, hd, window, out.data(), step));
          }, "", "", steps);
        }
      }
      if (wants("attention-decode")) {
        const int batch = args.getInt("batch", 1);
        const size_t perCache = static_cast<size_t>(n) * d;
        const std::vector<float> q = randomVector(static_cast<size_t>(batch) * d, 10);
        const std::vector<float> K = randomVector(batch * perCache, 11), V = randomVector(batch * perCache, 12);
        const std::vector<int> positions(batch, n - 1);
        std::vector<float> out(static_cast<size_t>(batch) * d);
        const std::string label = "batch " + std::to_string(batch) + " H" + std::to_string(heads);
        bench.run("attention-decode", label, n, [&](const std::string& impl) {
          if (Bench::isGpu(impl)) {
            return Bench::fromGpu(gpuAttentionDecode(q.data(), K.data(), V.data(), positions.data(), batch, heads, hd, n, 0,
                                                     out.data(), Bench::variant(impl)));
          }
          return Bench::timeCpu([&] {
            for (int b = 0; b < batch; ++b) {
              cpu::attention(q.data() + b * d, d, K.data() + b * perCache, V.data() + b * perCache, n, 1, n - 1, heads, hd, 0,
                             out.data() + b * d, bench.pool(impl));
            }
          });
        });
      }
      if (wants("sample")) {
        const std::vector<float> logits = randomVector(static_cast<size_t>(n) * vocab, 13, 2.f);
        std::vector<SamplingParams> params(n);
        for (SamplingParams& p : params) p = {false, 1.f, 0, 0.9f};
        const std::vector<float> u(n, 0.5f);
        std::vector<int> tokens(n);
        bench.run("sample", "top-p 0.9 vocab " + std::to_string(vocab), n, [&](const std::string& impl) {
          if (Bench::isGpu(impl)) {
            return Bench::fromGpu(gpuSample(logits.data(), n, vocab, params.data(), u.data(), tokens.data(), Bench::variant(impl)));
          }
          return Bench::timeCpu([&] {
            for (int r = 0; r < n; ++r) tokens[r] = sampleToken(logits.data() + static_cast<size_t>(r) * vocab, vocab, params[r], u[r]);
          });
        }, "S5", "top-p 0.9, vocab " + std::to_string(vocab) + ", batch " + std::to_string(n));
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench_kernels: %s\n", e.what());
    return 1;
  }
}
