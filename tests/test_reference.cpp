// Engines against PyTorch (reference/export.py -> reference/ref_to_txt.py -> reference.txt).
//   TINYLLM_EXPORT=/content/drive/MyDrive/tinyllm/export   folder with one subfolder per export
//   TINYLLM_REF=start_random,trained                       subfolders to test (this is the default)
//   TINYLLM_CPU_MAX_PROMPT=256                             CPU engines skip longer prompts (slow)
// For each prompt: (1) forward() logits vs last_logits (TOL 1e-3, decision D06), (2) prefill = forward,
// (3) greedy with the KV cache = the 50 reference tokens, or the first difference is a near tie,
// (4) KV-cache consistency: decodeStep logits = forward logits of the same prefix.
// Without TINYLLM_EXPORT the test prints SKIP and passes (the CPU build without data still passes).
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

#include "check.h"
#include "tinyllm/engine.h"
#include "tinyllm/util.h"

using namespace tinyllm;

namespace {

constexpr float kTol = 1e-3f;        // D06
constexpr float kNearTie = 1e-3f;    // a greedy difference is accepted if our top-2 gap is below this

struct Entry {
  std::vector<int> prompt;
  std::vector<float> lastLogits;
  std::vector<int> greedy;
};

template <class T>
std::vector<T> readList(std::istream& in) {
  size_t n = 0;
  in >> n;
  std::vector<T> v(n);
  for (T& x : v) in >> x;
  return v;
}

std::vector<Entry> readReference(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  int cfg[7];
  for (int& c : cfg) in >> c;
  size_t count = 0;
  in >> count;
  std::vector<Entry> entries(count);
  for (Entry& e : entries) {
    e.prompt = readList<int>(in);
    e.lastLogits = readList<float>(in);
    e.greedy = readList<int>(in);
  }
  if (!in) throw std::runtime_error("bad format in " + path);
  return entries;
}

float topTwoGap(const std::vector<float>& logits) {
  float first = -1e30f, second = -1e30f;
  for (float v : logits) {
    if (v > first) {
      second = first;
      first = v;
    } else if (v > second) {
      second = v;
    }
  }
  return first - second;
}

void testEngine(Engine& engine, const std::vector<Entry>& entries, const std::string& tag, int maxPrompt, int maxGreedy) {
  const int vocab = engine.config().vocab;
  std::vector<float> logits(vocab), viaPrefill(vocab);
  for (const Entry& e : entries) {
    const int n = static_cast<int>(e.prompt.size());
    if (n > maxPrompt) {
      std::printf("SKIP  %s prompt %d (longer than %d for this engine)\n", tag.c_str(), n, maxPrompt);
      continue;
    }
    const std::string where = tag + " prompt " + std::to_string(n);

    // (1) logits of the last position
    engine.forward(e.prompt, logits.data());
    const float err = check::maxAbsDiff(logits.data(), e.lastLogits.data(), vocab);
    const float rel = err / std::max(1e-12f, check::maxAbs(e.lastLogits.data(), vocab));
    check::expect(err <= kTol, where + ": logits max_abs_err " + check::fmt("%.2e", err) + "  rel " + check::fmt("%.2e", rel));

    // (2) prefill gives the same logits as forward
    engine.prefill(0, e.prompt, viaPrefill.data());
    check::expect(check::maxAbsDiff(logits.data(), viaPrefill.data(), vocab) <= 1e-4f, where + ": prefill = forward");

    // (3) greedy with the KV cache
    const int steps = std::min<int>(static_cast<int>(e.greedy.size()), maxGreedy);
    std::vector<float> step = viaPrefill;
    int firstDiff = -1;
    float gapAtDiff = 0.f;
    for (int k = 0; k < steps; ++k) {
      const int token = argmax(step.data(), vocab);
      if (token != e.greedy[k]) {
        firstDiff = k;
        gapAtDiff = topTwoGap(step);
        break;
      }
      if (k + 1 < steps) engine.decodeStep({0}, {token}, step.data());
    }
    if (firstDiff < 0) {
      check::expect(true, where + ": " + std::to_string(steps) + " greedy tokens equal");
    } else {
      check::expect(gapAtDiff < kNearTie, where + ": greedy differs at token " + std::to_string(firstDiff) +
                                              ", our top-2 gap " + check::fmt("%.2e", gapAtDiff) +
                                              " (near tie if < 1e-3; run reference/near_tie.py)");
    }
    engine.release(0);
  }

  // (4) KV-cache consistency on the longest prompt that fits: prefill half, decode the rest
  const Entry* longest = nullptr;
  for (const Entry& e : entries) {
    if (static_cast<int>(e.prompt.size()) <= std::min(maxPrompt, 64) &&
        (!longest || e.prompt.size() > longest->prompt.size())) {
      longest = &e;
    }
  }
  if (longest && longest->prompt.size() >= 4) {
    const std::vector<int>& p = longest->prompt;
    const int half = static_cast<int>(p.size()) / 2;
    engine.prefill(0, std::vector<int>(p.begin(), p.begin() + half), nullptr);
    float worst = 0.f;
    for (int t = half; t < static_cast<int>(p.size()); ++t) {
      engine.decodeStep({0}, {p[t]}, viaPrefill.data());
      engine.forward(std::vector<int>(p.begin(), p.begin() + t + 1), logits.data());
      worst = std::max(worst, check::maxAbsDiff(logits.data(), viaPrefill.data(), vocab));
    }
    engine.release(0);
    check::expect(worst <= 1e-4f, tag + ": decodeStep logits = forward logits for every step (max " +
                                      check::fmt("%.2e", worst) + ")");
  }
}

}  // namespace

int main() {
  const char* exportDir = std::getenv("TINYLLM_EXPORT");
  if (!exportDir) {
    std::printf("SKIP  test_reference: set TINYLLM_EXPORT to the export folder\n");
    return 0;
  }
  const char* refEnv = std::getenv("TINYLLM_REF");
  const char* cpuMaxEnv = std::getenv("TINYLLM_CPU_MAX_PROMPT");
  const int cpuMaxPrompt = cpuMaxEnv ? std::atoi(cpuMaxEnv) : 256;
  const bool emulated = gpuIsEmulated();
  std::printf("GPU backend: %s\n", emulated ? "CPU emulation (GPU engines only on prompts <= 8)" : gpuName().c_str());

  for (const std::string& name : splitComma(refEnv ? refEnv : "start_random,trained")) {
    const std::string dir = std::string(exportDir) + "/" + name;
    if (!std::ifstream(dir + "/reference.txt") || !std::ifstream(dir + "/weights.bin")) {
      std::printf("SKIP  %s: no weights.bin + reference.txt (run export.py and ref_to_txt.py)\n", dir.c_str());
      continue;
    }
    const Weights w = loadWeights(dir + "/weights.bin");
    const std::vector<Entry> entries = readReference(dir + "/reference.txt");
    std::printf("\n== %s: %zu reference prompts\n", name.c_str(), entries.size());
    const int hw = std::max(2u, std::thread::hardware_concurrency());
    {
      auto seq = makeCpuEngine(w, 1, 1);
      testEngine(*seq, entries, name + " cpu-seq", cpuMaxPrompt, 50);
    }
    {
      auto mt = makeCpuEngine(w, 1, hw);
      testEngine(*mt, entries, name + " cpu-mt", cpuMaxPrompt, 50);
    }
    for (Variant v : {Variant::Naive, Variant::Opt}) {
      auto gpu = makeGpuEngine(w, 1, v);
      testEngine(*gpu, entries, name + " " + gpu->name(), emulated ? 8 : 1 << 30, emulated ? 3 : 50);
    }
  }
  return check::failures();
}
