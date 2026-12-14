// Generates text from a prompt with one engine.
//   ./build/generate --weights export/trained/weights.bin --merges tokenizer/merges.txt \
//       --prompt "En un lugar de la Mancha" --max-new 120 [--top-p 0.9 --temperature 0.8] [--seed 1] \
//       [--impl cpu-mt|gpu-opt ...]
#include <cstdio>
#include <exception>
#include <random>

#include "tinyllm/app_common.h"
#include "tinyllm/tokenizer.h"

using namespace tinyllm;

int main(int argc, char** argv) {
  try {
    const Args args(argc, argv);
    const Weights w = weightsFromArgs(args);
    const std::vector<Merge> merges = loadMerges(args.get("merges", "merges.txt"));
    const std::string impl = args.get("impl", "cpu-mt");
    auto engine = makeEngine(impl, w, 1, threadsFromArgs(args));
    const SamplingParams sampling = samplingFromArgs(args);
    const int maxNew = args.getInt("max-new", 100);
    std::mt19937 rng(static_cast<unsigned>(args.getInt("seed", 1)));
    std::uniform_real_distribution<float> uniform(0.f, 1.f);

    const std::string prompt = args.get("prompt", "En un lugar de la Mancha");
    std::vector<int> ids = toInts(encode(prompt, merges));
    if (ids.empty()) ids.push_back(' ');
    if (static_cast<int>(ids.size()) > w.cfg.context) ids.erase(ids.begin(), ids.end() - w.cfg.context);

    const auto start = Clock::now();
    engine->prefill(0, ids, nullptr);
    std::vector<int> generated;
    int token = 0;
    engine->sampleLast({sampling}, {uniform(rng)}, &token);
    generated.push_back(token);
    while (static_cast<int>(generated.size()) < maxNew && engine->position(0) < w.cfg.context) {
      engine->decodeStep({0}, {token}, nullptr);
      engine->sampleLast({sampling}, {uniform(rng)}, &token);
      generated.push_back(token);
    }
    const double ms = msSince(start);

    std::printf("%s%s\n", prompt.c_str(), decode(fromInts(generated), merges).c_str());
    std::printf("\n[%s, %s, %zu prompt tokens, %zu new tokens in %.1f ms, %s]\n", engine->name().c_str(),
                configLabel(w.cfg).c_str(), ids.size(), generated.size(), ms,
                sampling.greedy ? "greedy" : "sampled");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "generate: %s\n", e.what());
    return 1;
  }
}
