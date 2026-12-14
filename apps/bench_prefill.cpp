// Prefill time (time to first token without sampling) against the prompt length (section 6.2.2).
//   ./build-gpu/bench_prefill --weights export/scale_1024x12/weights.bin --impl gpu-opt \
//       --prompts 32,128,512,2048 --runs 10 --warmup 3 --csv results/bench_prefill.csv \
//       [--scenario S3 --scoreboard results/scoreboard_ours.csv]
#include <cstdio>
#include <exception>

#include "tinyllm/app_common.h"

using namespace tinyllm;

int main(int argc, char** argv) {
  try {
    const Args args(argc, argv);
    const Weights w = weightsFromArgs(args);
    const std::string impl = args.get("impl", "gpu-opt");
    const int threads = threadsFromArgs(args);
    auto engine = makeEngine(impl, w, 1, threads);
    const int runs = args.getInt("runs", 10), warmup = args.getInt("warmup", 3);
    const std::string csv = args.get("csv", "");

    for (int n : args.getInts("prompts", "32,128,512,2048")) {
      if (n > w.cfg.context) {
        std::printf("skip prompt %d (> context %d)\n", n, w.cfg.context);
        continue;
      }
      const std::vector<int> prompt = randomTokens(n, w.cfg.vocab, 1234);
      std::vector<double> times;
      for (int i = 0; i < warmup + runs; ++i) {
        engine->synchronize();
        const auto start = Clock::now();
        engine->prefill(0, prompt, nullptr);
        engine->synchronize();
        const double ms = msSince(start);
        engine->release(0);
        if (i < warmup) continue;
        times.push_back(ms);
        if (!csv.empty()) {
          appendCsv(csv, {machineName(), engine->name(), "prefill", configLabel(w.cfg), "e2e", n,
                          impl == "cpu-mt" ? threads : 1, i - warmup, ms, "ms"});
        }
      }
      const Stats s = statsOf(times);
      std::printf("%-9s %-24s prompt %5d  median %10.3f ms  (min %.3f, max %.3f, %d runs)\n", engine->name().c_str(),
                  configLabel(w.cfg).c_str(), n, s.median, s.min, s.max, runs);
      if (args.has("scenario")) {
        appendScoreboard(args.get("scoreboard", "results/scoreboard_ours.csv"), args.get("scenario", "S3"),
                         "prompt " + std::to_string(n), engine->name(), s, "ms to first token");
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench_prefill: %s\n", e.what());
    return 1;
  }
}
