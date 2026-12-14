// Decode: time of one step (decodeStep + sampling) with the cache already filled up to the context,
// like bench_torch.py S1/S2 (section 6.2.3). --no-cache times forward() over the whole prefix instead.
//   ./build-gpu/bench_decode --weights export/trained/weights.bin --impl gpu-opt --contexts 32,256 \
//       --batch 1 --top-p 0.9 --runs 10 --csv results/bench_decode.csv [--scenario S1 --scoreboard ...]
#include <algorithm>
#include <cstdio>
#include <exception>
#include <random>

#include "tinyllm/app_common.h"

using namespace tinyllm;

int main(int argc, char** argv) {
  try {
    const Args args(argc, argv);
    const Weights w = weightsFromArgs(args);
    const std::string impl = args.get("impl", "gpu-opt");
    const int threads = threadsFromArgs(args);
    const std::vector<int> batches = args.getInts("batch", "1");
    int maxBatch = 1;
    for (int b : batches) maxBatch = std::max(maxBatch, b);
    auto engine = makeEngine(impl, w, maxBatch, threads);
    const int runs = args.getInt("runs", 10), warmup = args.getInt("warmup", 3);
    const bool noCache = args.has("no-cache");
    const SamplingParams sampling = samplingFromArgs(args);
    const std::string csv = args.get("csv", "");
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> uniform(0.f, 1.f);

    for (int B : batches) {
      if (noCache && B > 1) {
        std::printf("skip batch %d: --no-cache measures batch 1\n", B);
        continue;
      }
      for (int ctx : args.getInts("contexts", "32,256")) {
        ctx = std::min(ctx, w.cfg.context);
        const std::vector<int> prefix = randomTokens(ctx - 1, w.cfg.vocab, 99);
        std::vector<int> slots(B), tokens(B, 0);
        std::vector<SamplingParams> params(B, sampling);
        std::vector<int> out(B);
        if (!noCache) {
          for (int b = 0; b < B; ++b) {
            slots[b] = b;
            engine->prefill(b, prefix, nullptr);   // positions 0 .. ctx-2 are in the cache
          }
        }
        std::vector<int> full = prefix;
        full.push_back(0);
        std::vector<float> lastLogits(w.cfg.vocab);

        std::vector<double> times;
        for (int i = 0; i < warmup + runs; ++i) {
          std::vector<float> u(B);
          for (float& x : u) x = uniform(rng);
          engine->synchronize();
          const auto start = Clock::now();
          if (noCache) {   // batch 1: the whole sequence again for one token
            engine->forward(full, lastLogits.data());
            out[0] = sampleToken(lastLogits.data(), w.cfg.vocab, sampling, u[0]);
          } else {
            engine->decodeStep(slots, tokens, nullptr);
            engine->sampleLast(params, u, out.data());
          }
          engine->synchronize();
          const double ms = msSince(start);
          if (!noCache) {
            for (int b = 0; b < B; ++b) engine->setPosition(b, ctx - 1);   // like cache["pos"] = context - 1
          }
          if (i < warmup) continue;
          times.push_back(ms);
          if (!csv.empty()) {
            appendCsv(csv, {machineName(), engine->name(), noCache ? "decode-nocache" : "decode",
                            configLabel(w.cfg) + " batch " + std::to_string(B), "e2e", ctx,
                            impl == "cpu-mt" ? threads : 1, i - warmup, ms, "ms/token"});
          }
        }
        for (int b = 0; b < B && !noCache; ++b) engine->release(b);
        const Stats s = statsOf(times);
        std::printf("%-9s %-24s batch %3d context %5d %s median %9.3f ms/step  (min %.3f, max %.3f)\n",
                    engine->name().c_str(), configLabel(w.cfg).c_str(), B, ctx, noCache ? "no cache" : "kv cache",
                    s.median, s.min, s.max);
        if (args.has("scenario") && !noCache) {
          appendScoreboard(args.get("scoreboard", "results/scoreboard_ours.csv"), args.get("scenario", "S1"),
                           "batch " + std::to_string(B) + ", context " + std::to_string(ctx), engine->name(), s,
                           "ms/token");
        }
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench_decode: %s\n", e.what());
    return 1;
  }
}
