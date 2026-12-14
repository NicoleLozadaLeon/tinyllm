// Server measurements: batching (6.2.4) and concurrency (6.2.6), and S7.
// For every (clients, max batch, metrics mode): each client submits --requests prompts of
// --prompt-len tokens with --max-new new tokens and waits for them; throughput = generated tokens
// / wall time; latency p50 / p95 of total and of the first token (TTFT).
//   ./build-gpu/bench_server --weights export/trained/weights.bin --impl gpu-opt --clients 1,4,16 \
//       --max-batch 16 --requests 4 --prompt-len 64 --max-new 64 --top-p 0.9 --csv results/bench_server.csv
//   S7: --clients 16 --max-batch 16 --requests 1 --scenario S7 --scoreboard results/scoreboard_ours.csv
#include <algorithm>
#include <cstdio>
#include <exception>
#include <thread>

#include "tinyllm/app_common.h"
#include "tinyllm/server.h"

using namespace tinyllm;

int main(int argc, char** argv) {
  try {
    const Args args(argc, argv);
    const Weights w = weightsFromArgs(args);
    const std::string impl = args.get("impl", "gpu-opt");
    const std::vector<int> clientsList = args.getInts("clients", "1,4,16");
    const std::vector<int> batchList = args.getInts("max-batch", "16");
    const int requests = args.getInt("requests", 4);
    const int maxNew = args.getInt("max-new", 64);
    const int promptLen = std::min(args.getInt("prompt-len", 64), w.cfg.context - maxNew);
    const int repeats = args.getInt("runs", 3);
    const SamplingParams sampling = samplingFromArgs(args);
    const std::string csv = args.get("csv", "");
    const std::vector<Merge> noMerges;   // prompts are token ids: no tokenizer needed
    int maxSlots = 1;
    for (int b : batchList) maxSlots = std::max(maxSlots, b);
    auto engine = makeEngine(impl, w, maxSlots, threadsFromArgs(args));

    for (const std::string& mode : args.getList("metrics", "atomic")) {
      for (int maxBatch : batchList) {
        for (int clients : clientsList) {
          std::vector<double> throughput, totalMs, ttftMs;
          for (int rep = 0; rep < repeats; ++rep) {
            ServerOptions options;
            options.maxBatch = maxBatch;
            options.metrics = mode == "mutex" ? MetricsMode::Mutex : MetricsMode::Atomic;
            std::vector<std::vector<Completion>> perClient(clients);
            const auto start = Clock::now();
            {
              Server server(*engine, noMerges, options);
              std::vector<std::thread> threads;
              for (int c = 0; c < clients; ++c) {
                threads.emplace_back([&, c] {
                  std::vector<std::future<Completion>> pending;
                  for (int r = 0; r < requests; ++r) {
                    const unsigned seed = static_cast<unsigned>(1000 * rep + 100 * c + r);
                    pending.push_back(server.submitTokens(randomTokens(promptLen, w.cfg.vocab, seed), maxNew, sampling));
                  }
                  for (auto& f : pending) perClient[c].push_back(f.get());
                });
              }
              for (std::thread& t : threads) t.join();
            }
            const double wallMs = msSince(start);
            long tokens = 0;
            for (const auto& list : perClient) {
              for (const Completion& done : list) {
                tokens += static_cast<long>(done.tokens.size());
                totalMs.push_back(done.totalMs);
                ttftMs.push_back(done.firstTokenMs);
              }
            }
            throughput.push_back(tokens / (wallMs / 1e3));
          }
          const Stats t = statsOf(throughput);
          const double p50 = percentile(totalMs, 50), p95 = percentile(totalMs, 95);
          const double f50 = percentile(ttftMs, 50), f95 = percentile(ttftMs, 95);
          const double kvMB = maxBatch * engine->kvBytesPerSlot() / 1e6;
          std::printf("%-9s metrics %-6s batch %3d clients %3d: %9.1f tokens/s (min %.1f, max %.1f, %d runs)  "
                      "total p50 %8.1f p95 %8.1f ms  TTFT p50 %7.1f p95 %7.1f ms  KV %.1f MB\n",
                      engine->name().c_str(), mode.c_str(), maxBatch, clients, t.median, t.min, t.max, repeats, p50,
                      p95, f50, f95, kvMB);
          std::fflush(stdout);
          if (!csv.empty()) {
            const std::string label = "batch " + std::to_string(maxBatch) + " metrics " + mode;
            auto row = [&](const std::string& scope, double value, const std::string& unit, int run = 0) {
              appendCsv(csv, {machineName(), engine->name(), "server", label, scope, clients, 1, run, value, unit});
            };
            // one throughput row per run, so the plots and the report show the spread;
            // the percentiles are over the requests of every run together
            for (int rep = 0; rep < repeats; ++rep) row("throughput", throughput[rep], "tokens/s", rep);
            row("total-p50", p50, "ms");
            row("total-p95", p95, "ms");
            row("ttft-p50", f50, "ms");
            row("ttft-p95", f95, "ms");
            row("kv-cache", kvMB, "MB");
          }
          if (args.has("scenario")) {
            appendScoreboard(args.get("scoreboard", "results/scoreboard_ours.csv"), args.get("scenario", "S7"),
                             std::to_string(clients) + " clients, prompt " + std::to_string(promptLen) + ", " +
                                 std::to_string(maxNew) + " new tokens",
                             engine->name(), t, "tokens/s");
          }
        }
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench_server: %s\n", e.what());
    return 1;
  }
}
