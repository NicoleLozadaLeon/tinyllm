// The 3-minute demo: N clients send prompts at the same time; the metrics are printed live; every
// answer is printed when it arrives; then the per-request table.
//   ./build-gpu/serve_demo --weights export/trained/weights.bin --merges tokenizer/merges.txt \
//       --impl gpu-opt --clients 8 --requests 2 --max-batch 8 --max-new 64 --top-p 0.9 --period-ms 200
#include <algorithm>
#include <cstdio>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>

#include "tinyllm/app_common.h"
#include "tinyllm/server.h"

using namespace tinyllm;

int main(int argc, char** argv) {
  try {
    const Args args(argc, argv);
    const Weights w = weightsFromArgs(args);
    const std::vector<Merge> merges = loadMerges(args.get("merges", "merges.txt"));
    const int clients = args.getInt("clients", 4);
    const int requests = args.getInt("requests", 3);
    const int maxBatch = args.getInt("max-batch", 4);
    const int maxNew = args.getInt("max-new", 64);
    const SamplingParams sampling = samplingFromArgs(args);
    auto engine = makeEngine(args.get("impl", "gpu-opt"), w, maxBatch, threadsFromArgs(args));

    const std::vector<std::string> prompts = {
        "En un lugar de la Mancha", "Don Quijote", "Sancho Panza dijo", "la sin par Dulcinea",
        "el caballero de la triste figura", "En esto, descubrieron", "Rocinante", "los molinos de viento"};

    std::mutex printMutex;
    std::vector<Completion> results;
    const auto start = Clock::now();
    MetricsSnapshot finalMetrics;
    {
      ServerOptions options;
      options.maxBatch = maxBatch;
      Server server(*engine, merges, options);
      MetricsPrinter printer(server, args.getInt("period-ms", 200));
      std::vector<std::thread> threads;
      for (int c = 0; c < clients; ++c) {
        threads.emplace_back([&, c] {
          std::vector<std::future<Completion>> pending;
          for (int r = 0; r < requests; ++r) {
            pending.push_back(server.submit(prompts[(c * requests + r) % prompts.size()], maxNew, sampling));
          }
          for (auto& f : pending) {
            Completion done = f.get();
            std::lock_guard<std::mutex> lock(printMutex);
            std::printf("client %d  request %2d  \"%s\" -> \"%s\"\n", c, done.id, done.prompt.c_str(), done.text.c_str());
            std::fflush(stdout);
            results.push_back(std::move(done));
          }
        });
      }
      for (std::thread& t : threads) t.join();
      finalMetrics = server.metrics();
    }
    const double elapsedMs = msSince(start);

    std::sort(results.begin(), results.end(), [](const Completion& a, const Completion& b) { return a.id < b.id; });
    std::printf("\n  id  prompt  new   queue ms   first token ms   total ms\n");
    for (const Completion& c : results) {
      std::printf("%4d  %6d  %3zu  %9.2f  %15.2f  %9.2f\n", c.id, c.promptTokens, c.tokens.size(), c.queueMs,
                  c.firstTokenMs, c.totalMs);
    }
    bool once = static_cast<int>(results.size()) == clients * requests;
    for (size_t i = 0; i < results.size(); ++i) once = once && results[i].id == static_cast<int>(i);
    std::printf("\n%s, %s: %ld tokens in %.1f ms (%.1f tokens/s), %ld decode steps, average batch %.2f of %d\n",
                engine->name().c_str(), configLabel(w.cfg).c_str(), finalMetrics.tokens, elapsedMs,
                finalMetrics.tokens / (elapsedMs / 1e3), finalMetrics.decodeSteps,
                finalMetrics.decodeSteps ? double(finalMetrics.batchSlotsUsed) / finalMetrics.decodeSteps : 0.0,
                maxBatch);
    std::printf("all %d requests answered exactly once: %s\n", clients * requests, once ? "PASS" : "FAIL");
    return once ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "serve_demo: %s\n", e.what());
    return 1;
  }
}
