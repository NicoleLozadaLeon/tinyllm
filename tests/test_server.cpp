// Server with the CPU engine and small random weights (no export needed, fast under TSan):
// 16 clients x 4 requests; every request answered exactly once; the greedy text of a prompt does
// not depend on the batch it ran in; requests submitted right before shutdown still finish.
#include <map>
#include <thread>

#include "check.h"
#include "tinyllm/engine.h"
#include "tinyllm/server.h"

using namespace tinyllm;

namespace {

const char* const kPrompts[] = {"En un lugar de la Mancha", "Don Quijote", "Sancho", "Dulcinea", "molinos", "a"};

std::map<int, std::vector<int>> runClients(Engine& engine, const std::vector<Merge>& merges, int maxBatch, int clients,
                                           int requests, int maxNew, MetricsMode mode, bool& onceEach) {
  std::vector<std::vector<Completion>> perClient(clients);
  {
    ServerOptions options;
    options.maxBatch = maxBatch;
    options.metrics = mode;
    Server server(engine, merges, options);
    std::vector<std::thread> threads;
    for (int c = 0; c < clients; ++c) {
      threads.emplace_back([&, c] {
        std::vector<std::future<Completion>> pending;
        for (int r = 0; r < requests; ++r) {
          pending.push_back(server.submit(kPrompts[(c + r) % 6], maxNew, SamplingParams{}));
        }
        for (auto& f : pending) perClient[c].push_back(f.get());
      });
    }
    for (std::thread& t : threads) t.join();
    const MetricsSnapshot m = server.metrics();
    check::expect(m.requestsDone == clients * requests && m.inFlight == 0,
                  "metrics: " + std::to_string(m.requestsDone) + " requests done, 0 in flight");
  }
  std::map<int, std::vector<int>> byPrompt;   // prompt index -> generated tokens
  std::vector<int> seen(clients * requests, 0);
  onceEach = true;
  for (int c = 0; c < clients; ++c) {
    for (int r = 0; r < requests; ++r) {
      const Completion& done = perClient[c][r];
      if (done.id < 0 || done.id >= clients * requests) {
        onceEach = false;
        continue;
      }
      ++seen[done.id];
      onceEach = onceEach && static_cast<int>(done.tokens.size()) == maxNew;
      byPrompt[(c + r) % 6] = done.tokens;
    }
  }
  for (int s : seen) onceEach = onceEach && s == 1;
  return byPrompt;
}

}  // namespace

int main() {
  Config cfg;
  cfg.vocab = 512;
  cfg.dModel = 64;
  cfg.nLayers = 2;
  cfg.nHeads = 2;
  cfg.context = 96;
  cfg.convWidth = 4;
  cfg.window = 0;
  const Weights w = randomWeights(cfg, 42);
  std::string text;
  for (const char* p : kPrompts) text += std::string(p) + " ";
  const std::vector<Merge> merges = trainBpe(text + text, 20);
  auto engine = makeCpuEngine(w, 16, 2);

  bool once = false;
  for (MetricsMode mode : {MetricsMode::Atomic, MetricsMode::Mutex}) {
    const char* modeName = mode == MetricsMode::Atomic ? "atomics" : "mutex";
    const auto batched = runClients(*engine, merges, 16, 16, 4, 20, mode, once);
    check::expect(once, std::string("16 clients x 4 requests answered exactly once, 20 tokens each (") + modeName + ")");
    const auto alone = runClients(*engine, merges, 1, 1, 6, 20, mode, once);
    check::expect(once, std::string("1 client, batch 1 (") + modeName + ")");
    bool same = true;
    for (const auto& [prompt, tokens] : alone) same = same && batched.count(prompt) && batched.at(prompt) == tokens;
    check::expect(same, std::string("greedy tokens are the same with batch 16 and with batch 1 (") + modeName + ")");
  }

  {   // shutdown while requests are still queued: every future still gets its answer
    std::vector<std::future<Completion>> pending;
    {
      ServerOptions options;
      options.maxBatch = 2;
      Server server(*engine, merges, options);
      for (int i = 0; i < 6; ++i) pending.push_back(server.submit("Sancho", 10, SamplingParams{}));
    }   // the destructor calls shutdown()
    bool all = true;
    for (auto& f : pending) all = all && f.get().tokens.size() == 10;
    check::expect(all, "requests queued before shutdown are all completed");
  }
  return check::failures();
}
