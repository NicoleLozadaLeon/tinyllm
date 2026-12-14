#pragma once
// Concurrent server with continuous batching (part D). The structure of
// server_example/tiny_server.cpp with the real engine (decision D10):
//   N client threads -> submit() -> RequestQueue (mutex + condition variable) -> 1 scheduler thread,
//   the ONLY thread that calls the engine (and so CUDA) -> std::promise / std::future per request.
// Requests join and leave the batch between decode steps. A MetricsPrinter thread reads the
// metrics with a timed wait (no spinning, no sleeping).
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "tinyllm/engine.h"
#include "tinyllm/sampling.h"
#include "tinyllm/tokenizer.h"

namespace tinyllm {

using ServerClock = std::chrono::steady_clock;

struct Completion {
  int id = 0;
  std::string prompt;
  std::string text;              // decoded generated tokens
  std::vector<int> tokens;       // generated token ids
  int promptTokens = 0;
  double queueMs = 0;            // submit -> admitted into the batch
  double firstTokenMs = 0;       // submit -> first token sampled (TTFT, decision D13)
  double totalMs = 0;            // submit -> last token
};

struct Request {
  int id = 0;
  std::string prompt;
  std::vector<int> promptIds;    // when not empty, used instead of encoding `prompt`
  int maxNewTokens = 0;
  SamplingParams sampling;
  ServerClock::time_point submitted;
  std::promise<Completion> done;
};

class RequestQueue {
 public:
  void push(std::unique_ptr<Request> request);
  // up to maxCount requests; waits (without spinning) only if waitForWork and the queue is empty
  std::vector<std::unique_ptr<Request>> take(size_t maxCount, bool waitForWork);
  void close();
  bool closedAndEmpty();
  size_t size();

 private:
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::unique_ptr<Request>> requests_;
  bool closed_ = false;
};

struct MetricsSnapshot {
  long tokens = 0;
  long requestsDone = 0;
  long decodeSteps = 0;
  long batchSlotsUsed = 0;
  int inFlight = 0;
};

// Two interchangeable versions for experiment E15: std::atomic counters, or plain counters
// behind one mutex.
enum class MetricsMode { Atomic, Mutex };

class Metrics {
 public:
  explicit Metrics(MetricsMode mode) : mode_(mode) {}
  void admitted();
  void tokens(long n);
  void decodeStep(long batch);
  void requestDone();
  MetricsSnapshot snapshot() const;

 private:
  const MetricsMode mode_;
  std::atomic<long> tokens_{0}, done_{0}, steps_{0}, slotsUsed_{0};
  std::atomic<int> inFlight_{0};
  mutable std::mutex mutex_;
  MetricsSnapshot locked_;
};

struct ServerOptions {
  int maxBatch = 16;
  MetricsMode metrics = MetricsMode::Atomic;
};

class Server {
 public:
  Server(Engine& engine, const std::vector<Merge>& merges, ServerOptions options);
  ~Server();
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  std::future<Completion> submit(std::string prompt, int maxNewTokens, SamplingParams sampling);
  std::future<Completion> submitTokens(std::vector<int> promptIds, int maxNewTokens, SamplingParams sampling);
  // stops taking requests, finishes the ones already submitted, joins the scheduler
  void shutdown();
  MetricsSnapshot metrics() const;
  size_t queued();

 private:
  struct Sequence {
    std::unique_ptr<Request> request;
    int slot = 0;
    std::vector<int> generated;
    std::mt19937 rng;
    std::uniform_real_distribution<float> uniform{0.f, 1.f};
    ServerClock::time_point admitted, firstToken;
  };

  std::future<Completion> enqueue(std::unique_ptr<Request> request);
  void schedulerLoop();
  void admit(std::unique_ptr<Request> request);
  void decodeActive();
  bool isFinished(const Sequence& s) const;
  void completeFinished();
  void complete(Sequence& s);

  Engine& engine_;
  const std::vector<Merge>& merges_;
  const ServerOptions options_;
  RequestQueue queue_;
  Metrics metrics_;
  std::atomic<int> nextId_{0};
  std::vector<Sequence> active_;    // only the scheduler thread touches these two
  std::vector<int> freeSlots_;
  std::thread scheduler_;           // last member: it starts once everything above exists
};

class MetricsPrinter {
 public:
  MetricsPrinter(Server& server, int periodMs);
  ~MetricsPrinter();

 private:
  void loop();
  Server& server_;
  const int periodMs_;
  std::mutex mutex_;
  std::condition_variable wake_;
  bool stop_ = false;
  std::thread thread_;
};

double percentile(std::vector<double> values, double p);   // p in [0, 100]

}  // namespace tinyllm
