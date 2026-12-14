#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

constexpr int HIDDEN = 512;
constexpr unsigned SEED = 7;
constexpr int MAX_BATCH = 4;
constexpr int CLIENTS = 4;
constexpr int REQUESTS_PER_CLIENT = 3;
constexpr int MAX_NEW_TOKENS = 60;
constexpr int METRICS_PERIOD_MS = 5;

const char* const CORPUS =
    "en un lugar de la mancha, de cuyo nombre no quiero acordarme, no ha mucho tiempo que vivia "
    "un hidalgo de los de lanza en astillero, adarga antigua, rocin flaco y galgo corredor. una "
    "olla de algo mas vaca que carnero, salpicon las mas noches, duelos y quebrantos los sabados, "
    "lantejas los viernes, algun palomino de anadidura los domingos, consumian las tres partes de "
    "su hacienda.";

double millisecondsBetween(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

struct Completion {
  int id = 0;
  std::string prompt;
  std::string text;
  int generatedTokens = 0;
  double queueMs = 0;
  double firstTokenMs = 0;
  double totalMs = 0;
};

struct Request {
  int id = 0;
  std::string prompt;
  int maxNewTokens = 0;
  Clock::time_point submitted;
  std::promise<Completion> done;
};

struct Sequence {
  std::unique_ptr<Request> request;
  std::vector<int> tokens;
  int generated = 0;
  std::mt19937 rng;
  std::vector<float> hidden;
  Clock::time_point admitted;
  Clock::time_point firstToken;
};

class CharModel {
 public:
  explicit CharModel(const std::string& text) {
    for (char c : text) {
      if (idOf_[static_cast<unsigned char>(c)] < 0) {
        idOf_[static_cast<unsigned char>(c)] = static_cast<int>(chars_.size());
        chars_.push_back(c);
      }
    }
    const int V = vocabSize();
    logCounts_.assign(V * V, 0.f);
    std::vector<float> counts(V * V, 0.01f);
    for (size_t i = 1; i < text.size(); ++i) counts[idOf(text[i - 1]) * V + idOf(text[i])] += 1.f;
    for (int i = 0; i < V * V; ++i) logCounts_[i] = std::log(counts[i]);
    std::mt19937 rng(SEED);
    std::uniform_real_distribution<float> weight(-1.f / HIDDEN, 1.f / HIDDEN);
    W_.resize(HIDDEN * HIDDEN);
    U_.resize(V * HIDDEN);
    for (float& w : W_) w = weight(rng);
    for (float& u : U_) u = weight(rng);
  }

  int vocabSize() const {
    return static_cast<int>(chars_.size());
  }

  std::vector<int> encode(const std::string& text) const {
    std::vector<int> tokens;
    for (char c : text) tokens.push_back(idOf(c));
    return tokens;
  }

  std::string decode(const std::vector<int>& tokens, size_t from) const {
    std::string text;
    for (size_t i = from; i < tokens.size(); ++i) text.push_back(chars_[tokens[i]]);
    return text;
  }

  void prefill(Sequence& sequence) const {
    if (sequence.tokens.empty()) sequence.tokens.push_back(idOf(' '));
    sequence.hidden.assign(HIDDEN, 0.f);
    for (int token : sequence.tokens) advance(sequence.hidden, token);
  }

  void decodeStep(std::vector<Sequence>& batch) const {
    const int V = vocabSize();
    std::vector<float> logits(V);
    for (Sequence& sequence : batch) {
      const int last = sequence.tokens.back();
      for (int v = 0; v < V; ++v) {
        float mix = 0.f;
        for (int k = 0; k < HIDDEN; ++k) mix += U_[v * HIDDEN + k] * sequence.hidden[k];
        logits[v] = logCounts_[last * V + v] + mix;
      }
      const float m = *std::max_element(logits.begin(), logits.end());
      for (float& l : logits) l = std::exp(l - m);
      std::discrete_distribution<int> next(logits.begin(), logits.end());
      const int token = next(sequence.rng);
      sequence.tokens.push_back(token);
      advance(sequence.hidden, token);
      ++sequence.generated;
    }
  }

  bool isEndOfSequence(int token) const {
    return chars_[token] == '.';
  }

 private:
  int idOf(char c) const {
    const int id = idOf_[static_cast<unsigned char>(c)];
    return id >= 0 ? id : idOf_[static_cast<unsigned char>(' ')];
  }

  void advance(std::vector<float>& hidden, int token) const {
    std::vector<float> next(HIDDEN);
    for (int i = 0; i < HIDDEN; ++i) {
      float sum = (i % vocabSize()) == token ? 1.f : 0.f;
      for (int k = 0; k < HIDDEN; ++k) sum += W_[i * HIDDEN + k] * hidden[k];
      next[i] = std::tanh(sum);
    }
    hidden.swap(next);
  }

  std::array<int, 256> idOf_ = [] {
    std::array<int, 256> ids{};
    ids.fill(-1);
    return ids;
  }();
  std::vector<char> chars_;
  std::vector<float> logCounts_;
  std::vector<float> W_;
  std::vector<float> U_;
};

class RequestQueue {
 public:
  void push(std::unique_ptr<Request> request) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (closed_) throw std::runtime_error("server is shut down");
      requests_.push_back(std::move(request));
    }
    ready_.notify_one();
  }

  std::vector<std::unique_ptr<Request>> take(size_t maxCount, bool waitForWork) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (waitForWork) ready_.wait(lock, [&] { return !requests_.empty() || closed_; });
    std::vector<std::unique_ptr<Request>> taken;
    while (!requests_.empty() && taken.size() < maxCount) {
      taken.push_back(std::move(requests_.front()));
      requests_.pop_front();
    }
    return taken;
  }

  void close() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      closed_ = true;
    }
    ready_.notify_all();
  }

  bool closedAndEmpty() {
    std::lock_guard<std::mutex> lock(mutex_);
    return closed_ && requests_.empty();
  }

  size_t size() {
    std::lock_guard<std::mutex> lock(mutex_);
    return requests_.size();
  }

 private:
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::unique_ptr<Request>> requests_;
  bool closed_ = false;
};

struct Metrics {
  std::atomic<long> tokensGenerated{0};
  std::atomic<long> requestsDone{0};
  std::atomic<int> inFlight{0};
  std::atomic<long> decodeSteps{0};
  std::atomic<long> batchSlotsUsed{0};
};

class Server {
 public:
  Server(const CharModel& model, size_t maxBatch)
      : model_(model), maxBatch_(maxBatch), scheduler_([this] { schedulerLoop(); }) {
  }

  ~Server() {
    shutdown();
  }

  std::future<Completion> submit(std::string prompt, int maxNewTokens) {
    auto request = std::make_unique<Request>();
    request->id = nextId_.fetch_add(1);
    request->prompt = std::move(prompt);
    request->maxNewTokens = maxNewTokens;
    request->submitted = Clock::now();
    std::future<Completion> result = request->done.get_future();
    queue_.push(std::move(request));
    return result;
  }

  void shutdown() {
    queue_.close();
    if (scheduler_.joinable()) scheduler_.join();
  }

  const Metrics& metrics() const {
    return metrics_;
  }

  size_t queued() {
    return queue_.size();
  }

 private:
  void admit(std::unique_ptr<Request> request) {
    Sequence sequence;
    sequence.tokens = model_.encode(request->prompt);
    sequence.rng.seed(static_cast<unsigned>(request->id));
    sequence.admitted = Clock::now();
    sequence.request = std::move(request);
    model_.prefill(sequence);
    active_.push_back(std::move(sequence));
    metrics_.inFlight.fetch_add(1);
  }

  bool isFinished(const Sequence& sequence) const {
    return sequence.generated >= sequence.request->maxNewTokens ||
           model_.isEndOfSequence(sequence.tokens.back());
  }

  void complete(Sequence& sequence) {
    const Clock::time_point now = Clock::now();
    Completion completion;
    completion.id = sequence.request->id;
    completion.prompt = sequence.request->prompt;
    completion.text = model_.decode(sequence.tokens, sequence.request->prompt.size());
    completion.generatedTokens = sequence.generated;
    completion.queueMs = millisecondsBetween(sequence.request->submitted, sequence.admitted);
    completion.firstTokenMs = millisecondsBetween(sequence.request->submitted, sequence.firstToken);
    completion.totalMs = millisecondsBetween(sequence.request->submitted, now);
    sequence.request->done.set_value(std::move(completion));
    metrics_.inFlight.fetch_sub(1);
    metrics_.requestsDone.fetch_add(1);
  }

  void schedulerLoop() {
    for (;;) {
      const size_t freeSlots = maxBatch_ - active_.size();
      for (auto& request : queue_.take(freeSlots, active_.empty())) admit(std::move(request));
      if (active_.empty()) {
        if (queue_.closedAndEmpty()) return;
        continue;
      }

      model_.decodeStep(active_);
      const Clock::time_point now = Clock::now();
      for (Sequence& sequence : active_) {
        if (sequence.generated == 1) sequence.firstToken = now;
      }
      metrics_.tokensGenerated.fetch_add(static_cast<long>(active_.size()));
      metrics_.decodeSteps.fetch_add(1);
      metrics_.batchSlotsUsed.fetch_add(static_cast<long>(active_.size()));

      const auto firstFinished = std::stable_partition(
          active_.begin(), active_.end(), [&](const Sequence& s) { return !isFinished(s); });
      for (auto it = firstFinished; it != active_.end(); ++it) complete(*it);
      active_.erase(firstFinished, active_.end());
    }
  }

  const CharModel& model_;
  const size_t maxBatch_;
  RequestQueue queue_;
  Metrics metrics_;
  std::atomic<int> nextId_{0};
  std::vector<Sequence> active_;
  std::thread scheduler_;
};

class MetricsPrinter {
 public:
  explicit MetricsPrinter(Server& server) : server_(server), thread_([this] { loop(); }) {
  }

  ~MetricsPrinter() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    wake_.notify_one();
    thread_.join();
  }

 private:
  void loop() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (!wake_.wait_for(lock, std::chrono::milliseconds(METRICS_PERIOD_MS), [&] { return stop_; })) {
      const Metrics& m = server_.metrics();
      std::printf("[metrics] queued %zu  in flight %d  done %ld  tokens %ld\n", server_.queued(),
                  m.inFlight.load(), m.requestsDone.load(), m.tokensGenerated.load());
    }
  }

  Server& server_;
  std::mutex mutex_;
  std::condition_variable wake_;
  bool stop_ = false;
  std::thread thread_;
};

int main() {
  const CharModel model(CORPUS);
  const std::vector<std::string> prompts = {"en un lugar", "el hidalgo", "la olla", "los domingos",
                                            "un rocin", "de la mancha"};

  std::mutex printMutex;
  std::vector<Completion> results;
  Clock::time_point start = Clock::now();
  {
    Server server(model, MAX_BATCH);
    MetricsPrinter printer(server);

    std::vector<std::thread> clients;
    for (int c = 0; c < CLIENTS; ++c) {
      clients.emplace_back([&, c] {
        std::vector<std::future<Completion>> pending;
        for (int r = 0; r < REQUESTS_PER_CLIENT; ++r) {
          pending.push_back(server.submit(prompts[(c * REQUESTS_PER_CLIENT + r) % prompts.size()],
                                          MAX_NEW_TOKENS));
        }
        for (auto& future : pending) {
          Completion completion = future.get();
          std::lock_guard<std::mutex> lock(printMutex);
          std::printf("client %d  request %2d  \"%s\" -> \"%s\"\n", c, completion.id,
                      completion.prompt.c_str(), completion.text.c_str());
          results.push_back(std::move(completion));
        }
      });
    }
    for (auto& client : clients) client.join();

    const Metrics& m = server.metrics();
    std::printf("\n%ld requests, %ld tokens in %ld decode steps: average batch %.2f of %d\n",
                m.requestsDone.load(), m.tokensGenerated.load(), m.decodeSteps.load(),
                static_cast<double>(m.batchSlotsUsed.load()) / m.decodeSteps.load(), MAX_BATCH);
  }
  const double elapsedMs = millisecondsBetween(start, Clock::now());

  std::sort(results.begin(), results.end(),
            [](const Completion& a, const Completion& b) { return a.id < b.id; });
  std::printf("\n  id  tokens   queue ms   first token ms   total ms\n");
  for (const Completion& c : results) {
    std::printf("%4d  %6d  %9.3f  %15.3f  %9.3f\n", c.id, c.generatedTokens, c.queueMs,
                c.firstTokenMs, c.totalMs);
  }

  const bool allAnswered = static_cast<int>(results.size()) == CLIENTS * REQUESTS_PER_CLIENT;
  bool idsUnique = true;
  for (size_t i = 0; i < results.size(); ++i) idsUnique = idsUnique && results[i].id == static_cast<int>(i);
  std::printf("\nall %d requests answered exactly once: %s (%.1f ms)\n", CLIENTS * REQUESTS_PER_CLIENT,
              allAnswered && idsUnique ? "PASS" : "FAIL", elapsedMs);
  return allAnswered && idsUnique ? 0 : 1;
}
