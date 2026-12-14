#include "tinyllm/server.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <utility>

#include "tinyllm/nvtx.h"

namespace tinyllm {

namespace {
double msBetween(ServerClock::time_point from, ServerClock::time_point to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}
}  // namespace

// ---------------------------------------------------------------- RequestQueue

void RequestQueue::push(std::unique_ptr<Request> request) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_) throw std::runtime_error("the server is shut down");
    requests_.push_back(std::move(request));
  }
  ready_.notify_one();
}

std::vector<std::unique_ptr<Request>> RequestQueue::take(size_t maxCount, bool waitForWork) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (waitForWork) ready_.wait(lock, [&] { return !requests_.empty() || closed_; });
  std::vector<std::unique_ptr<Request>> taken;
  while (!requests_.empty() && taken.size() < maxCount) {
    taken.push_back(std::move(requests_.front()));
    requests_.pop_front();
  }
  return taken;
}

void RequestQueue::close() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    closed_ = true;
  }
  ready_.notify_all();
}

bool RequestQueue::closedAndEmpty() {
  std::lock_guard<std::mutex> lock(mutex_);
  return closed_ && requests_.empty();
}

size_t RequestQueue::size() {
  std::lock_guard<std::mutex> lock(mutex_);
  return requests_.size();
}

// ---------------------------------------------------------------- Metrics

void Metrics::admitted() {
  if (mode_ == MetricsMode::Atomic) {
    inFlight_.fetch_add(1, std::memory_order_relaxed);
  } else {
    std::lock_guard<std::mutex> lock(mutex_);
    ++locked_.inFlight;
  }
}

void Metrics::tokens(long n) {
  if (mode_ == MetricsMode::Atomic) {
    tokens_.fetch_add(n, std::memory_order_relaxed);
  } else {
    std::lock_guard<std::mutex> lock(mutex_);
    locked_.tokens += n;
  }
}

void Metrics::decodeStep(long batch) {
  if (mode_ == MetricsMode::Atomic) {
    steps_.fetch_add(1, std::memory_order_relaxed);
    slotsUsed_.fetch_add(batch, std::memory_order_relaxed);
  } else {
    std::lock_guard<std::mutex> lock(mutex_);
    ++locked_.decodeSteps;
    locked_.batchSlotsUsed += batch;
  }
}

void Metrics::requestDone() {
  if (mode_ == MetricsMode::Atomic) {
    inFlight_.fetch_sub(1, std::memory_order_relaxed);
    done_.fetch_add(1, std::memory_order_relaxed);
  } else {
    std::lock_guard<std::mutex> lock(mutex_);
    --locked_.inFlight;
    ++locked_.requestsDone;
  }
}

MetricsSnapshot Metrics::snapshot() const {
  if (mode_ == MetricsMode::Mutex) {
    std::lock_guard<std::mutex> lock(mutex_);
    return locked_;
  }
  MetricsSnapshot s;   // each counter is exact; together they are a nearly simultaneous view
  s.tokens = tokens_.load(std::memory_order_relaxed);
  s.requestsDone = done_.load(std::memory_order_relaxed);
  s.decodeSteps = steps_.load(std::memory_order_relaxed);
  s.batchSlotsUsed = slotsUsed_.load(std::memory_order_relaxed);
  s.inFlight = inFlight_.load(std::memory_order_relaxed);
  return s;
}

// ---------------------------------------------------------------- Server

Server::Server(Engine& engine, const std::vector<Merge>& merges, ServerOptions options)
    : engine_(engine), merges_(merges), options_(options), metrics_(options.metrics) {
  if (options_.maxBatch < 1 || options_.maxBatch > engine_.maxSlots()) {
    throw std::invalid_argument("maxBatch must be in 1..engine.maxSlots()");
  }
  for (int s = options_.maxBatch - 1; s >= 0; --s) freeSlots_.push_back(s);
  scheduler_ = std::thread([this] { schedulerLoop(); });
}

Server::~Server() {
  shutdown();
}

std::future<Completion> Server::submit(std::string prompt, int maxNewTokens, SamplingParams sampling) {
  auto request = std::make_unique<Request>();
  request->prompt = std::move(prompt);
  request->maxNewTokens = maxNewTokens;
  request->sampling = sampling;
  return enqueue(std::move(request));
}

std::future<Completion> Server::submitTokens(std::vector<int> promptIds, int maxNewTokens, SamplingParams sampling) {
  auto request = std::make_unique<Request>();
  request->promptIds = std::move(promptIds);
  request->maxNewTokens = maxNewTokens;
  request->sampling = sampling;
  return enqueue(std::move(request));
}

std::future<Completion> Server::enqueue(std::unique_ptr<Request> request) {
  request->id = nextId_.fetch_add(1);
  request->submitted = ServerClock::now();
  std::future<Completion> result = request->done.get_future();
  queue_.push(std::move(request));
  return result;
}

void Server::shutdown() {
  queue_.close();
  if (scheduler_.joinable()) scheduler_.join();
}

MetricsSnapshot Server::metrics() const {
  return metrics_.snapshot();
}

size_t Server::queued() {
  return queue_.size();
}

void Server::schedulerLoop() {
  for (;;) {
    // wait only when nothing is in flight; otherwise take what is there and keep decoding
    for (auto& request : queue_.take(freeSlots_.size(), active_.empty())) admit(std::move(request));
    completeFinished();   // a request may be done after its first token
    if (active_.empty()) {
      if (queue_.closedAndEmpty()) return;
      continue;
    }
    decodeActive();
    completeFinished();
  }
}

void Server::admit(std::unique_ptr<Request> request) {
  Sequence s;
  s.admitted = ServerClock::now();
  s.slot = freeSlots_.back();
  freeSlots_.pop_back();
  s.rng.seed(static_cast<unsigned>(request->id));   // one generator per request (D12)
  try {
    std::vector<int> ids;
    {
      NvtxRange range("tokenize");
      ids = request->promptIds.empty() ? toInts(encode(request->prompt, merges_)) : request->promptIds;
    }
    if (ids.empty()) ids.push_back(' ');   // empty prompt: one space (byte 32)
    const int context = engine_.config().context;
    if (static_cast<int>(ids.size()) > context) ids.erase(ids.begin(), ids.end() - context);   // keep the end
    {
      NvtxRange range("prefill");
      engine_.prefill(s.slot, ids, nullptr);
    }
    int first = 0;
    {
      NvtxRange range("sample");
      engine_.sampleLast({request->sampling}, {s.uniform(s.rng)}, &first);
    }
    s.generated.push_back(first);
    s.firstToken = ServerClock::now();
    request->promptIds = std::move(ids);   // keeps the prompt length for the completion
    s.request = std::move(request);
    active_.push_back(std::move(s));
    metrics_.admitted();
    metrics_.tokens(1);
  } catch (...) {
    engine_.release(s.slot);
    freeSlots_.push_back(s.slot);
    request->done.set_exception(std::current_exception());
  }
}

void Server::decodeActive() {
  std::vector<int> slots, last;
  std::vector<SamplingParams> params;
  std::vector<float> u;
  for (Sequence& s : active_) {
    slots.push_back(s.slot);
    last.push_back(s.generated.back());
    params.push_back(s.request->sampling);
    u.push_back(s.uniform(s.rng));
  }
  std::vector<int> next(active_.size());
  {
    NvtxRange range("decode");
    engine_.decodeStep(slots, last, nullptr);
  }
  {
    NvtxRange range("sample");
    engine_.sampleLast(params, u, next.data());
  }
  for (size_t i = 0; i < active_.size(); ++i) active_[i].generated.push_back(next[i]);
  metrics_.tokens(static_cast<long>(active_.size()));
  metrics_.decodeStep(static_cast<long>(active_.size()));
}

bool Server::isFinished(const Sequence& s) const {
  // no EOS token in this model: a request ends at maxNewTokens or when its cache is full
  return static_cast<int>(s.generated.size()) >= s.request->maxNewTokens ||
         engine_.position(s.slot) >= engine_.config().context;
}

void Server::completeFinished() {
  const auto firstFinished =
      std::stable_partition(active_.begin(), active_.end(), [&](const Sequence& s) { return !isFinished(s); });
  for (auto it = firstFinished; it != active_.end(); ++it) complete(*it);
  active_.erase(firstFinished, active_.end());
}

void Server::complete(Sequence& s) {
  const ServerClock::time_point now = ServerClock::now();
  Completion c;
  c.id = s.request->id;
  c.prompt = s.request->prompt;
  c.tokens = s.generated;
  c.promptTokens = static_cast<int>(s.request->promptIds.size());
  try {
    c.text = decode(fromInts(s.generated), merges_);
  } catch (const std::exception&) {
    c.text = "<tokens outside the tokenizer vocabulary>";
  }
  c.queueMs = msBetween(s.request->submitted, s.admitted);
  c.firstTokenMs = msBetween(s.request->submitted, s.firstToken);
  c.totalMs = msBetween(s.request->submitted, now);
  engine_.release(s.slot);
  freeSlots_.push_back(s.slot);
  metrics_.requestDone();
  s.request->done.set_value(std::move(c));
}

// ---------------------------------------------------------------- MetricsPrinter

MetricsPrinter::MetricsPrinter(Server& server, int periodMs)
    : server_(server), periodMs_(periodMs), thread_([this] { loop(); }) {
}

MetricsPrinter::~MetricsPrinter() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  wake_.notify_one();
  thread_.join();
}

void MetricsPrinter::loop() {
  std::unique_lock<std::mutex> lock(mutex_);
  while (!wake_.wait_for(lock, std::chrono::milliseconds(periodMs_), [&] { return stop_; })) {
    const MetricsSnapshot m = server_.metrics();
    std::printf("[metrics] queued %zu  in flight %d  done %ld  tokens %ld  steps %ld\n", server_.queued(), m.inFlight,
                m.requestsDone, m.tokens, m.decodeSteps);
    std::fflush(stdout);
  }
}

double percentile(std::vector<double> values, double p) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const double rank = p / 100.0 * (values.size() - 1);
  const size_t lo = static_cast<size_t>(rank);
  const size_t hi = std::min(lo + 1, values.size() - 1);
  return values[lo] + (rank - lo) * (values[hi] - values[lo]);
}

}  // namespace tinyllm
