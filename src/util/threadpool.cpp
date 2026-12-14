#include "tinyllm/threadpool.h"

#include <algorithm>

namespace tinyllm {

ThreadPool::ThreadPool(int threads) : threads_(std::max(1, threads)) {
  for (int part = 1; part < threads_; ++part) workers_.emplace_back([this, part] { workerLoop(part); });
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  start_.notify_all();
  for (std::thread& worker : workers_) worker.join();
}

void ThreadPool::parallelFor(size_t n, const RangeFn& fn) {
  if (threads_ == 1) {
    fn(0, n, 0);
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    job_ = &fn;
    n_ = n;
    pending_ = threads_ - 1;
    ++generation_;
  }
  start_.notify_all();

  size_t begin, end;
  partRange(n, threads_, 0, begin, end);
  fn(begin, end, 0);

  std::unique_lock<std::mutex> lock(mutex_);
  done_.wait(lock, [&] { return pending_ == 0; });
  job_ = nullptr;
}

void ThreadPool::workerLoop(int part) {
  long seen = 0;
  for (;;) {
    const RangeFn* job;
    size_t n;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      start_.wait(lock, [&] { return stop_ || generation_ != seen; });
      if (stop_) return;
      seen = generation_;
      job = job_;
      n = n_;
    }
    size_t begin, end;
    partRange(n, threads_, part, begin, end);
    (*job)(begin, end, part);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (--pending_ == 0) done_.notify_one();
    }
  }
}

}  // namespace tinyllm
