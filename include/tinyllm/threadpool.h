#pragma once
// Persistent thread pool for CPU-mt (concurrency session 09). The caller thread works too, so
// ThreadPool(1) runs everything inline: that is CPU-seq.
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace tinyllm {

class ThreadPool {
 public:
  using RangeFn = std::function<void(size_t begin, size_t end, int part)>;

  explicit ThreadPool(int threads);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int size() const {
    return threads_;
  }

  // Splits [0, n) into size() contiguous parts, runs fn(begin, end, part) on each part (part 0 on
  // the caller thread) and returns when every part is done. One caller at a time.
  void parallelFor(size_t n, const RangeFn& fn);

 private:
  void workerLoop(int part);

  const int threads_;
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable start_;
  std::condition_variable done_;
  const RangeFn* job_ = nullptr;
  size_t n_ = 0;
  long generation_ = 0;
  int pending_ = 0;
  bool stop_ = false;
};

// [begin, end) of part `part` out of `parts` for n items
inline void partRange(size_t n, int parts, int part, size_t& begin, size_t& end) {
  begin = n * part / parts;
  end = n * (part + 1) / parts;
}

}  // namespace tinyllm
