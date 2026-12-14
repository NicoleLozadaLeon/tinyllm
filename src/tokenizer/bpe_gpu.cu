// GPU tokenizer. Each merge round runs on the device:
//   1. count pairs        histogram with atomicAdd in global memory (ec2/07)
//   2. best pair          reduction of a packed key with atomicMin (ec2/08, like the EC2 argmin)
//   3. mark merges        flag[i] = a merge starts at i (the (a, a) runs need the run parity)
//   4. keep + scan        keep[i] = !flag[i-1]; output position = exclusive scan of keep (ec2/09)
//   5. scatter            compaction into the second buffer (ec2/10 filter)
// Only 8 bytes (the best pair) and 8 bytes (the new length) go back to the host per round.
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "cuda_compat.h"
#include "tinyllm/tokenizer.h"

namespace tinyllm {

namespace {

constexpr int kBlock = 256;
constexpr int kScanThreads = 512;
constexpr int kScanBlock = 2 * kScanThreads;   // elements per block of the scan
constexpr int kBins = kMaxVocab * kMaxVocab;
constexpr unsigned long long kNoPair = ~0ull;

__global__ void countPairsKernel(const uint16_t* seq, int n, unsigned* count) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i + 1 < n; i += blockDim.x * gridDim.x) {
    atomicAdd(&count[seq[i] * kMaxVocab + seq[i + 1]], 1u);
  }
}

// key = (0xFFFFFFFF - count) << 32 | pairId: the smallest key has the largest count and, on ties,
// the smallest pairId (decision D03). It also resets count for the next round (no cudaMemset).
__global__ void bestPairKernel(unsigned* count, unsigned long long* best) {
  __shared__ unsigned long long partial[kBlock];
  unsigned long long key = kNoPair;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kBins; i += blockDim.x * gridDim.x) {
    const unsigned c = count[i];
    if (c > 0) {
      count[i] = 0;
      const unsigned long long k = (static_cast<unsigned long long>(0xFFFFFFFFu - c) << 32) | unsigned(i);
      if (k < key) key = k;
    }
  }
  const int t = threadIdx.x;
  partial[t] = key;
  __syncthreads();
  for (int stride = kBlock / 2; stride > 0; stride /= 2) {
    if (t < stride && partial[t + stride] < partial[t]) partial[t] = partial[t + stride];
    __syncthreads();
  }
  if (t == 0 && partial[0] != kNoPair) atomicMin(best, partial[0]);
}

__global__ void markMergesKernel(const uint16_t* seq, int n, uint16_t a, uint16_t b, int* start) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int s = 0;
  if (i + 1 < n && seq[i] == a && seq[i + 1] == b) {
    if (a != b) {
      s = 1;
    } else {   // (a, a): merges at the even offsets of the run (runs are short in real text)
      int runStart = i;
      while (runStart > 0 && seq[runStart - 1] == a) --runStart;
      s = (i - runStart) % 2 == 0;
    }
  }
  start[i] = s;
}

__global__ void keepKernel(const int* start, int n, int* keep) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) keep[i] = !(i > 0 && start[i - 1]);
}

// Blelloch exclusive scan of one block of kScanBlock elements in shared memory (ec2/09).
// Writes the block total to blockSums[blockIdx.x].
__global__ void scanBlockKernel(const int* in, int n, int* out, int* blockSums) {
  __shared__ int temp[kScanBlock];
  const int t = threadIdx.x;
  const int base = blockIdx.x * kScanBlock;
  temp[2 * t] = base + 2 * t < n ? in[base + 2 * t] : 0;
  temp[2 * t + 1] = base + 2 * t + 1 < n ? in[base + 2 * t + 1] : 0;

  int offset = 1;
  for (int d = kScanBlock / 2; d > 0; d /= 2) {   // up-sweep
    __syncthreads();
    if (t < d) {
      const int ai = offset * (2 * t + 1) - 1, bi = offset * (2 * t + 2) - 1;
      temp[bi] += temp[ai];
    }
    offset *= 2;
  }
  __syncthreads();
  if (t == 0) {
    blockSums[blockIdx.x] = temp[kScanBlock - 1];
    temp[kScanBlock - 1] = 0;
  }
  for (int d = 1; d < kScanBlock; d *= 2) {        // down-sweep
    offset /= 2;
    __syncthreads();
    if (t < d) {
      const int ai = offset * (2 * t + 1) - 1, bi = offset * (2 * t + 2) - 1;
      const int left = temp[ai];
      temp[ai] = temp[bi];
      temp[bi] += left;
    }
  }
  __syncthreads();
  if (base + 2 * t < n) out[base + 2 * t] = temp[2 * t];
  if (base + 2 * t + 1 < n) out[base + 2 * t + 1] = temp[2 * t + 1];
}

__global__ void addBlockOffsetsKernel(int* out, int n, const int* offsets) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] += offsets[i / kScanBlock];
}

__global__ void scatterKernel(const uint16_t* seq, const int* start, const int* keep, const int* pos, int n,
                              uint16_t id, uint16_t* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && keep[i]) out[pos[i]] = start[i] ? id : seq[i];
}

template <class T>
T* deviceAlloc(size_t count) {
  T* p = nullptr;
  CHECK(cudaMalloc(&p, (count > 0 ? count : 1) * sizeof(T)));
  return p;
}

// Device buffers for a sequence of at most `capacity` tokens.
class GpuBpe {
 public:
  explicit GpuBpe(const std::string& text) : n_(static_cast<int>(text.size())) {
    if (text.size() >= (1u << 30)) throw std::invalid_argument("text too large for the GPU tokenizer");
    const int capacity = n_ > 0 ? n_ : 1;
    seq_ = deviceAlloc<uint16_t>(capacity);
    out_ = deviceAlloc<uint16_t>(capacity);
    start_ = deviceAlloc<int>(capacity);
    keep_ = deviceAlloc<int>(capacity);
    pos_ = deviceAlloc<int>(capacity);
    count_ = deviceAlloc<unsigned>(kBins);
    best_ = deviceAlloc<unsigned long long>(1);
    CHECK(cudaMemset(count_, 0, sizeof(unsigned) * kBins));
    for (int level = capacity; level > 1;) {      // one level of block sums per recursion of the scan
      level = static_cast<int>(cdiv(level, kScanBlock));
      sums_.push_back(deviceAlloc<int>(level));
      sumsScanned_.push_back(deviceAlloc<int>(level));
    }
    const Tokens bytes = bytesOf(text);
    CHECK(cudaMemcpy(seq_, bytes.data(), bytes.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
  }

  ~GpuBpe() {
    for (void* p : std::vector<void*>{seq_, out_, start_, keep_, pos_, count_, best_}) cudaFree(p);
    for (int* p : sums_) cudaFree(p);
    for (int* p : sumsScanned_) cudaFree(p);
  }

  // Returns false when no pair occurs.
  bool bestPair(Merge& m) {
    if (n_ < 2) return false;
    const unsigned countBlocks = imin(static_cast<int>(cdiv(n_, kBlock)), 1024);
    launch(countPairsKernel, dim3(countBlocks), dim3(kBlock), seq_, n_, count_);
    CHECK(cudaMemcpy(best_, &kNoPair, sizeof kNoPair, cudaMemcpyHostToDevice));
    launch(bestPairKernel, dim3(256), dim3(kBlock), count_, best_);
    unsigned long long key = kNoPair;
    CHECK(cudaMemcpy(&key, best_, sizeof key, cudaMemcpyDeviceToHost));
    CHECK(cudaGetLastError());
    if (key == kNoPair) return false;
    const unsigned pairId = static_cast<unsigned>(key & 0xFFFFFFFFu);
    m = {static_cast<uint16_t>(pairId / kMaxVocab), static_cast<uint16_t>(pairId % kMaxVocab)};
    return true;
  }

  void applyMerge(uint16_t a, uint16_t b, uint16_t id) {
    if (n_ < 2) return;
    const dim3 grid(cdiv(n_, kBlock)), block(kBlock);
    launch(markMergesKernel, grid, block, seq_, n_, a, b, start_);
    launch(keepKernel, grid, block, start_, n_, keep_);
    exclusiveScan(keep_, pos_, n_, 0);
    launch(scatterKernel, grid, block, seq_, start_, keep_, pos_, n_, id, out_);
    int lastPos = 0, lastKeep = 0;
    CHECK(cudaMemcpy(&lastPos, pos_ + n_ - 1, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&lastKeep, keep_ + n_ - 1, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaGetLastError());
    n_ = lastPos + lastKeep;
    std::swap(seq_, out_);
  }

  Tokens download() const {
    Tokens ids(n_);
    if (n_ > 0) CHECK(cudaMemcpy(ids.data(), seq_, n_ * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    return ids;
  }

 private:
  void exclusiveScan(const int* in, int* out, int n, int level) {
    const int blocks = static_cast<int>(cdiv(n, kScanBlock));
    launch(scanBlockKernel, dim3(blocks), dim3(kScanThreads), in, n, out, sums_[level]);
    if (blocks > 1) {
      exclusiveScan(sums_[level], sumsScanned_[level], blocks, level + 1);
      launch(addBlockOffsetsKernel, dim3(cdiv(n, kBlock)), dim3(kBlock), out, n,
             static_cast<const int*>(sumsScanned_[level]));
    }
  }

  int n_;
  uint16_t* seq_ = nullptr;
  uint16_t* out_ = nullptr;
  int* start_ = nullptr;
  int* keep_ = nullptr;
  int* pos_ = nullptr;
  unsigned* count_ = nullptr;
  unsigned long long* best_ = nullptr;
  std::vector<int*> sums_, sumsScanned_;
};

}  // namespace

std::vector<Merge> trainBpeGpu(const std::string& text, int numMerges) {
  if (numMerges < 0 || 256 + numMerges > kMaxVocab) throw std::invalid_argument("numMerges must be in 0..768");
  GpuBpe bpe(text);
  std::vector<Merge> merges;
  for (int r = 0; r < numMerges; ++r) {
    Merge m;
    if (!bpe.bestPair(m)) break;
    merges.push_back(m);
    bpe.applyMerge(m.a, m.b, static_cast<uint16_t>(256 + r));
  }
  return merges;
}

Tokens encodeGpu(const std::string& text, const std::vector<Merge>& merges) {
  GpuBpe bpe(text);
  for (size_t r = 0; r < merges.size(); ++r) bpe.applyMerge(merges[r].a, merges[r].b, static_cast<uint16_t>(256 + r));
  return bpe.download();
}

}  // namespace tinyllm
