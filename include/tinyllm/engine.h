#pragma once
// The inference engine: CPU-seq, CPU-mt, GPU-naive and GPU-opt all implement this interface, and
// the tests, the benchmarks and the server only see this interface.
//
// KV cache (decision D08): a pool of maxSlots() slots reserved at the start, layout
// [slot][layer][K|V][head][position][headDim] (the order of model.py), plus the conv history of
// each slot: [slot][layer][convWidth-1][dModel]. One extra internal slot serves forward().
#include <memory>
#include <string>
#include <vector>

#include "tinyllm/sampling.h"
#include "tinyllm/weights.h"

namespace tinyllm {

class Engine {
 public:
  virtual ~Engine() = default;
  virtual const Config& config() const = 0;
  virtual std::string name() const = 0;     // cpu-seq, cpu-mt, gpu-naive, gpu-opt
  virtual int maxSlots() const = 0;

  // Whole prompt of one request: fills the KV cache and the conv history of `slot` and keeps the
  // logits of the last position. Copies them to `logits` (vocab floats) unless it is nullptr.
  virtual void prefill(int slot, const std::vector<int>& prompt, float* logits) = 0;
  // One token per active request: tokens[i] is written at position(slots[i]) of slots[i].
  // Keeps slots.size() rows of logits; copies them to `logits` unless it is nullptr.
  virtual void decodeStep(const std::vector<int>& slots, const std::vector<int>& tokens, float* logits) = 0;
  // One token from each row of logits kept by the last prefill or decodeStep.
  virtual void sampleLast(const std::vector<SamplingParams>& params, const std::vector<float>& u, int* tokens) = 0;

  virtual int position(int slot) const = 0;            // tokens already in the cache of slot
  virtual void setPosition(int slot, int position) = 0; // rewinds a slot (benchmarks)
  virtual void release(int slot) = 0;
  // Whole sequence without a cache (tests, and the "without KV cache" measurement).
  virtual void forward(const std::vector<int>& tokens, float* lastLogits) = 0;
  virtual void synchronize() {}                         // waits for the GPU (timing)
  virtual size_t kvBytesPerSlot() const = 0;
};

enum class Variant { Naive, Opt };

std::unique_ptr<Engine> makeCpuEngine(const Weights& w, int maxSlots, int threads);   // threads 1 = CPU-seq
std::unique_ptr<Engine> makeGpuEngine(const Weights& w, int maxSlots, Variant variant);
// "cpu-seq", "cpu-mt", "gpu-naive" or "gpu-opt"
std::unique_ptr<Engine> makeEngine(const std::string& impl, const Weights& w, int maxSlots, int threads);

bool gpuIsEmulated();     // true when the .cu files were compiled with common/cuda_compat.h
std::string gpuName();

}  // namespace tinyllm
