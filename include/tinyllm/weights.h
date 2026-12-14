#pragma once
// weights.bin of reference/export.py (python export.py --format): magic 'TLLM', version 1,
// 7 int32 (vocab, d_model, layers, heads, context, conv width, window), then float32 tensors.
#include <cstddef>
#include <string>
#include <vector>

namespace tinyllm {

struct Config {
  int vocab = 0, dModel = 0, nLayers = 0, nHeads = 0, context = 0, convWidth = 0, window = 0;
  int headDim() const {
    return dModel / nHeads;
  }
};

// Pointers into Weights::data, in the order of WEIGHT_ORDER_DOC. Every matrix is [out][in] row-major.
struct LayerWeights {
  const float *ln1W, *ln1B, *convW, *convB, *ln2W, *ln2B, *qkvW, *qkvB, *projW, *projB, *ln3W, *ln3B,
      *fc1W, *fc1B, *fc2W, *fc2B;
};

struct Weights {
  Config cfg;
  std::vector<float> data;   // every tensor of the file, in file order
  const float* tokEmb = nullptr;
  const float* posEmb = nullptr;
  const float* lnfW = nullptr;
  const float* lnfB = nullptr;
  std::vector<LayerWeights> layers;

  Weights() = default;
  Weights(Weights&&) = default;              // moving a vector keeps its buffer: the pointers stay valid
  Weights& operator=(Weights&&) = default;
  Weights(const Weights&) = delete;          // a copy would point into the old buffer
  Weights& operator=(const Weights&) = delete;

  size_t offsetOf(const float* p) const {
    return static_cast<size_t>(p - data.data());
  }
};

size_t expectedFloats(const Config& cfg);
Weights loadWeights(const std::string& path);
// Random weights in the same layout (tests that do not need an export)
Weights randomWeights(const Config& cfg, unsigned seed);
void checkConfig(const Config& cfg);

}  // namespace tinyllm
