#include "tinyllm/weights.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

namespace tinyllm {

namespace {

constexpr size_t kHeaderBytes = 4 + 4 + 7 * 4;

size_t layerFloats(const Config& c) {
  const size_t d = c.dModel;
  return 2 * d                              // ln1
         + d * c.convWidth + d              // conv
         + 2 * d                            // ln2
         + 3 * d * d + 3 * d                // qkv
         + d * d + d                        // proj
         + 2 * d                            // ln3
         + 4 * d * d + 4 * d                // fc1
         + 4 * d * d + d;                   // fc2
}

void bindPointers(Weights& w) {
  const Config& c = w.cfg;
  const size_t d = c.dModel;
  const float* p = w.data.data();
  auto take = [&](size_t n) {
    const float* t = p;
    p += n;
    return t;
  };
  w.tokEmb = take(static_cast<size_t>(c.vocab) * d);
  w.posEmb = take(static_cast<size_t>(c.context) * d);
  w.layers.resize(c.nLayers);
  for (LayerWeights& L : w.layers) {
    L.ln1W = take(d);
    L.ln1B = take(d);
    L.convW = take(d * c.convWidth);
    L.convB = take(d);
    L.ln2W = take(d);
    L.ln2B = take(d);
    L.qkvW = take(3 * d * d);
    L.qkvB = take(3 * d);
    L.projW = take(d * d);
    L.projB = take(d);
    L.ln3W = take(d);
    L.ln3B = take(d);
    L.fc1W = take(4 * d * d);
    L.fc1B = take(4 * d);
    L.fc2W = take(4 * d * d);
    L.fc2B = take(d);
  }
  w.lnfW = take(d);
  w.lnfB = take(d);
}

}  // namespace

void checkConfig(const Config& c) {
  if (c.vocab <= 0 || c.dModel <= 0 || c.nLayers <= 0 || c.nHeads <= 0 || c.context <= 0 || c.convWidth <= 0 ||
      c.window < 0 || c.dModel % c.nHeads != 0) {
    throw std::runtime_error("invalid model configuration in the weights header");
  }
}

size_t expectedFloats(const Config& c) {
  const size_t d = c.dModel;
  return static_cast<size_t>(c.vocab) * d + static_cast<size_t>(c.context) * d + c.nLayers * layerFloats(c) + 2 * d;
}

Weights loadWeights(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  char magic[4];
  uint32_t version = 0;
  int32_t h[7];
  const bool headerOk = std::fread(magic, 1, 4, f) == 4 && std::fread(&version, 4, 1, f) == 1 &&
                        std::fread(h, 4, 7, f) == 7;
  if (!headerOk || std::memcmp(magic, "TLLM", 4) != 0 || version != 1) {
    std::fclose(f);
    throw std::runtime_error(path + " is not a TLLM version 1 weights file");
  }
  Weights w;
  w.cfg = {h[0], h[1], h[2], h[3], h[4], h[5], h[6]};
  checkConfig(w.cfg);

  const size_t n = expectedFloats(w.cfg);
  std::fseek(f, 0, SEEK_END);
  const long bytes = std::ftell(f);
  std::fseek(f, static_cast<long>(kHeaderBytes), SEEK_SET);
  if (bytes < 0 || static_cast<size_t>(bytes) != kHeaderBytes + n * sizeof(float)) {
    std::fclose(f);
    throw std::runtime_error(path + ": the header announces " + std::to_string(n) + " floats (" +
                             std::to_string(kHeaderBytes + n * 4) + " bytes) but the file has " +
                             std::to_string(bytes) + " bytes");
  }
  w.data.resize(n);
  const size_t got = std::fread(w.data.data(), sizeof(float), n, f);
  std::fclose(f);
  if (got != n) throw std::runtime_error("short read of " + path);
  bindPointers(w);
  return w;
}

Weights randomWeights(const Config& cfg, unsigned seed) {
  checkConfig(cfg);
  Weights w;
  w.cfg = cfg;
  w.data.resize(expectedFloats(cfg));
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.f, 0.02f);
  for (float& v : w.data) v = normal(rng);
  bindPointers(w);

  // LayerNorm weights around 1 and larger conv filters, as after a little training
  float* base = w.data.data();
  auto writable = [&](const float* p) { return base + w.offsetOf(p); };
  std::normal_distribution<float> around1(1.f, 0.1f), conv(0.f, 0.5f);
  const int d = cfg.dModel;
  auto ones = [&](const float* p) {
    float* q = writable(p);
    for (int i = 0; i < d; ++i) q[i] = around1(rng);
  };
  for (const LayerWeights& L : w.layers) {
    ones(L.ln1W);
    ones(L.ln2W);
    ones(L.ln3W);
    float* c = writable(L.convW);
    for (int i = 0; i < d * cfg.convWidth; ++i) c[i] = conv(rng);
  }
  ones(w.lnfW);
  return w;
}

}  // namespace tinyllm
