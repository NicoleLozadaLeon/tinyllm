// CPU engine. threads == 1 is CPU-seq; threads > 1 is CPU-mt (same code, the ops get a pool).
#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include "tinyllm/engine.h"
#include "tinyllm/ops.h"
#include "tinyllm/tokenizer.h"

namespace tinyllm {

namespace {

class CpuEngine : public Engine {
 public:
  CpuEngine(const Weights& w, int maxSlots, int threads)
      : w_(w), cfg_(w.cfg), slots_(maxSlots), pool_(threads) {
    const Config& c = cfg_;
    if (maxSlots < 1) throw std::invalid_argument("maxSlots must be >= 1");
    const size_t d = c.dModel;
    kvSlotFloats_ = static_cast<size_t>(c.nLayers) * 2 * c.context * d;
    histSlotFloats_ = static_cast<size_t>(c.nLayers) * (c.convWidth - 1) * d;
    kv_.assign((slots_ + 1) * kvSlotFloats_, 0.f);   // +1: the scratch slot of forward()
    hist_.assign((slots_ + 1) * histSlotFloats_, 0.f);
    pos_.assign(slots_ + 1, 0);
    const size_t rows = std::max(c.context, slots_);
    x_.resize(rows * d);
    xn_.resize(rows * d);
    tmp_.resize(rows * d);
    att_.resize(rows * d);
    qkv_.resize(rows * 3 * d);
    h_.resize(rows * 4 * d);
    logits_.resize(static_cast<size_t>(slots_) * c.vocab);
  }

  const Config& config() const override {
    return cfg_;
  }
  std::string name() const override {
    return pool_.size() == 1 ? "cpu-seq" : "cpu-mt";
  }
  int maxSlots() const override {
    return slots_;
  }
  int position(int slot) const override {
    checkSlot(slot);
    return pos_[slot];
  }
  void setPosition(int slot, int position) override {
    checkSlot(slot);
    if (position < 0 || position > pos_[slot]) throw std::invalid_argument("setPosition can only rewind");
    pos_[slot] = position;
  }
  void release(int slot) override {
    checkSlot(slot);
    pos_[slot] = 0;
  }
  size_t kvBytesPerSlot() const override {
    return kvSlotFloats_ * sizeof(float);
  }

  void prefill(int slot, const std::vector<int>& prompt, float* logits) override {
    checkSlot(slot);
    prefillSlot(slot, prompt, logits);
  }

  void forward(const std::vector<int>& tokens, float* lastLogits) override {
    prefillSlot(slots_, tokens, lastLogits);   // the scratch slot
    pos_[slots_] = 0;
  }

  void decodeStep(const std::vector<int>& slots, const std::vector<int>& tokens, float* logits) override {
    const Config& c = cfg_;
    const int B = static_cast<int>(slots.size());
    const int d = c.dModel;
    if (B < 1 || B > slots_ || tokens.size() != slots.size()) throw std::invalid_argument("bad decode batch");
    std::vector<int> positions(B);
    for (int b = 0; b < B; ++b) {
      checkSlot(slots[b]);
      checkToken(tokens[b]);
      positions[b] = pos_[slots[b]];
      if (positions[b] >= c.context) throw std::runtime_error("the KV cache of a slot is full");
    }
    ThreadPool* p = pool();

    cpu::embed(w_, tokens.data(), positions.data(), B, x_.data());
    for (int l = 0; l < c.nLayers; ++l) {
      const LayerWeights& L = w_.layers[l];
      cpu::layerNorm(x_.data(), L.ln1W, L.ln1B, B, d, xn_.data(), p);
      for (int b = 0; b < B; ++b) {
        cpu::convStep(xn_.data() + b * d, history(slots[b], l), L.convW, L.convB, d, c.convWidth,
                      tmp_.data() + b * d);
      }
      cpu::addInPlace(x_.data(), tmp_.data(), static_cast<size_t>(B) * d);

      cpu::layerNorm(x_.data(), L.ln2W, L.ln2B, B, d, xn_.data(), p);
      cpu::linear(xn_.data(), L.qkvW, L.qkvB, B, d, 3 * d, qkv_.data(), p);
      for (int b = 0; b < B; ++b) storeKv(slots[b], l, qkv_.data() + static_cast<size_t>(b) * 3 * d, positions[b]);
      // one call per request: each request reads its own cache; heads in parallel
      for (int b = 0; b < B; ++b) {
        cpu::attention(qkv_.data() + static_cast<size_t>(b) * 3 * d, 3 * d, keys(slots[b], l), values(slots[b], l),
                       c.context, 1, positions[b], c.nHeads, c.headDim(), c.window, att_.data() + b * d, p);
      }
      projectAndAdd(L, B);
      mlp(L, B);
    }
    for (int b = 0; b < B; ++b) ++pos_[slots[b]];
    finalLogits(x_.data(), B);
    if (logits) std::memcpy(logits, logits_.data(), static_cast<size_t>(B) * c.vocab * sizeof(float));
  }

  void sampleLast(const std::vector<SamplingParams>& params, const std::vector<float>& u, int* tokens) override {
    if (params.size() != static_cast<size_t>(lastRows_) || u.size() != params.size()) {
      throw std::invalid_argument("sampleLast needs one SamplingParams and one u per row of the last step");
    }
    for (int r = 0; r < lastRows_; ++r) {
      tokens[r] = sampleToken(logits_.data() + static_cast<size_t>(r) * cfg_.vocab, cfg_.vocab, params[r], u[r]);
    }
  }

 private:
  ThreadPool* pool() {
    return pool_.size() > 1 ? &pool_ : nullptr;
  }
  void checkSlot(int slot) const {
    if (slot < 0 || slot >= slots_) throw std::out_of_range("slot " + std::to_string(slot) + " out of range");
  }
  void checkToken(int token) const {
    if (token < 0 || token >= cfg_.vocab) throw std::out_of_range("token id " + std::to_string(token) + " out of range");
  }
  float* keys(int slot, int layer) {
    return kv_.data() + slot * kvSlotFloats_ + static_cast<size_t>(layer) * 2 * cfg_.context * cfg_.dModel;
  }
  float* values(int slot, int layer) {
    return keys(slot, layer) + static_cast<size_t>(cfg_.context) * cfg_.dModel;
  }
  float* history(int slot, int layer) {
    return hist_.data() + slot * histSlotFloats_ + static_cast<size_t>(layer) * (cfg_.convWidth - 1) * cfg_.dModel;
  }

  // k and v of one row of qkv go to [head][position][headDim]
  void storeKv(int slot, int layer, const float* qkvRow, int position) {
    const int d = cfg_.dModel, hd = cfg_.headDim();
    float* K = keys(slot, layer);
    float* V = values(slot, layer);
    for (int h = 0; h < cfg_.nHeads; ++h) {
      const size_t dst = (static_cast<size_t>(h) * cfg_.context + position) * hd;
      std::memcpy(K + dst, qkvRow + d + h * hd, hd * sizeof(float));
      std::memcpy(V + dst, qkvRow + 2 * d + h * hd, hd * sizeof(float));
    }
  }

  void projectAndAdd(const LayerWeights& L, int rows) {
    const int d = cfg_.dModel;
    cpu::linear(att_.data(), L.projW, L.projB, rows, d, d, tmp_.data(), pool());
    cpu::addInPlace(x_.data(), tmp_.data(), static_cast<size_t>(rows) * d);
  }

  void mlp(const LayerWeights& L, int rows) {
    const int d = cfg_.dModel;
    ThreadPool* p = pool();
    cpu::layerNorm(x_.data(), L.ln3W, L.ln3B, rows, d, xn_.data(), p);
    cpu::linear(xn_.data(), L.fc1W, L.fc1B, rows, d, 4 * d, h_.data(), p);
    cpu::gelu(h_.data(), static_cast<size_t>(rows) * 4 * d, p);
    cpu::linear(h_.data(), L.fc2W, L.fc2B, rows, 4 * d, d, tmp_.data(), p);
    cpu::addInPlace(x_.data(), tmp_.data(), static_cast<size_t>(rows) * d);
  }

  // final LayerNorm + un-embedding (tied weights: W = tokEmb, [vocab][dModel])
  void finalLogits(const float* rowsOfX, int rows) {
    const int d = cfg_.dModel;
    cpu::layerNorm(rowsOfX, w_.lnfW, w_.lnfB, rows, d, xn_.data(), pool());
    cpu::linear(xn_.data(), w_.tokEmb, nullptr, rows, d, cfg_.vocab, logits_.data(), pool());
    lastRows_ = rows;
  }

  void prefillSlot(int slot, const std::vector<int>& prompt, float* logits) {
    const Config& c = cfg_;
    const int n = static_cast<int>(prompt.size());
    const int d = c.dModel;
    if (n < 1 || n > c.context) throw std::invalid_argument("the prompt must have 1..context tokens");
    for (int t : prompt) checkToken(t);
    ThreadPool* p = pool();

    cpu::embed(w_, prompt.data(), nullptr, n, x_.data());
    for (int l = 0; l < c.nLayers; ++l) {
      const LayerWeights& L = w_.layers[l];
      cpu::layerNorm(x_.data(), L.ln1W, L.ln1B, n, d, xn_.data(), p);
      cpu::causalConv(xn_.data(), L.convW, L.convB, n, d, c.convWidth, tmp_.data());
      cpu::convHistory(xn_.data(), n, d, c.convWidth, history(slot, l));
      cpu::addInPlace(x_.data(), tmp_.data(), static_cast<size_t>(n) * d);

      cpu::layerNorm(x_.data(), L.ln2W, L.ln2B, n, d, xn_.data(), p);
      cpu::linear(xn_.data(), L.qkvW, L.qkvB, n, d, 3 * d, qkv_.data(), p);
      for (int t = 0; t < n; ++t) storeKv(slot, l, qkv_.data() + static_cast<size_t>(t) * 3 * d, t);
      cpu::attention(qkv_.data(), 3 * d, keys(slot, l), values(slot, l), c.context, n, 0, c.nHeads, c.headDim(),
                     c.window, att_.data(), p);
      projectAndAdd(L, n);
      mlp(L, n);
    }
    pos_[slot] = n;
    finalLogits(x_.data() + static_cast<size_t>(n - 1) * d, 1);
    if (logits) std::memcpy(logits, logits_.data(), c.vocab * sizeof(float));
  }

  const Weights& w_;
  const Config cfg_;
  const int slots_;
  ThreadPool pool_;
  size_t kvSlotFloats_ = 0, histSlotFloats_ = 0;
  std::vector<float> kv_, hist_;
  std::vector<int> pos_;
  std::vector<float> x_, xn_, tmp_, att_, qkv_, h_, logits_;
  int lastRows_ = 0;
};

}  // namespace

std::unique_ptr<Engine> makeCpuEngine(const Weights& w, int maxSlots, int threads) {
  return std::make_unique<CpuEngine>(w, maxSlots, threads);
}

std::unique_ptr<Engine> makeEngine(const std::string& impl, const Weights& w, int maxSlots, int threads) {
  if (impl == "cpu-seq") return makeCpuEngine(w, maxSlots, 1);
  if (impl == "cpu-mt") return makeCpuEngine(w, maxSlots, threads);
  if (impl == "gpu-naive") return makeGpuEngine(w, maxSlots, Variant::Naive);
  if (impl == "gpu-opt") return makeGpuEngine(w, maxSlots, Variant::Opt);
  throw std::invalid_argument("unknown engine " + impl + " (cpu-seq, cpu-mt, gpu-naive, gpu-opt)");
}

}  // namespace tinyllm
