// GPU engine (naive and opt). The weights go to the device once; the activation buffers, the KV
// cache and the conv history are reserved at the start with their maximum size. In decode only
// small data travel: token ids, slots and positions go in; logits (or only token ids, when the
// opt variant samples on the device) come back.
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_compat.h"
#include "engine/gpu_ops.h"
#include "tinyllm/engine.h"
#include "tinyllm/tokenizer.h"

namespace tinyllm {

namespace {

template <class T>
T* deviceAlloc(size_t count) {
  T* p = nullptr;
  CHECK(cudaMalloc(&p, (count > 0 ? count : 1) * sizeof(T)));
  return p;
}

template <class T>
void toDevice(T* dst, const T* src, size_t count) {
  CHECK(cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyHostToDevice));
}

template <class T>
void toHost(T* dst, const T* src, size_t count) {
  CHECK(cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyDeviceToHost));
}

class GpuEngine : public Engine {
 public:
  GpuEngine(const Weights& w, int maxSlots, Variant variant) : cfg_(w.cfg), slots_(maxSlots), variant_(variant) {
    const Config& c = cfg_;
    if (maxSlots < 1) throw std::invalid_argument("maxSlots must be >= 1");
    if (c.vocab > kMaxVocab) throw std::invalid_argument("the GPU sampler needs vocab <= 1024");
    if (c.context > gpu::kMaxContext) throw std::invalid_argument("the GPU engine needs context <= 4096");
    if (c.headDim() > gpu::kMaxHeadDim) throw std::invalid_argument("the GPU engine needs headDim <= 128");
    const size_t d = c.dModel;

    weights_ = deviceAlloc<float>(w.data.size());
    toDevice(weights_, w.data.data(), w.data.size());
    auto dev = [&](const float* p) { return weights_ + w.offsetOf(p); };
    tokEmb_ = dev(w.tokEmb);
    posEmb_ = dev(w.posEmb);
    lnfW_ = dev(w.lnfW);
    lnfB_ = dev(w.lnfB);
    for (const LayerWeights& L : w.layers) {
      layers_.push_back({dev(L.ln1W), dev(L.ln1B), dev(L.convW), dev(L.convB), dev(L.ln2W), dev(L.ln2B), dev(L.qkvW),
                         dev(L.qkvB), dev(L.projW), dev(L.projB), dev(L.ln3W), dev(L.ln3B), dev(L.fc1W), dev(L.fc1B),
                         dev(L.fc2W), dev(L.fc2B)});
    }

    // KV cache and conv history: slots_ + 1 (the scratch slot of forward())
    kvSlotStride_ = static_cast<size_t>(c.nLayers) * 2 * c.context * d;
    histSlotStride_ = static_cast<size_t>(c.nLayers) * (c.convWidth - 1) * d;
    kv_ = deviceAlloc<float>((slots_ + 1) * kvSlotStride_);
    hist_ = deviceAlloc<float>((slots_ + 1) * histSlotStride_);
    CHECK(cudaMemset(kv_, 0, (slots_ + 1) * kvSlotStride_ * sizeof(float)));
    CHECK(cudaMemset(hist_, 0, (slots_ + 1) * histSlotStride_ * sizeof(float)));

    const size_t rows = std::max(c.context, slots_);
    x_ = deviceAlloc<float>(rows * d);
    xn_ = deviceAlloc<float>(rows * d);
    tmp_ = deviceAlloc<float>(rows * d);
    att_ = deviceAlloc<float>(rows * d);
    qkv_ = deviceAlloc<float>(rows * 3 * d);
    h_ = deviceAlloc<float>(rows * 4 * d);
    logits_ = deviceAlloc<float>(static_cast<size_t>(slots_) * c.vocab);
    ids_ = deviceAlloc<int>(rows);
    slotIds_ = deviceAlloc<int>(slots_);
    positions_ = deviceAlloc<int>(slots_);
    params_ = deviceAlloc<SamplingParams>(slots_);
    uniform_ = deviceAlloc<float>(slots_);
    tokens_ = deviceAlloc<int>(slots_);
    if (variant_ == Variant::Naive) {   // scores [heads][n][n] of the three-kernel attention
      scores_ = deviceAlloc<float>(static_cast<size_t>(c.nHeads) * c.context * c.context);
    }
    pos_.assign(slots_ + 1, 0);
    hostLogits_.resize(static_cast<size_t>(slots_) * c.vocab);
  }

  ~GpuEngine() override {
    for (void* p : std::vector<void*>{weights_, kv_, hist_, x_, xn_, tmp_, att_, qkv_, h_, logits_, ids_, slotIds_,
                                      positions_, params_, uniform_, tokens_, scores_}) {
      if (p) cudaFree(p);
    }
  }

  const Config& config() const override {
    return cfg_;
  }
  std::string name() const override {
    return variant_ == Variant::Naive ? "gpu-naive" : "gpu-opt";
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
  void synchronize() override {
    CHECK(cudaDeviceSynchronize());
  }
  size_t kvBytesPerSlot() const override {
    return kvSlotStride_ * sizeof(float);
  }

  void prefill(int slot, const std::vector<int>& prompt, float* logits) override {
    checkSlot(slot);
    prefillSlot(slot, prompt, logits);
  }

  void forward(const std::vector<int>& tokens, float* lastLogits) override {
    prefillSlot(slots_, tokens, lastLogits);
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
    toDevice(ids_, tokens.data(), B);
    toDevice(slotIds_, slots.data(), B);
    toDevice(positions_, positions.data(), B);

    gpu::embed(tokEmb_, posEmb_, ids_, positions_, B, d, x_);
    for (int l = 0; l < c.nLayers; ++l) {
      const LayerWeights& L = layers_[l];
      layerNorm(x_, L.ln1W, L.ln1B, B, xn_);
      gpu::convStep(xn_, hist_ + static_cast<size_t>(l) * (c.convWidth - 1) * d, histSlotStride_, slotIds_, B,
                    L.convW, L.convB, d, c.convWidth, tmp_);
      gpu::add(x_, tmp_, static_cast<size_t>(B) * d);

      layerNorm(x_, L.ln2W, L.ln2B, B, xn_);
      linear(xn_, L.qkvW, L.qkvB, B, d, 3 * d, qkv_, gpu::kStore);
      float* kvLayer = kv_ + static_cast<size_t>(l) * 2 * c.context * d;
      gpu::storeKv(qkv_, B, slotIds_, 0, positions_, c.nHeads, c.headDim(), c.context, kvSlotStride_, kvLayer);
      if (variant_ == Variant::Naive) {
        gpu::attentionDecodeNaive(qkv_, 3 * d, kvLayer, kvSlotStride_, slotIds_, positions_, B, c.nHeads, c.headDim(),
                                  c.context, c.window, att_);
      } else {
        gpu::attentionDecodeOpt(qkv_, 3 * d, kvLayer, kvSlotStride_, slotIds_, positions_, B, c.nHeads, c.headDim(),
                                c.context, c.window, att_);
      }
      linear(att_, L.projW, L.projB, B, d, d, x_, gpu::kAccumulate);
      mlp(L, B);
    }
    for (int b = 0; b < B; ++b) ++pos_[slots[b]];
    finalLogits(x_, B);
    if (logits) toHost(logits, logits_, static_cast<size_t>(B) * c.vocab);
    CHECK(cudaGetLastError());
  }

  void sampleLast(const std::vector<SamplingParams>& params, const std::vector<float>& u, int* tokens) override {
    const int rows = lastRows_;
    if (params.size() != static_cast<size_t>(rows) || u.size() != params.size()) {
      throw std::invalid_argument("sampleLast needs one SamplingParams and one u per row of the last step");
    }
    if (variant_ == Variant::Naive) {   // copy every logit back and sample on the CPU
      toHost(hostLogits_.data(), logits_, static_cast<size_t>(rows) * cfg_.vocab);
      for (int r = 0; r < rows; ++r) {
        tokens[r] = sampleToken(hostLogits_.data() + static_cast<size_t>(r) * cfg_.vocab, cfg_.vocab, params[r], u[r]);
      }
      return;
    }
    toDevice(params_, params.data(), rows);   // O9: sample on the device, only the ids come back
    toDevice(uniform_, u.data(), rows);
    gpu::sampleRows(logits_, rows, cfg_.vocab, params_, uniform_, tokens_);
    toHost(tokens, tokens_, rows);
    CHECK(cudaGetLastError());
  }

 private:
  void checkSlot(int slot) const {
    if (slot < 0 || slot >= slots_) throw std::out_of_range("slot " + std::to_string(slot) + " out of range");
  }
  void checkToken(int token) const {
    if (token < 0 || token >= cfg_.vocab) throw std::out_of_range("token id " + std::to_string(token) + " out of range");
  }

  void layerNorm(const float* x, const float* g, const float* b, int rows, float* y) {
    if (variant_ == Variant::Naive) {
      gpu::layerNormNaive(x, g, b, rows, cfg_.dModel, y);
    } else {
      gpu::layerNormOpt(x, g, b, rows, cfg_.dModel, y);
    }
  }

  // naive: linear, then GELU or the residual add as separate kernels; opt: fused epilogue
  void linear(const float* x, const float* W, const float* bias, int rows, int in, int out, float* y, int epilogue) {
    if (variant_ == Variant::Opt) {
      gpu::linearOpt(x, W, bias, rows, in, out, y, epilogue);
      return;
    }
    const size_t n = static_cast<size_t>(rows) * out;
    if (epilogue == gpu::kAccumulate) {
      gpu::linearNaive(x, W, bias, rows, in, out, tmp_);
      gpu::add(y, tmp_, n);
    } else {
      gpu::linearNaive(x, W, bias, rows, in, out, y);
      if (epilogue == gpu::kGelu) gpu::gelu(y, n);
    }
  }

  void mlp(const LayerWeights& L, int rows) {
    const int d = cfg_.dModel;
    layerNorm(x_, L.ln3W, L.ln3B, rows, xn_);
    linear(xn_, L.fc1W, L.fc1B, rows, d, 4 * d, h_, gpu::kGelu);
    linear(h_, L.fc2W, L.fc2B, rows, 4 * d, d, x_, gpu::kAccumulate);
  }

  void finalLogits(const float* rowsOfX, int rows) {
    layerNorm(rowsOfX, lnfW_, lnfB_, rows, xn_);
    linear(xn_, tokEmb_, nullptr, rows, cfg_.dModel, cfg_.vocab, logits_, gpu::kStore);
    lastRows_ = rows;
  }

  void prefillSlot(int slot, const std::vector<int>& prompt, float* logits) {
    const Config& c = cfg_;
    const int n = static_cast<int>(prompt.size());
    const int d = c.dModel;
    if (n < 1 || n > c.context) throw std::invalid_argument("the prompt must have 1..context tokens");
    for (int t : prompt) checkToken(t);
    toDevice(ids_, prompt.data(), n);

    gpu::embed(tokEmb_, posEmb_, ids_, nullptr, n, d, x_);
    for (int l = 0; l < c.nLayers; ++l) {
      const LayerWeights& L = layers_[l];
      layerNorm(x_, L.ln1W, L.ln1B, n, xn_);
      gpu::causalConv(xn_, L.convW, L.convB, n, d, c.convWidth, tmp_);
      gpu::saveConvHistory(xn_, n, d, c.convWidth,
                           hist_ + slot * histSlotStride_ + static_cast<size_t>(l) * (c.convWidth - 1) * d);
      gpu::add(x_, tmp_, static_cast<size_t>(n) * d);

      layerNorm(x_, L.ln2W, L.ln2B, n, xn_);
      linear(xn_, L.qkvW, L.qkvB, n, d, 3 * d, qkv_, gpu::kStore);
      float* kvLayer = kv_ + static_cast<size_t>(l) * 2 * c.context * d;
      gpu::storeKv(qkv_, n, nullptr, slot, nullptr, c.nHeads, c.headDim(), c.context, kvSlotStride_, kvLayer);
      const float* K = kvLayer + slot * kvSlotStride_;
      const float* V = K + static_cast<size_t>(c.context) * d;
      if (variant_ == Variant::Naive) {
        gpu::attentionPrefillNaive(qkv_, 3 * d, K, V, n, c.nHeads, c.headDim(), c.context, c.window, scores_, att_);
      } else {
        gpu::attentionPrefillOpt(qkv_, 3 * d, K, V, n, c.nHeads, c.headDim(), c.context, c.window, att_);
      }
      linear(att_, L.projW, L.projB, n, d, d, x_, gpu::kAccumulate);
      mlp(L, n);
    }
    pos_[slot] = n;
    finalLogits(x_ + static_cast<size_t>(n - 1) * d, 1);
    if (logits) toHost(logits, logits_, c.vocab);
    CHECK(cudaGetLastError());
  }

  const Config cfg_;
  const int slots_;
  const Variant variant_;
  float* weights_ = nullptr;
  const float *tokEmb_ = nullptr, *posEmb_ = nullptr, *lnfW_ = nullptr, *lnfB_ = nullptr;
  std::vector<LayerWeights> layers_;   // device pointers
  size_t kvSlotStride_ = 0, histSlotStride_ = 0;
  float *kv_ = nullptr, *hist_ = nullptr;
  float *x_ = nullptr, *xn_ = nullptr, *tmp_ = nullptr, *att_ = nullptr, *qkv_ = nullptr, *h_ = nullptr;
  float *logits_ = nullptr, *uniform_ = nullptr, *scores_ = nullptr;
  int *ids_ = nullptr, *slotIds_ = nullptr, *positions_ = nullptr, *tokens_ = nullptr;
  SamplingParams* params_ = nullptr;
  std::vector<int> pos_;
  std::vector<float> hostLogits_;
  int lastRows_ = 0;
};

}  // namespace

std::unique_ptr<Engine> makeGpuEngine(const Weights& w, int maxSlots, Variant variant) {
  return std::make_unique<GpuEngine>(w, maxSlots, variant);
}

bool gpuIsEmulated() {
  return BY_BACKEND(false, true);
}

std::string gpuName() {
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return "unknown GPU";
  return prop.name;
}

}  // namespace tinyllm
