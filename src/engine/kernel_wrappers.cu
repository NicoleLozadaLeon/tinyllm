#include <cstring>
#include <stdexcept>
#include <vector>

#include "cuda_compat.h"
#include "engine/gpu_ops.h"
#include "engine/gpu_timer.cuh"
#include "tinyllm/kernels.h"

namespace tinyllm {

namespace {

// device buffer that frees itself
template <class T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t count) : count_(count > 0 ? count : 1) {
    CHECK(cudaMalloc(&ptr_, count_ * sizeof(T)));
  }
  ~DeviceBuffer() {
    cudaFree(ptr_);
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  T* get() const {
    return ptr_;
  }
  void upload(const T* host, size_t count, size_t offset = 0) {
    CHECK(cudaMemcpy(ptr_ + offset, host, count * sizeof(T), cudaMemcpyHostToDevice));
  }
  void download(T* host, size_t count) const {
    CHECK(cudaMemcpy(host, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
  }

 private:
  size_t count_;
  T* ptr_ = nullptr;
};

// end to end = what happens between start() and finish(): copies + kernel
struct Measure {
  Timer total;
  GpuTimer kernel;
  KernelTimes times;
  void start() {
    cudaDeviceSynchronize();
    total = Timer();
  }
  void kernelBegin() {
    kernel.begin();
  }
  void kernelEnd() {
    times.kernelMs = kernel.endMs();
  }
  KernelTimes finish() {
    times.endToEndMs = static_cast<float>(total.ms());
    CHECK(cudaGetLastError());
    return times;
  }
};

}  // namespace

KernelTimes gpuLayerNorm(const float* x, const float* g, const float* b, int rows, int d, float* y, Variant v) {
  const size_t n = static_cast<size_t>(rows) * d;
  DeviceBuffer<float> dx(n), dg(d), db(d), dy(n);
  Measure m;
  m.start();
  dx.upload(x, n);
  dg.upload(g, d);
  db.upload(b, d);
  m.kernelBegin();
  if (v == Variant::Naive) {
    gpu::layerNormNaive(dx.get(), dg.get(), db.get(), rows, d, dy.get());
  } else {
    gpu::layerNormOpt(dx.get(), dg.get(), db.get(), rows, d, dy.get());
  }
  m.kernelEnd();
  dy.download(y, n);
  return m.finish();
}

KernelTimes gpuLinear(const float* x, const float* W, const float* bias, int rows, int in, int out, float* y,
                      int epilogue, Variant v) {
  const size_t nx = static_cast<size_t>(rows) * in, nw = static_cast<size_t>(out) * in,
               ny = static_cast<size_t>(rows) * out;
  DeviceBuffer<float> dx(nx), dW(nw), db(out), dy(ny), dtmp(ny);
  Measure m;
  m.start();
  dx.upload(x, nx);
  dW.upload(W, nw);
  if (bias) db.upload(bias, out);
  if (epilogue == gpu::kAccumulate) dy.upload(y, ny);
  const float* dbias = bias ? db.get() : nullptr;
  m.kernelBegin();
  if (v == Variant::Opt) {
    gpu::linearOpt(dx.get(), dW.get(), dbias, rows, in, out, dy.get(), epilogue);
  } else if (epilogue == gpu::kStore) {
    gpu::linearNaive(dx.get(), dW.get(), dbias, rows, in, out, dy.get());
  } else if (epilogue == gpu::kGelu) {   // naive: separate kernels
    gpu::linearNaive(dx.get(), dW.get(), dbias, rows, in, out, dy.get());
    gpu::gelu(dy.get(), ny);
  } else {
    gpu::linearNaive(dx.get(), dW.get(), dbias, rows, in, out, dtmp.get());
    gpu::add(dy.get(), dtmp.get(), ny);
  }
  m.kernelEnd();
  dy.download(y, ny);
  return m.finish();
}

KernelTimes gpuLinearStep(const float* x, const float* W, const float* bias, int rows, int in, int out, float* y,
                          int epilogue, int step) {
  if (step < 0 || step > kLinearSteps - 1) throw std::invalid_argument("gpuLinearStep: step must be 0..4");
  const size_t nx = static_cast<size_t>(rows) * in, nw = static_cast<size_t>(out) * in,
               ny = static_cast<size_t>(rows) * out;
  DeviceBuffer<float> dx(nx), dW(nw), db(out), dy(ny), dtmp(ny);
  Measure m;
  m.start();
  dx.upload(x, nx);
  dW.upload(W, nw);
  if (bias) db.upload(bias, out);
  if (epilogue == gpu::kAccumulate) dy.upload(y, ny);
  const float* dbias = bias ? db.get() : nullptr;
  m.kernelBegin();
  if (step == 4) {   // the epilogue inside the GEMM
    gpu::linearGemm64(dx.get(), dW.get(), dbias, rows, in, out, dy.get(), epilogue);
  } else {           // steps 0-3: the product, then the epilogue as its own kernel
    float* target = epilogue == gpu::kAccumulate ? dtmp.get() : dy.get();
    if (step == 0) {
      gpu::linearNaive(dx.get(), dW.get(), dbias, rows, in, out, target);
    } else if (step == 3) {
      gpu::linearGemm64(dx.get(), dW.get(), dbias, rows, in, out, target, gpu::kStore);
    } else {
      gpu::linearTiled16(dx.get(), dW.get(), dbias, rows, in, out, target, step == 2);
    }
    if (epilogue == gpu::kGelu) gpu::gelu(dy.get(), ny);
    if (epilogue == gpu::kAccumulate) gpu::add(dy.get(), dtmp.get(), ny);
  }
  m.kernelEnd();
  dy.download(y, ny);
  return m.finish();
}

KernelTimes gpuGelu(float* x, size_t n) {
  DeviceBuffer<float> dx(n);
  Measure m;
  m.start();
  dx.upload(x, n);
  m.kernelBegin();
  gpu::gelu(dx.get(), n);
  m.kernelEnd();
  dx.download(x, n);
  return m.finish();
}

KernelTimes gpuCausalConv(const float* xn, const float* W, const float* b, int rows, int d, int width, float* y) {
  const size_t n = static_cast<size_t>(rows) * d;
  DeviceBuffer<float> dx(n), dW(static_cast<size_t>(d) * width), db(d), dy(n);
  Measure m;
  m.start();
  dx.upload(xn, n);
  dW.upload(W, static_cast<size_t>(d) * width);
  db.upload(b, d);
  m.kernelBegin();
  gpu::causalConv(dx.get(), dW.get(), db.get(), rows, d, width, dy.get());
  m.kernelEnd();
  dy.download(y, n);
  return m.finish();
}

KernelTimes gpuAttentionPrefill(const float* q, const float* K, const float* V, int n, int nHeads, int headDim,
                                int window, float* out, Variant v) {
  const int d = nHeads * headDim;
  const size_t nq = static_cast<size_t>(n) * d;
  DeviceBuffer<float> dq(nq), dK(nq), dV(nq), dout(nq);
  DeviceBuffer<float> scores(v == Variant::Naive ? static_cast<size_t>(nHeads) * n * n : 1);
  Measure m;
  m.start();
  dq.upload(q, nq);
  dK.upload(K, nq);
  dV.upload(V, nq);
  m.kernelBegin();
  if (v == Variant::Naive) {   // context = n: K and V are [heads][n][headDim]
    gpu::attentionPrefillNaive(dq.get(), d, dK.get(), dV.get(), n, nHeads, headDim, n, window, scores.get(), dout.get());
  } else {
    gpu::attentionPrefillOpt(dq.get(), d, dK.get(), dV.get(), n, nHeads, headDim, n, window, dout.get());
  }
  m.kernelEnd();
  dout.download(out, nq);
  return m.finish();
}

KernelTimes gpuAttentionPrefillStep(const float* q, const float* K, const float* V, int n, int nHeads, int headDim,
                                    int window, float* out, int step) {
  if (step < 0 || step > kAttentionSteps - 1) throw std::invalid_argument("gpuAttentionPrefillStep: step must be 0..2");
  const int d = nHeads * headDim;
  const size_t nq = static_cast<size_t>(n) * d;
  DeviceBuffer<float> dq(nq), dK(nq), dV(nq), dout(nq);
  DeviceBuffer<float> scores(step == 0 ? static_cast<size_t>(nHeads) * n * n : 1);
  Measure m;
  m.start();
  dq.upload(q, nq);
  dK.upload(K, nq);
  dV.upload(V, nq);
  m.kernelBegin();
  if (step == 0) {
    gpu::attentionPrefillNaive(dq.get(), d, dK.get(), dV.get(), n, nHeads, headDim, n, window, scores.get(), dout.get());
  } else if (step == 1) {
    gpu::attentionPrefillFlash16(dq.get(), d, dK.get(), dV.get(), n, nHeads, headDim, n, window, dout.get());
  } else {
    gpu::attentionPrefillOpt(dq.get(), d, dK.get(), dV.get(), n, nHeads, headDim, n, window, dout.get());
  }
  m.kernelEnd();
  dout.download(out, nq);
  return m.finish();
}

KernelTimes gpuAttentionDecode(const float* q, const float* K, const float* V, const int* positions, int batch,
                               int nHeads, int headDim, int context, int window, float* out, Variant v) {
  const int d = nHeads * headDim;
  const size_t perCache = static_cast<size_t>(context) * d;   // K (or V) of one request
  const size_t slotStride = 2 * perCache;                       // the engine layout: K then V
  DeviceBuffer<float> dq(static_cast<size_t>(batch) * d), dkv(batch * slotStride), dout(static_cast<size_t>(batch) * d);
  DeviceBuffer<int> dslots(batch), dpos(batch);
  std::vector<int> slots(batch);
  for (int b = 0; b < batch; ++b) slots[b] = b;
  Measure m;
  m.start();
  dq.upload(q, static_cast<size_t>(batch) * d);
  for (int b = 0; b < batch; ++b) {
    dkv.upload(K + b * perCache, perCache, b * slotStride);
    dkv.upload(V + b * perCache, perCache, b * slotStride + perCache);
  }
  dslots.upload(slots.data(), batch);
  dpos.upload(positions, batch);
  m.kernelBegin();
  if (v == Variant::Naive) {
    gpu::attentionDecodeNaive(dq.get(), d, dkv.get(), slotStride, dslots.get(), dpos.get(), batch, nHeads, headDim,
                              context, window, dout.get());
  } else {
    gpu::attentionDecodeOpt(dq.get(), d, dkv.get(), slotStride, dslots.get(), dpos.get(), batch, nHeads, headDim,
                            context, window, dout.get());
  }
  m.kernelEnd();
  dout.download(out, static_cast<size_t>(batch) * d);
  return m.finish();
}

KernelTimes gpuSample(const float* logits, int rows, int vocab, const SamplingParams* params, const float* u,
                      int* tokens, Variant v) {
  const size_t n = static_cast<size_t>(rows) * vocab;
  DeviceBuffer<float> dlogits(n), du(rows);
  DeviceBuffer<SamplingParams> dparams(rows);
  DeviceBuffer<int> dtokens(rows);
  dlogits.upload(logits, n);   // the logits are already on the device in the engine: not timed
  Measure m;
  m.start();
  if (v == Variant::Naive) {   // copy the logits back, sample on the CPU
    std::vector<float> host(n);
    m.kernelBegin();
    dlogits.download(host.data(), n);
    for (int r = 0; r < rows; ++r) tokens[r] = sampleToken(host.data() + static_cast<size_t>(r) * vocab, vocab, params[r], u[r]);
    m.kernelEnd();
    return m.finish();
  }
  dparams.upload(params, rows);
  du.upload(u, rows);
  m.kernelBegin();
  gpu::sampleRows(dlogits.get(), rows, vocab, dparams.get(), du.get(), dtokens.get());
  m.kernelEnd();
  dtokens.download(tokens, rows);
  return m.finish();
}

}  // namespace tinyllm
