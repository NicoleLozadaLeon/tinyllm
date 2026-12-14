#pragma once
// Kernel time: CUDA events with nvcc; Timer of cuda_compat.h (steady_clock) in the emulation,
// because cuda_compat.h does not emulate cudaEvent_t. Include after cuda_compat.h.

#ifdef __CUDACC__
struct GpuTimer {
  cudaEvent_t start, stop;
  GpuTimer() {
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
  }
  ~GpuTimer() {
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
  }
  void begin() {
    cudaEventRecord(start);
  }
  float endMs() {
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, start, stop);
    return ms;
  }
};
#else
struct GpuTimer {
  Timer t;
  void begin() {
    t = Timer();   // Timer starts its clock when it is built
  }
  float endMs() {
    return static_cast<float>(t.ms());
  }
};
#endif
