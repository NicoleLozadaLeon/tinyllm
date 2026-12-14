#pragma once
// NVTX ranges for Nsight Systems. The functions live in src/util/nvtx.cu: with nvcc they call
// nvtxRangePushA / nvtxRangePop, in the CPU build they do nothing. g++ never sees an NVTX header.

namespace tinyllm {

void nvtxPush(const char* name);
void nvtxPop();

class NvtxRange {
 public:
  explicit NvtxRange(const char* name) {
    nvtxPush(name);
  }
  ~NvtxRange() {
    nvtxPop();
  }
  NvtxRange(const NvtxRange&) = delete;
  NvtxRange& operator=(const NvtxRange&) = delete;
};

}  // namespace tinyllm
