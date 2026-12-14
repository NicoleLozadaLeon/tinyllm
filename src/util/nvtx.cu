#include "tinyllm/nvtx.h"

#ifdef __CUDACC__
#include <nvtx3/nvToolsExt.h>

namespace tinyllm {
void nvtxPush(const char* name) {
  nvtxRangePushA(name);
}
void nvtxPop() {
  nvtxRangePop();
}
}  // namespace tinyllm

#else

namespace tinyllm {
void nvtxPush(const char*) {
}
void nvtxPop() {
}
}  // namespace tinyllm

#endif
