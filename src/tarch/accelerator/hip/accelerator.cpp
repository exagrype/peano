#include "tarch/accelerator/accelerator.h"

#if defined(GPUOffloadingHIP) && defined(__HIPCC__)

/**
 * Will be needed to couple HIP with OpenMP for AMD GPUs.
 */
#include <hip/hip_runtime.h>

void tarch::gpuAbort() {}

#endif
