#include "accelerator.h"

#include <cstdlib>

#if defined(GPUOffloadingOff)

void tarch::gpuAbort() { std::abort(); }

#endif
