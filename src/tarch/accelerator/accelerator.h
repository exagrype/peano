// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "Device.h"
#include "tarch/memory/memory.h"

#include "tarch/multicore/multicore.h"
#include "tarch/compiler/CompilerSpecificSettings.h"

#if !defined(GPUOffloadingOMP) and !defined(GPUOffloadingSYCL) and !defined(GPUOffloadingCPP)
#define GPUOffloadingOff
#endif

/**
 * Have to include this header, as I need access to the SYCL_EXTERNAL keyword.
 */
#include "tarch/accelerator/sycl/Device.h"

namespace tarch {
  #if defined(GPUOffloadingHIP)
    #define GPUCallableMethod __host__ __device__
  #elif defined(GPUOffloadingSYCL) or defined(SharedSYCL)
    #define GPUCallableMethod SYCL_EXTERNAL
  #elif defined(GPUOffloadingCPP) && defined(_NVHPC_STDPAR_GPU)
    #define GPUCallableMethod __host__ __device__
  #else
    #define GPUCallableMethod
  #endif

  #if defined(GPUOffloadingHIP)
    #define GPUCallableInlineMethod __host__ __device__ __forceinline__
  #elif defined(GPUOffloadingSYCL) or defined(SharedSYCL)
    #define GPUCallableInlineMethod inline
  #elif defined(GPUOffloadingCPP) && defined(_NVHPC_STDPAR_GPU)
    #define GPUCallableInlineMethod __host__ __device__ __forceinline__
  #else
    #define GPUCallableInlineMethod //inline
  #endif

  /**
   * Delegates to std::abort() if no GPU offloading is active. Otherwise is
   * degenerates to nop, as there is no abort on an accelerator. The vanilla
   * implementation can be found in accelerator.cpp. The vendor-specific
   * implementations are hold within their accelerator.cpp file.
   */
#if defined(GPUOffloadingOMP)
#pragma omp declare target
  inline void gpuAbort(){}
#pragma omp end declare target
#elif defined(GPUOffloadingSYCL) or defined(SharedSYCL)
  GPUCallableMethod void gpuAbort();
#elif defined(GPUOffloadingCPP)
  GPUCallableMethod void gpuAbort();
#else
  void gpuAbort();
#endif

  /**
   * Alternative GPU-ready version of memset
   *
   * AMD's standard library hasn't annotated the memset call with target
   * offload for OpenMP. So we have to provide a GPU-ready version ourselves.
   * We do so if and only if the OpenMPManuallyOffloadMemset macro is set. It
   * is typically set in the CompilerSpecificSettings.h. If that macro is not
   * defined, we fall back to std::memset.
   *
   * The signature here is compatible with std::memset. The original interface
   * is
   *
   * ~~~~~~~~~~~~~~~~~~~~~~~~~~~
   * char* memset(char* dest, int ch, size_t count);
   * ~~~~~~~~~~~~~~~~~~~~~~~~~~~
   *
   * which is just not nice. It should be
   *
   * ~~~~~~~~~~~~~~~~~~~~~~~~~~~
   * double* memset(double* dest, double ch, size_t countNumberOfDoubles);
   * ~~~~~~~~~~~~~~~~~~~~~~~~~~~
   *
   * but that's not what the C++ standard gives us. So we pick the nicest
   * interface we could think of, but is still compatible.
   *
   * @param count Byte count.
  */
  #if defined(GPUOffloadingOMP)
  #pragma omp declare target
  #endif
  inline double* memset(double* dest, double ch, size_t byteCount);
  #if defined(GPUOffloadingOMP)
  #pragma omp end declare target
  #endif
} // namespace tarch

#include "accelerator.cpph"