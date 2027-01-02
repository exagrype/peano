// This file is part of the ExaHyPE2 project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "exahype2/CellData.h"

#include <cstddef>
#include <mutex>


namespace exahype2 {
  namespace cuda {
    class PatchKernel;
  } // namespace cuda
} // namespace exahype2


/**
 * A generated GPU kernel which processes a set of patches
 *
 * exahype2.api.dslhype2.cuda generates the kernel as PTX. This class loads it
 * through the CUDA driver (libcuda.so.1, opened at run time) and runs it over
 * all patches of a CellData object:
 *
 * - The input patches, cell centres and sizes, time stamps and time step
 *   sizes are gathered in one page-locked host buffer and copied to the device
 *   in one go.
 * - One GPU thread processes one patch.
 * - The output patches are copied back and scattered into CellData::QOut. The
 *   call returns once they have arrived.
 *
 * Any thread may call launch(). Each thread has a stream and buffers of its
 * own, which only grow, and which are not released before the program ends.
 * The device is the CUDA device number, which has to be the same for all calls
 * of one thread. It is not related to the device numbers of OpenMP or SYCL.
 *
 * The number of threads per block is 128, or the value of the environment
 * variable PEANO_CUDA_THREADS_PER_BLOCK.
 *
 * Errors of the driver are reported and terminate the program.
 */
class exahype2::cuda::PatchKernel {
private:
  const char* const _ptx;
  const char* const _entryName;
  const long        _scratchPerPatch;
  const long        _localMemoryPerThread;

  std::once_flag _loadFlag;
  void*          _function;
  unsigned       _threadsPerBlock;

  void load(int device);

public:
  /**
   * @param ptx             The kernel
   * @param entryName       Name of the kernel within the PTX
   * @param scratchPerPatch Bytes of global device memory which the temporaries
   *                        of the kernel need per patch
   * @param localMemoryPerThread Bytes of local memory which they need per
   *                        thread
   */
  PatchKernel(const char* ptx, const char* entryName, long scratchPerPatch, long localMemoryPerThread);

  /**
   * @param inputStride  Number of doubles of one input patch
   * @param outputStride Number of doubles of one output patch
   */
  void launch(::exahype2::CellData<double, double>& patchData, int inputStride, int outputStride, int device);
};

#include "PatchKernel.cpph"
