// This file is part of the ExaHyPE2 project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "exahype2/CellData.h"
#include "tarch/la/Vector.h"
#include "tarch/multicore/BooleanSemaphore.h"
#include "tarch/timing/Measurement.h"

#include <functional>
#include <string>
#include <tuple>


namespace exahype2 {
  class KernelBenchmarkReference;

  /**
   * Fill the input patch of a kernel benchmark
   *
   * Arguments are the input array (with halo), the cell centre and the cell
   * size. Generated benchmark mains wrap the solver's initialiseFullPatch()
   * kernel into such a functor.
   */
  using KernelBenchmarkInitialisation = std::function<void(
    double*                                      Qin,
    const tarch::la::Vector<Dimensions, double>& cellCentre,
    const tarch::la::Vector<Dimensions, double>& cellSize
  )>;

  /**
   * Allocate and initialise the patches of a kernel benchmark
   *
   * patchData has to be constructed for the number of patches to study. The
   * routine allocates input and output arrays in managed shared memory,
   * sets time stamp, time step size, cell geometry and a max eigenvalue of
   * zero, initialises the input through initialise, and zeroes the output.
   * Release with tearDownKernelBenchmarkPatches().
   */
  void setUpKernelBenchmarkPatches(
    CellData<double, double>&                    patchData,
    int                                          numberOfPatches,
    int                                          numberOfInputEntriesPerPatch,
    int                                          numberOfOutputEntriesPerPatch,
    double                                       timeStamp,
    double                                       timeStepSize,
    const tarch::la::Vector<Dimensions, double>& cellCentre,
    const tarch::la::Vector<Dimensions, double>& cellSize,
    const KernelBenchmarkInitialisation&         initialise
  );

  /**
   * Release the arrays allocated by setUpKernelBenchmarkPatches()
   */
  void tearDownKernelBenchmarkPatches(
    CellData<double, double>& patchData,
    int                       numberOfPatches
  );

  /**
   * Log the timings of one kernel
   *
   * The normalised values are divided by the number of patches and the
   * number of finite volumes (or grid cells) per patch.
   */
  void reportKernelBenchmarkRuntime(
    const std::string&                  kernelIdentificator,
    const ::tarch::timing::Measurement& timingComputeKernel,
    const ::tarch::timing::Measurement& timingKernelLaunch,
    int                                 patches,
    int                                 numberOfVolumesPerPatch
  );
} // namespace exahype2


/**
 * Reference outcome against which all kernels of a benchmark are compared
 *
 * The first call of store() takes a snapshot of its arguments and treats it
 * as the valid outcome. All later calls to store() are ignored. validate()
 * compares against the snapshot. Both are thread-safe.
 */
class exahype2::KernelBenchmarkReference {
public:
  KernelBenchmarkReference(int numberOfOutputEntriesPerPatch, double accuracy);
  ~KernelBenchmarkReference();

  KernelBenchmarkReference(const KernelBenchmarkReference&)            = delete;
  KernelBenchmarkReference& operator=(const KernelBenchmarkReference&) = delete;

  void store(const double* Q, double maxEigenvalue);

  /**
   * Requires that store() has been called before.
   *
   * @return Maximum difference and total number of errors, i.e. of entries
   *   (including the eigenvalue) which differ by more than the accuracy.
   */
  std::tuple<double, int> validate(
    const double* Q,
    int           patchIndex,
    double        maxEigenvalue
  );

private:
  const int    _numberOfOutputEntriesPerPatch;
  const double _accuracy;

  tarch::multicore::BooleanSemaphore _semaphore;

  double* _validOutcome;
  double  _validMaxEigenvalue;
};
