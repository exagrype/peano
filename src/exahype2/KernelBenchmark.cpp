#include "exahype2/KernelBenchmark.h"

#include "tarch/accelerator/accelerator.h"
#include "tarch/la/Scalar.h"
#include "tarch/logging/Log.h"
#include "tarch/multicore/Lock.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>


namespace {
  tarch::logging::Log _log("exahype2");
} // namespace


void exahype2::setUpKernelBenchmarkPatches(
  CellData<double, double>&                    patchData,
  int                                          numberOfPatches,
  int                                          numberOfInputEntriesPerPatch,
  int                                          numberOfOutputEntriesPerPatch,
  double                                       timeStamp,
  double                                       timeStepSize,
  const tarch::la::Vector<Dimensions, double>& cellCentre,
  const tarch::la::Vector<Dimensions, double>& cellSize,
  const KernelBenchmarkInitialisation&         initialise
) {
  for (int i = 0; i < numberOfPatches; i++) {
    patchData.QIn[i] = ::tarch::allocateMemory<double>(
      numberOfInputEntriesPerPatch,
      ::tarch::MemoryLocation::ManagedSharedAcceleratorDeviceMemory
    );
    patchData.QOut[i] = ::tarch::allocateMemory<double>(
      numberOfOutputEntriesPerPatch,
      ::tarch::MemoryLocation::ManagedSharedAcceleratorDeviceMemory
    );
    patchData.t[i]             = timeStamp;
    patchData.dt[i]            = timeStepSize;
    patchData.cellCentre[i]    = cellCentre;
    patchData.cellSize[i]      = cellSize;
    patchData.maxEigenvalue[i] = 0.0;

    initialise(
      patchData.QIn[i],
      patchData.cellCentre[i],
      patchData.cellSize[i]
    );

    std::memset(
      patchData.QOut[i],
      0,
      numberOfOutputEntriesPerPatch * sizeof(double)
    );
  }
}


void exahype2::tearDownKernelBenchmarkPatches(
  CellData<double, double>& patchData,
  int                       numberOfPatches
) {
  for (int i = 0; i < numberOfPatches; i++) {
    ::tarch::freeMemory(
      patchData.QIn[i],
      ::tarch::MemoryLocation::ManagedSharedAcceleratorDeviceMemory
    );
    ::tarch::freeMemory(
      patchData.QOut[i],
      ::tarch::MemoryLocation::ManagedSharedAcceleratorDeviceMemory
    );
  }
}


void exahype2::reportKernelBenchmarkRuntime(
  const std::string&                  kernelIdentificator,
  const ::tarch::timing::Measurement& timingComputeKernel,
  const ::tarch::timing::Measurement& timingKernelLaunch,
  int                                 patches,
  int                                 numberOfVolumesPerPatch
) {
  const double normalisation = static_cast<double>(patches)
                               * numberOfVolumesPerPatch;
  std::stringstream ss;
  ss << "\n" << kernelIdentificator << ":\n\t";
  ss << timingComputeKernel.getValue() << " |\n\t";
  ss << timingComputeKernel.getValue() / normalisation << " |\n\t";
  ss << timingComputeKernel.toString() << " |\n\t";
  ss << timingKernelLaunch.getValue() << " |\n\t";
  ss << timingKernelLaunch.getValue() / normalisation << " |\n\t";
  ss << timingKernelLaunch.toString();

  logInfo("reportKernelBenchmarkRuntime()", ss.str());
  std::cout.flush();
}


exahype2::KernelBenchmarkReference::KernelBenchmarkReference(
  int    numberOfOutputEntriesPerPatch,
  double accuracy
):
  _numberOfOutputEntriesPerPatch(numberOfOutputEntriesPerPatch),
  _accuracy(accuracy),
  _validOutcome(nullptr),
  _validMaxEigenvalue(0.0) {}


exahype2::KernelBenchmarkReference::~KernelBenchmarkReference() {
  delete[] _validOutcome;
}


void exahype2::KernelBenchmarkReference::store(
  const double* Q,
  double        maxEigenvalue
) {
  tarch::multicore::Lock lock(_semaphore);
  if (_validOutcome == nullptr) {
    _validOutcome = new double[_numberOfOutputEntriesPerPatch]{0.0};
    std::
      memcpy(_validOutcome, Q, sizeof(double) * _numberOfOutputEntriesPerPatch);
    _validMaxEigenvalue = maxEigenvalue;
    logInfo("store()", "Bookmarked reference solution");
  }
}


std::tuple<double, int> exahype2::KernelBenchmarkReference::
  validate(const double* Q, int patchIndex, double maxEigenvalue) {
  tarch::multicore::Lock lock(_semaphore);
  assertion(_validOutcome != nullptr);

  int    errors        = 0;
  double maxDifference = 0.0;

  for (int i = 0; i < _numberOfOutputEntriesPerPatch; i++) {
    if (not tarch::la::equals(Q[i], _validOutcome[i], _accuracy)) {
      errors++;
      std::cerr.precision(16);
      logError(
        "validate()",
        std::fixed
          << "Q[" << i << "]!=validOutcome[" << i << "]: " << Q[i]
          << "!=" << _validOutcome[i]
      );
    }
    maxDifference = std::max(maxDifference, std::abs(Q[i] - _validOutcome[i]));
  }

  if (not tarch::la::equals(maxEigenvalue, _validMaxEigenvalue, _accuracy)) {
    std::cerr.precision(16);
    logError(
      "validate()",
      std::fixed
        << " maxEigenvalue[" << patchIndex << "]!=validMaxEigenvalue["
        << patchIndex << "]: " << maxEigenvalue << "!=" << _validMaxEigenvalue
    );
    errors++;
  }

  return {maxDifference, errors};
}
