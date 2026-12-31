// This file is part of the ExaHyPE2 project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "exahype2/MaxEigenvalueReduction.h"

#include <algorithm>

#include "tarch/multicore/Lock.h"


void exahype2::MaxEigenvalueReduction::reduce(double eigenvalue) {
  tarch::multicore::Lock lock(_semaphore);
  _maximum = std::max(_maximum, eigenvalue);
}


double exahype2::MaxEigenvalueReduction::getAndReset() {
  tarch::multicore::Lock lock(_semaphore);
  const double           result = _maximum;
  _maximum                      = 0.0;
  return result;
}
