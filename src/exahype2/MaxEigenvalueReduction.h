// This file is part of the ExaHyPE2 project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/multicore/BooleanSemaphore.h"

namespace exahype2 {
  class MaxEigenvalueReduction;
} // namespace exahype2


/**
 * Maximum eigenvalue of one time step over all patches and threads of a rank
 *
 * A solver with adaptive time step sizes holds one instance. The patches feed
 * it through reduce() in one mesh traversal, and the global end of the time
 * step reads it through getAndReset() in another one. Reducing over the ranks
 * is up to the caller.
 */
class exahype2::MaxEigenvalueReduction {
  public:
    /**
     * Take the maximum of eigenvalue and of all values handed in since the
     * last getAndReset(). Thread-safe.
     */
    void reduce(double eigenvalue);

    /**
     * Return the maximum and start over with zero. Reading and resetting is
     * one operation to avoid races. Thread-safe.
     */
    double getAndReset();

  private:
    double                             _maximum{0.0};
    tarch::multicore::BooleanSemaphore _semaphore;
};
