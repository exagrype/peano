// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

namespace tarch {
  /**
   * The memory space a request refers to
   *
   * tarch::accelerator::Device::HostDevice (-1) is the host. Numbers from 0
   * are the accelerators, as enumerated by tarch::accelerator::Device. This
   * holds for all GPU backends: with SYCL, the managers look up the queue of
   * a number themselves.
   */
  using MemoryLocation = int;
} // namespace tarch
