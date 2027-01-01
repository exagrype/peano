// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

namespace tarch {
  namespace memory {
    /**
     * How a request for memory is served: by tarch::allocateMemory(), by
     * one of the implementations of tarch::memory::AbstractMemoryManager. A
     * block has to be freed with the mode with which it has been allocated.
     */
    enum class AllocationMode {
      /**
       * free() keeps the block within the manager, which hands it out again to
       * the next request of the same size.
       */
      Recycle,
      /**
       * The request maps directly onto the system's routines, and the pool
       * neither books nor counts the block. tarch::allocateMemory() uses
       * std::aligned_alloc() on the host (and std::free()). The managers use
       * an aligned new[] and delete[] in main memory, and the OpenMP or SYCL
       * routines on a device. Do not mix the two.
       */
      Native
    };
  } // namespace memory
} // namespace tarch
