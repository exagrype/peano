// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/memory/AbstractMemoryManager.h"

#include <string>

namespace tarch {
  namespace accelerator {
    class GPUNativeMemoryManager;
  }
} // namespace tarch

/**
 * Manager of device memory which maps each request onto the backend
 *
 * The backend is omp_target_alloc() and omp_target_free() with OpenMP, and
 * ::sycl::malloc_device() and ::sycl::free() with SYCL. Nothing is pooled or
 * booked, i.e. getAllocatedMemory() and getUsedMemory() are always zero. The
 * alignment is up to the backend. See tarch::memory::AbstractMemoryManager for
 * the interface. It serves devices only, and it is also where GPUMemoryManager
 * gets its pages from.
 *
 * The pointers handed out are device pointers, i.e. do not use them on the
 * host (unless the code uses unified shared memory).
 *
 * All operations are thread-safe.
 */
class tarch::accelerator::GPUNativeMemoryManager: public tarch::memory::AbstractMemoryManager {
  public:
    GPUNativeMemoryManager() = default;

    void* allocateRawData(std::size_t size, tarch::MemoryLocation location) override;

    void free(void* pointer, tarch::MemoryLocation location) override;

    void clear() override;

    std::size_t getAllocatedMemory() const override;

    #if defined(MemoryUsageStatistics)
    std::size_t getUsedMemory() const override;
    #endif

    std::string toString() const override;

    /**
     * Copy between a device and the host, or between devices. At least one of
     * the two locations has to be a device.
     */
    void copyData(
      void*                 destination,
      void*                 source,
      std::size_t           length,
      tarch::MemoryLocation destinationLocation,
      tarch::MemoryLocation sourceLocation
    ) override;
};
