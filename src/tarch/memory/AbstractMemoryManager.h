// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/accelerator/Device.h"
#include "tarch/memory/MemoryLocation.h"

#include <cstddef>
#include <string>

/**
 * Memory managers track how many bytes are in use at the moment only if this
 * macro is defined, i.e. in the builds with PeanoDebug>=1 and in the ones with
 * TrackStatistics. In release builds, the counters would be atomics shared by
 * all threads, i.e. every allocation and every free would bounce the same
 * cache line between the cores. Measurements: 4% of the runtime of the
 * single black hole on 16 and 10% on 32 cores. Without the macro,
 * getUsedMemory() is not declared at all. Use it in assertions and tests only,
 * the latter guarded by this macro.
 */
#if PeanoDebug>=1 || defined(TrackStatistics)
  #define MemoryUsageStatistics
#endif

namespace tarch {
  namespace memory {
    class AbstractMemoryManager;
  }
} // namespace tarch

/**
 * Interface of all memory managers
 *
 * A memory manager hands out blocks of memory and takes them back. Each
 * manager serves either the host or the accelerators, and it behaves in one
 * way only: it pools the memory, or it passes each request on to the system.
 * MemoryManager picks the right one, see there. The namespace tarch::memory
 * gives an overview.
 *
 * ## Convention
 *
 * Implementations are ordinary classes. The only singleton is MemoryManager.
 * Do not add a getInstance() to an implementation.
 */
class tarch::memory::AbstractMemoryManager {
  protected:
    AbstractMemoryManager() = default;

    static bool isHost(MemoryLocation location);

  public:
    AbstractMemoryManager(const AbstractMemoryManager& copy)            = delete;
    AbstractMemoryManager& operator=(const AbstractMemoryManager& copy) = delete;

    virtual ~AbstractMemoryManager() = default;

    /**
     * @param size Count of block, i.e. number of objects of type T
     */
    template <class T>
    T* allocate(std::size_t size, MemoryLocation location = tarch::accelerator::Device::HostDevice);

    /**
     * Return a pointer to size bytes of memory at location. The data is not
     * initialised. This operation is thread-safe.
     */
    virtual void* allocateRawData(
      std::size_t size, MemoryLocation location = tarch::accelerator::Device::HostDevice
    ) = 0;

    /**
     * Counterpart of allocateRawData(). The pointer has to stem from this
     * manager, and location has to be the one of its allocation. Passing in a
     * nullptr is fine.
     */
    virtual void free(void* pointer, MemoryLocation location = tarch::accelerator::Device::HostDevice) = 0;

    /**
     * Release memory which the manager holds but which is not in use.
     */
    virtual void clear() = 0;

    /**
     * @return Bytes held by the manager, i.e. used and free blocks.
     */
    virtual std::size_t getAllocatedMemory() const = 0;

    #if defined(MemoryUsageStatistics)
    /**
     * @return Bytes which are in use at the moment. Only available if
     *   MemoryUsageStatistics is defined.
     */
    virtual std::size_t getUsedMemory() const = 0;
    #endif

    virtual std::string toString() const = 0;

    /**
     * Copy length bytes from sourceLocation to destinationLocation. This
     * implementation is the one of the managers of main memory: both
     * locations have to be the host.
     */
    virtual void copyData(
      void*          destination,
      void*          source,
      std::size_t    length,
      MemoryLocation destinationLocation,
      MemoryLocation sourceLocation
    );
};

#include "tarch/memory/AbstractMemoryManager.cpph"
