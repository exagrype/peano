// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/accelerator/Device.h"
#include "tarch/memory/AllocationMode.h"
#include "tarch/multicore/multicore.h"

#include <cstddef>
#include <string>

#if defined(GPUOffloadingSYCL)
#include <sycl/sycl.hpp>
#endif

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
  namespace accelerator {
    #if defined(GPUOffloadingSYCL)
    typedef ::sycl::queue& DeviceType;
    #else
    typedef int DeviceType;
    #endif
  } // namespace accelerator

  namespace memory {
    class AbstractMemoryManager;
  }
} // namespace tarch

/**
 * Interface of all memory managers
 *
 * A memory manager hands out blocks of memory and takes them back. The routines
 * without a device argument serve main memory. The ones with a device serve
 * the memory of this device. With OpenMP, the host is the device
 * tarch::accelerator::Device::HostDevice. With SYCL, a device is a queue,
 * i.e. the routines without a device are the only way to get main memory.
 *
 * Each request states a tarch::memory::AllocationMode: Recycle (default) pools
 * the memory, Native passes the request on to the system.
 *
 * ## Convention
 *
 * Implementations are ordinary classes. The only singleton is MemoryManager,
 * which owns one instance for the host and one for the devices and dispatches
 * to them, see there. Do not add a getInstance() to another implementation.
 *
 * @dot
 * digraph MemoryManagers {
 *   rankdir=BT;
 *   node [shape=box, fontsize=10];
 *   interface [label="AbstractMemoryManager"];
 *   facade    [label="MemoryManager"];
 *   pmr       [label="PMRMemoryManager"];
 *   gpu       [label="GPUMemoryManager"];
 *   manual    [label="ManualPooledMemoryManager"];
 *   facade -> interface;
 *   pmr    -> interface;
 *   gpu    -> interface;
 *   manual -> interface;
 *   facade -> pmr    [style=dashed, label="host", constraint=false];
 *   facade -> gpu    [style=dashed, label="device", constraint=false];
 *   gpu    -> manual [style=dashed, label="bookkeeping", constraint=false];
 * }
 * @enddot
 */
class tarch::memory::AbstractMemoryManager {
  protected:
    using DeviceType = tarch::accelerator::DeviceType;

    AbstractMemoryManager() = default;

    /**
     * Always false with SYCL, see the class documentation.
     */
    static bool isHost(DeviceType device);

  public:
    AbstractMemoryManager(const AbstractMemoryManager& copy) = delete;
    AbstractMemoryManager& operator=(const AbstractMemoryManager& copy)
      = delete;

    virtual ~AbstractMemoryManager() = default;

    /**
     * @param size Count of block, i.e. number of doubles
     */
    template <class T>
    T* allocate(
      std::size_t size, AllocationMode mode = AllocationMode::Recycle
    );

    template <class T>
    T* allocate(
      std::size_t    size,
      DeviceType     device,
      AllocationMode mode = AllocationMode::Recycle
    );

    /**
     * Return a pointer to size bytes of main memory. The data is not
     * initialised. This operation is thread-safe.
     */
    virtual void* allocateRawData(
      std::size_t size, AllocationMode mode = AllocationMode::Recycle
    ) = 0;

    virtual void* allocateRawData(
      std::size_t    size,
      DeviceType     device,
      AllocationMode mode = AllocationMode::Recycle
    ) = 0;

    /**
     * Counterpart of allocateRawData(). The pointer has to stem from this
     * manager, and device and mode have to be the ones of its allocation.
     * Passing in a nullptr is fine.
     */
    virtual void free(
      void* pointer, AllocationMode mode = AllocationMode::Recycle
    ) = 0;

    virtual void free(
      void*          pointer,
      DeviceType     device,
      AllocationMode mode = AllocationMode::Recycle
    ) = 0;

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
     * Copy length bytes from the memory of sourceDevice into the one of
     * destinationDevice. With SYCL, the copy uses the queue of the
     * destination. Managers of main memory ignore the devices.
     */
    virtual void copyData(
      void*       destination,
      void*       source,
      std::size_t length,
      DeviceType  destinationDevice,
      DeviceType  sourceDevice
    ) = 0;
};

#include "tarch/memory/AbstractMemoryManager.cpph"
