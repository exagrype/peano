// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/logging/Log.h"
#include "tarch/memory/AbstractMemoryManager.h"
#include "tarch/multicore/BooleanSemaphore.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace tarch {
  namespace memory {
    class ManualPooledMemoryManager;
  }
} // namespace tarch

/**
 * Manager with a free list of its own per block size and device
 *
 * This was tarch::memory::MemoryManager before the latter moved to the
 * standard library's pool. We keep it for two reasons:
 *
 * - tarch::accelerator::GPUMemoryManager uses it for its bookkeeping. It never
 *   touches the memory it manages, i.e. it works with device memory, which the
 *   standard pool resources do not.
 * - It serves as baseline to assess the standard pool.
 *
 * This is no singleton. free() moves a block into the free list
 * of its size. A single lock protects all lists. A subclass only has to specify
 * where new pages (memory blocks) come from and how they are returned, see
 * acquirePage() and releasePage().
 *
 * The bookkeeping distinguishes memory spaces through a DeviceKey, as a
 * subclass has to keep the pages of different devices apart. The routines of
 * AbstractMemoryManager serve main memory only. A subclass for devices uses
 * the protected routines which accept a DeviceKey.
 *
 * All operations are thread-safe.
 *
 * The path of an allocation through the manager and its subclass:
 *
 * @dot
 * digraph ManualPooledMemoryManager {
 *   rankdir=LR;
 *   node [shape=box, fontsize=10];
 *   host_call [label="allocateRawData()"];
 *   device  [label="GPUMemoryManager"];
 *   mode    [label="AllocationMode?"];
 *   grab    [label="grabPage()"];
 *   free    [label="free page of\nthis size?"];
 *   recycle [label="recycle it"];
 *   acquire [label="acquirePage()"];
 *   host    [label="new[]"];
 *   gpu     [label="omp_target_alloc() or\nsycl::malloc_device()"];
 *   host_call -> mode;
 *   device  -> mode;
 *   mode    -> grab    [label="Recycle"];
 *   mode    -> acquire [label="Native"];
 *   grab    -> free;
 *   free    -> recycle [label="yes"];
 *   free    -> acquire [label="no"];
 *   acquire -> host    [label="ManualPooledMemoryManager"];
 *   acquire -> gpu     [label="its pool"];
 * }
 * @enddot
 */
class tarch::memory::ManualPooledMemoryManager: public tarch::memory::AbstractMemoryManager {
  protected:
    /**
     * Identifies a memory space. For main memory and OpenMP offloading, it is
     * the device number. The SYCL variant of the GPUMemoryManager uses the
     * address of the queue.
     */
    typedef std::intptr_t DeviceKey;

  private:
    static tarch::logging::Log _log;

    /**
     * Map of free pages (memory blocks) per size.
     */
    typedef std::unordered_map<std::size_t, std::vector<void*>> FreePages;

    /**
     * Counterpart of FreePages, i.e. map of memory blocks (addresses) onto
     * sizes.
     */
    typedef std::unordered_map<void*, std::size_t> UsedPages;

    struct DeviceMemory {
      FreePages freePages;
      UsedPages usedPages;
    };

    /**
     * Map from device onto memory
     */
    std::map<DeviceKey, DeviceMemory> _deviceMemory;

    mutable tarch::multicore::BooleanSemaphore _semaphore;

    /**
     * Bytes which have been acquired and not been released, no matter whether
     * the corresponding pages are in use or wait for their next use.
     */
    std::size_t _allocatedMemory{0};

    #if defined(MemoryUsageStatistics)
    /**
     * Bytes which are in use at the moment.
     */
    std::size_t _usedMemory{0};

    std::size_t _maxUsedMemory{0};
    #endif

  public:
    ManualPooledMemoryManager() = default;

  protected:
    /**
     * Create a new page through the system's routines. With
     * AllocationMode::Recycle, the caller holds the manager's semaphore. With
     * AllocationMode::Native, it does not, i.e. the routine has to be
     * thread-safe.
     *
     * @return Pointer to size bytes, aligned to AlignmentOnHeap in main
     *   memory. It must not be nullptr.
     */
    virtual void* acquirePage(std::size_t size, DeviceKey device);

    /**
     * Counterpart of acquirePage().
     */
    virtual void releasePage(void* page, DeviceKey device);

    /**
     * Grab a page of a given size, i.e. recycle a free one or invoke
     * acquirePage(), and bookmark it as used. If a new page has the address
     * of one which we consider to be in use, someone has released the latter
     * without free(). We report this, as the manager would otherwise file the
     * page under a wrong size later on.
     */
    void* grabPage(std::size_t size, DeviceKey device);

    /**
     * Hand a page back to the manager, such that grabPage() can reuse it.
     */
    void returnPage(void* page, DeviceKey device);

    /**
     * Serve a request on a memory space, see allocateRawData(). With Recycle,
     * this is grabPage(), with Native acquirePage().
     */
    void* allocateOnDevice(
      std::size_t size, DeviceKey device, AllocationMode mode
    );

    /**
     * Counterpart of allocateOnDevice(). Passing in a nullptr is fine. In
     * builds with PeanoDebug>=1, we report a recycled page which is freed as
     * Native one.
     */
    void freeOnDevice(void* pointer, DeviceKey device, AllocationMode mode);

  public:
    /**
     * A subclass which overwrites releasePage() has to call clear() within its
     * own destructor: When we are within the destructor of the base class, the
     * overwritten routine is not available anymore.
     */
    ~ManualPooledMemoryManager() override;

    void* allocateRawData(
      std::size_t size, AllocationMode mode = AllocationMode::Recycle
    ) override;

    void* allocateRawData(
      std::size_t    size,
      DeviceType     device,
      AllocationMode mode = AllocationMode::Recycle
    ) override;

    void free(
      void* pointer, AllocationMode mode = AllocationMode::Recycle
    ) override;

    void free(
      void*          pointer,
      DeviceType     device,
      AllocationMode mode = AllocationMode::Recycle
    ) override;

    void clear() override;

    std::size_t getAllocatedMemory() const override;

    #if defined(MemoryUsageStatistics)
    std::size_t getUsedMemory() const override;
    #endif

    std::string toString() const override;

    void copyData(
      void*       destination,
      void*       source,
      std::size_t length,
      DeviceType  destinationDevice,
      DeviceType  sourceDevice
    ) override;
};
