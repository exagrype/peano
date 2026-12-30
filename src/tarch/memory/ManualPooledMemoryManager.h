// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/logging/Log.h"
#include "tarch/memory/AbstractMemoryManager.h"
#include "tarch/memory/Alignment.h"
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
 * Pooling manager with a free list of its own per block size and location
 *
 * This was tarch::memory::MemoryManager before the latter moved to the
 * standard library's pool. We keep it for two reasons:
 *
 * - tarch::accelerator::GPUMemoryManager uses it for its bookkeeping. It never
 *   touches the memory it manages, i.e. it works with device memory, which the
 *   standard pool resources do not.
 * - It serves as baseline to assess the standard pool.
 *
 * free() moves a block into the free list of its size. A single lock protects
 * all lists. A subclass only has to specify where new pages (memory blocks)
 * come from and how they are returned, see acquirePage() and releasePage().
 * The public routines of this class serve main memory only. A subclass for
 * devices uses grabPage() and returnPage().
 *
 * All operations are thread-safe.
 *
 * @dot
 * digraph ManualPooledMemoryManager {
 *   rankdir=LR;
 *   node [shape=box, fontsize=10];
 *   host_call [label="allocateRawData()"];
 *   device    [label="GPUMemoryManager"];
 *   grab      [label="grabPage()"];
 *   free      [label="free page of\nthis size?"];
 *   recycle   [label="recycle it"];
 *   acquire   [label="acquirePage()"];
 *   host_call -> grab;
 *   device  -> grab;
 *   grab    -> free;
 *   free    -> recycle [label="yes"];
 *   free    -> acquire [label="no"];
 * }
 * @enddot
 */
class tarch::memory::ManualPooledMemoryManager: public tarch::memory::AbstractMemoryManager {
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

    struct LocationMemory {
      FreePages freePages;
      UsedPages usedPages;
    };

    /**
     * Map from location onto memory
     */
    std::map<MemoryLocation, LocationMemory> _memory;

    /**
     * Alignment of the blocks in main memory.
     */
    const std::size_t _alignment;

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
    /**
     * @param alignment Of each block in main memory, a power of two, or zero for
     *   none.
     */
    explicit ManualPooledMemoryManager(std::size_t alignment = DefaultAlignment);

  protected:
    /**
     * Create a new page through the system's routines. The caller holds the
     * manager's semaphore.
     *
     * @return Pointer to size bytes, aligned in main memory. It must not be
     *   nullptr.
     */
    virtual void* acquirePage(std::size_t size, MemoryLocation location);

    /**
     * Counterpart of acquirePage().
     */
    virtual void releasePage(void* page, MemoryLocation location);

    /**
     * Grab a page of a given size, i.e. recycle a free one or invoke
     * acquirePage(), and bookmark it as used. If a new page has the address
     * of one which we consider to be in use, someone has released the latter
     * without free(). We report this, as the manager would otherwise file the
     * page under a wrong size later on.
     */
    void* grabPage(std::size_t size, MemoryLocation location);

    /**
     * Hand a page back to the manager, such that grabPage() can reuse it.
     * Passing in a nullptr is fine.
     */
    void returnPage(void* page, MemoryLocation location);

  public:
    /**
     * A subclass which overwrites releasePage() has to call clear() within its
     * own destructor: When we are within the destructor of the base class, the
     * overwritten routine is not available anymore.
     */
    ~ManualPooledMemoryManager() override;

    void* allocateRawData(
      std::size_t size, MemoryLocation location = tarch::accelerator::Device::HostDevice
    ) override;

    void free(void* pointer, MemoryLocation location = tarch::accelerator::Device::HostDevice) override;

    void clear() override;

    std::size_t getAllocatedMemory() const override;

    #if defined(MemoryUsageStatistics)
    std::size_t getUsedMemory() const override;
    #endif

    std::string toString() const override;
};
