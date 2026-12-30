// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/logging/Log.h"
#include "tarch/memory/AbstractMemoryManager.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <string>

namespace tarch {
  namespace memory {
    class PMRMemoryManager;
  }
} // namespace tarch

/**
 * Manager of main memory on top of the standard library's pool
 *
 * free() does not return memory to the operating system (or to the C
 * library): The manager keeps the block and hands it out again. See
 * AbstractMemoryManager for the interface. It serves main memory only, i.e.
 * the routines with a device argument accept the host only.
 *
 * This is no singleton. MemoryManager owns the instance which serves Peano's
 * requests for main memory.
 *
 * ## The pool
 *
 * The blocks come from a std::pmr::synchronized_pool_resource. What it does is
 * up to the standard library. The one of GCC
 *
 * - holds pools per thread, i.e. threads allocate without a global lock;
 * - has to search the pools of the other threads, under an exclusive lock,
 *   if a thread frees a block which another one has allocated. The block is
 *   then recycled by the thread which has allocated it only;
 * - pools blocks of up to 4 MiB (GCC 15). Bigger ones go to the system
 *   straightaway;
 * - rounds each request up to one of its block sizes, which are far apart for
 *   big blocks. The footprint can hence be a multiple of the one of
 *   ManualPooledMemoryManager, see src/tarch/memory/adrs.
 *
 * @dot
 * digraph PMRMemoryManager {
 *   rankdir=LR;
 *   node [shape=box, fontsize=10];
 *   request  [label="allocateRawData()"];
 *   mode     [label="AllocationMode?"];
 *   pool     [label="synchronized_pool_resource"];
 *   upstream [label="CountingResource"];
 *   system   [label="new and delete"];
 *   request -> mode;
 *   mode -> pool       [label="Recycle"];
 *   mode -> system     [label="Native"];
 *   pool -> upstream   [label="no free block"];
 *   upstream -> system;
 * }
 * @enddot
 *
 * The pool wants to know the size of a block when we release it. We therefore
 * put a header of AlignmentOnHeap bytes in front of each block, which holds the
 * size and a marker. The marker detects (most) pointers which do not stem from
 * this manager.
 *
 * All operations but clear() are thread-safe.
 *
 * The manager counts the bytes in use (getUsedMemory()) only if
 * MemoryUsageStatistics is defined, see AbstractMemoryManager.h. The counters
 * are atomics which all threads share, and they cost up to 10% of the runtime of
 * a code with many cores. In builds without them, getUsedMemory() does not
 * exist and clear() does nothing, as it cannot know whether blocks are still
 * in use. The memory returns to the system at the end of the program.
 *
 * Why we pool and what we have measured is recorded in the architecture
 * decision records in src/tarch/memory/adrs.
 */
class tarch::memory::PMRMemoryManager: public tarch::memory::AbstractMemoryManager {
  private:
    static tarch::logging::Log _log;

    /**
     * Upstream of the pool: passes requests on to new and delete and counts the
     * bytes which the pool holds.
     */
    class CountingResource: public std::pmr::memory_resource {
      public:
        std::size_t getAllocatedBytes() const;

      private:
        std::atomic<std::size_t> _allocatedBytes{0};

        void* do_allocate(std::size_t bytes, std::size_t alignment) override;
        void  do_deallocate(
           void* pointer, std::size_t bytes, std::size_t alignment
         ) override;
        bool do_is_equal(const std::pmr::memory_resource& other
        ) const noexcept override;
    };

    /**
     * Sits in the first bytes of the AlignmentOnHeap bytes in front of each
     * pooled block.
     */
    struct Header {
      std::uint64_t marker;
      std::size_t   size;
    };

    static constexpr std::uint64_t Marker = 0x5065616E6F506F6FULL;

    /**
     * Declared in front of the pool, as the pool returns its memory to the
     * resource when it is destroyed.
     */
    CountingResource _upstream;

    std::pmr::synchronized_pool_resource _pool{
      std::pmr::pool_options{0, std::size_t(1) << 30},
      &_upstream
    };

    #if defined(MemoryUsageStatistics)
    /**
     * Bytes which are in use at the moment, without the headers. These
     * atomics are shared by all threads. They slow down allocations on many
     * cores, i.e. they exist in builds with MemoryUsageStatistics only.
     */
    std::atomic<std::size_t> _usedMemory{0};

    std::atomic<std::size_t> _maxUsedMemory{0};
    #endif

  public:
    PMRMemoryManager()           = default;
    ~PMRMemoryManager() override = default;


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
