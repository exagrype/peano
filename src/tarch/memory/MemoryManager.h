// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/memory/AbstractMemoryManager.h"
#include "tarch/memory/AllocationMode.h"

namespace tarch {
  namespace memory {
    class MemoryManager;
  }
} // namespace tarch

/**
 * Singleton that manages persistent memory in main memory and on devices
 *
 * The singleton is a dispatcher: it holds no memory itself, but it owns up to
 * four managers and passes each request on to one of them, depending on the
 * location (host or accelerator) and the AllocationMode:
 *
 * | location | AllocationMode::Native                    | AllocationMode::Recycle              |
 * |----------|-------------------------------------------|--------------------------------------|
 * | host     | NativeMemoryManager                       | PMRMemoryManager                     |
 * | device   | tarch::accelerator::GPUNativeMemoryManager | tarch::accelerator::GPUMemoryManager |
 *
 * With the compile flag UseManualPooledMemoryManagerForHost (not set by
 * default), ManualPooledMemoryManager takes the place of PMRMemoryManager.
 * Without GPU offloading, there are no device managers. Code outside of this
 * package and its tests allocates through tarch::allocateMemory() and uses the
 * singleton for copyData() only. The singleton has no defaults, i.e. each
 * request states location and mode. The namespace tarch::memory gives an overview.
 *
 * The singleton is constructed in front of all other static objects (with GCC
 * and Clang compatible compilers), and its managers are never destroyed,
 * unless you replace one through resetMemoryManager(). Objects with static
 * storage duration can hence allocate and free memory while the program starts
 * up and shuts down.
 *
 * Peano codes allocate big arrays of only a few different sizes, such as the
 * data of cells and faces, at a high rate, often on one thread, and release them
 * on another one. With glibc's malloc, such a pattern
 * leaves a lot of free memory stuck within the per-thread arenas, i.e. the
 * memory footprint of a code can be way bigger than the memory it actually
 * uses. Hence the pools.
 *
 * Why we pool and what we have measured is recorded in the architecture
 * decision records in src/tarch/memory/adrs.
 */
class tarch::memory::MemoryManager {
  private:
    static MemoryManager _singleton;

    static constexpr int NumberOfModes = 2;

    /**
     * The managers of main memory and of the devices, one per AllocationMode.
     * Without GPU offloading, there are no managers of the devices.
     */
    AbstractMemoryManager* _hostManagers[NumberOfModes]{nullptr, nullptr};
    AbstractMemoryManager* _deviceManagers[NumberOfModes]{nullptr, nullptr};

    /**
     * Create the managers.
     */
    MemoryManager();

    /**
     * @return The manager which serves the request. Fails if there is none,
     *   i.e. for devices in a code without GPU offloading.
     */
    AbstractMemoryManager& getManager(MemoryLocation location, AllocationMode mode) const;

  public:
    MemoryManager(const MemoryManager& copy)            = delete;
    MemoryManager& operator=(const MemoryManager& copy) = delete;

    static MemoryManager& getInstance();

    /**
     * Replace one of the managers
     *
     * For example, this is how you switch the pool of main memory to the free
     * lists of ManualPooledMemoryManager:
     *
     *     tarch::memory::MemoryManager::getInstance().resetMemoryManager(
     *       new tarch::memory::ManualPooledMemoryManager(),
     *       tarch::accelerator::Device::HostDevice,
     *       tarch::memory::AllocationMode::Recycle
     *     );
     *
     * The singleton takes over the ownership of the new manager, i.e. you must
     * not delete it, and it deletes the previous one.
     *
     * A block has to be released by the manager which has handed it out. The
     * previous manager hence must not have any block in use. We assert this as
     * far as the manager counts its blocks, i.e. best call this routine at the
     * start of the program. Not thread-safe.
     *
     * @param manager  Manager to use from now on, created through new.
     * @param location The host or any device, which selects whether to replace
     *   a manager of main memory or one of the devices.
     * @param mode     The requests which the manager shall serve.
     */
    void resetMemoryManager(AbstractMemoryManager* manager, MemoryLocation location, AllocationMode mode);

    /**
     * @param size Count of block, i.e. number of objects of type T
     */
    template <class T>
    T* allocate(std::size_t size, MemoryLocation location, AllocationMode mode);

    void* allocateRawData(std::size_t size, MemoryLocation location, AllocationMode mode);

    /**
     * Counterpart of allocateRawData(). location and mode have to be the ones
     * of the allocation. Passing in a nullptr is fine.
     */
    void free(void* pointer, MemoryLocation location, AllocationMode mode);

    /**
     * Clear all managers. Not thread-safe, see PMRMemoryManager::clear().
     */
    void clear();

    /**
     * @return Sum over all managers.
     */
    std::size_t getAllocatedMemory() const;

    #if defined(MemoryUsageStatistics)
    /**
     * @return Sum over all managers. Native blocks are not counted.
     */
    std::size_t getUsedMemory() const;
    #endif

    std::string toString() const;

    /**
     * Copy length bytes from sourceLocation to destinationLocation.
     */
    void copyData(
      void*          destination,
      void*          source,
      std::size_t    length,
      MemoryLocation destinationLocation,
      MemoryLocation sourceLocation
    );
};

#include "tarch/memory/MemoryManager.cpph"
