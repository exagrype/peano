// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/memory/AbstractMemoryManager.h"

namespace tarch {
  namespace memory {
    class MemoryManager;
  }
} // namespace tarch

/**
 * Singleton that manages persistent memory in main memory and on devices
 *
 * ## Convention
 *
 * This is the only singleton among the memory managers. All other
 * implementations of AbstractMemoryManager are ordinary classes, i.e. whoever
 * wants an instance creates one. The singleton is a dispatcher: it holds no
 * memory itself, but it owns one manager for the host and, with GPU
 * offloading, one for the devices, and passes each request on to one of them,
 * depending on the device. Code outside of this package and its tests uses the
 * singleton only.
 *
 * @dot
 * digraph MemoryManagerDispatch {
 *   rankdir=LR;
 *   node [shape=box, fontsize=10];
 *   edge [fontsize=9];
 *   caller [label="caller"];
 *   facade [label="MemoryManager\n(singleton, dispatcher)", style=bold];
 *   host   [label="PMRMemoryManager\n(one instance)"];
 *   device [label="GPUMemoryManager\n(one instance, GPU builds only)"];
 *   pool   [label="std::pmr::synchronized_pool_resource"];
 *   pages  [label="DevicePool\n(a ManualPooledMemoryManager)"];
 *   caller -> facade [label="getInstance()"];
 *   facade -> host   [label="owns; no device,\nor device is the host"];
 *   facade -> device [label="owns; any other device"];
 *   host   -> pool   [label="holds"];
 *   device -> pages  [label="holds"];
 * }
 * @enddot
 *
 * The singleton owns the two managers. Its constructor creates them, and they
 * are never destroyed, unless you replace one through resetMemoryManager().
 * Objects with static storage duration can hence free memory while the program
 * shuts down. They must not allocate before main(): the order in which static
 * objects are constructed is not defined across translation units, i.e. the
 * singleton might not exist yet.
 *
 * Peano codes allocate big arrays of only a few different sizes, such as the
 * data of cells and faces, at a high rate, often on one thread, and release them
 * on another one. With glibc's malloc, such a pattern
 * leaves a lot of free memory stuck within the per-thread arenas, i.e. the
 * memory footprint of a code can be way bigger than the memory it actually
 * uses.
 *
 * The manager serves Peano's data management: the data classes which the
 * Python API generates for cells and faces, the arrays of exahype2::CellData
 * and the exchange buffers of the stacks draw their memory from it. They ask
 * tarch::allocateMemory() for tarch::memory::AllocationMode::Recycle. Without
 * this flag, tarch::allocateMemory() is a plain allocation through the system,
 * i.e. compute kernels decide themselves how they handle their memory.
 *
 * Why we pool and what we have measured is recorded in the architecture
 * decision records in src/tarch/memory/adrs.
 */
class tarch::memory::MemoryManager: public tarch::memory::AbstractMemoryManager {
  private:
    static MemoryManager _singleton;

    /**
     * The managers of main memory and of the devices. Without GPU offloading,
     * there is no manager of the devices.
     */
    AbstractMemoryManager* _hostManager{nullptr};
    AbstractMemoryManager* _deviceManager{nullptr};

    /**
     * Create the managers.
     */
    MemoryManager();

  public:
    static MemoryManager& getInstance();

    /**
     * Replace the manager of the host or of the devices
     *
     * For example, this is how you switch main memory to the free lists of
     * ManualPooledMemoryManager:
     *
     *     tarch::memory::MemoryManager::getInstance().resetMemoryManager(
     *       new tarch::memory::ManualPooledMemoryManager(), tarch::accelerator::Device::HostDevice
     *     );
     *
     * The singleton takes over the ownership of the new manager, i.e. you must
     * not delete it, and it deletes the previous one.
     *
     * A block has to be released by the manager which has handed it out. The
     * previous manager hence must not have any block in use, which we assert,
     * i.e. best call this routine at the start of the program. Blocks of
     * AllocationMode::Native are not tracked and hence do not count.
     *
     * Not thread-safe. SYCL has no device number of the host, so the host
     * manager cannot be replaced there.
     *
     * @param manager Manager to use from now on, created through new.
     * @param device  The host or any device, which selects the manager to
     *   replace. A manager for devices has to implement the routines with a
     *   device argument for devices.
     */
    void resetMemoryManager(AbstractMemoryManager* manager, DeviceType device);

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

    /**
     * Clear the managers of the host and, with GPU offloading, of the devices.
     * Not thread-safe, see PMRMemoryManager::clear().
     */
    void clear() override;

    /**
     * @return Sum over host and devices.
     */
    std::size_t getAllocatedMemory() const override;

    #if defined(MemoryUsageStatistics)
    /**
     * @return Sum over host and devices.
     */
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
