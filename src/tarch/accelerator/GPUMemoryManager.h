// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#ifndef GPU_MEMORY_MANAGER_H
#define GPU_MEMORY_MANAGER_H

#include "tarch/accelerator/GPUNativeMemoryManager.h"
#include "tarch/memory/ManualPooledMemoryManager.h"

namespace tarch {
  namespace accelerator {
    class GPUMemoryManager;
  }
}

/**
 * Pooling manager of persistent memory on the GPUs
 *
 * The idea is that this is basically a heap rep for the GPU and that code
 * requiring GPU memory does not allocate this memory but instead grabs it
 * from here. As it is not freed afterwards, we avoid overheads that arise
 * from frequent re-allocation.
 *
 * It seems that memory allocation on GPUs is very slow with most OMP runtimes.
 * Therefore, it is reasonable to manage the GPU memory in the user space.
 *
 * This is no singleton. tarch::memory::MemoryManager owns the instance which
 * serves Peano's requests for device memory with AllocationMode::Recycle, i.e.
 * do not create one yourself but go through MemoryManager.
 *
 * See tarch::memory::AbstractMemoryManager for the interface. This class
 * serves devices only. The pointers handed out are device pointers, i.e. do not
 * use them on the host (unless the code uses unified shared memory).
 *
 * The bookkeeping is the one of tarch::memory::ManualPooledMemoryManager, of
 * which we hold an instance which takes its pages from a
 * GPUNativeMemoryManager.
 */
class tarch::accelerator::GPUMemoryManager:
  public tarch::memory::AbstractMemoryManager {
  private:
    /**
     * Free lists whose pages live on the devices.
     */
    class DevicePool: public tarch::memory::ManualPooledMemoryManager {
      private:
        void* acquirePage(std::size_t size, tarch::MemoryLocation location) override;
        void  releasePage(void* page, tarch::MemoryLocation location) override;

      public:
        GPUNativeMemoryManager device;

        using tarch::memory::ManualPooledMemoryManager::grabPage;
        using tarch::memory::ManualPooledMemoryManager::returnPage;

        /**
         * Invoke clear() while releasePage() is still available.
         */
        ~DevicePool() override;
    };

    DevicePool _devicePool;

  public:
    GPUMemoryManager() = default;

    void* allocateRawData(std::size_t size, tarch::MemoryLocation location) override;

    void free(void* devicePointer, tarch::MemoryLocation location) override;

    void clear() override;

    std::size_t getAllocatedMemory() const override;

    #if defined(MemoryUsageStatistics)
    std::size_t getUsedMemory() const override;
    #endif

    std::string toString() const override;

    /**
     * See GPUNativeMemoryManager::copyData().
     */
    void copyData(
      void*                 destination,
      void*                 source,
      std::size_t           length,
      tarch::MemoryLocation destinationLocation,
      tarch::MemoryLocation sourceLocation
    ) override;
};

#endif
