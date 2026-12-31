// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/memory/AbstractMemoryManager.h"
#include "tarch/memory/Alignment.h"

#include <string>

namespace tarch {
  namespace memory {
    class NativeMemoryManager;
  }
} // namespace tarch

/**
 * Manager of main memory which maps each request onto new[] and delete[]
 *
 * Nothing is pooled or booked, i.e. free() returns the memory to the C++
 * library straightaway, and getAllocatedMemory() and getUsedMemory() are
 * always zero. The blocks are aligned, by default to DefaultAlignment. See
 * AbstractMemoryManager for the interface.
 *
 * All operations are thread-safe.
 */
class tarch::memory::NativeMemoryManager: public tarch::memory::AbstractMemoryManager {
  private:
    const std::size_t _alignment;

  public:
    /**
     * @param alignment Of each block, a power of two, or zero for none.
     */
    explicit NativeMemoryManager(std::size_t alignment = DefaultAlignment);
    ~NativeMemoryManager() override = default;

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
