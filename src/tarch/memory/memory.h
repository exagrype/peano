// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/accelerator/Device.h"
#include "tarch/memory/AllocationMode.h"

#include <cstddef>
#include <string>

namespace tarch {
  enum class MemoryLocation {
    /**
     * Create data on the heap of the local device. That is, if you run
     * on an accelerator, use the accelerator's heap. If you invoke it
     * on the host, use the host's accelerator.
     *
     * The alignment of this routine can be controlled via the compile
     * time constant AlignmentOnHeap. It is typically set (to a default)
     * within the corresponding compiler-specific header-file in
     * tarch/compiler.
     */
    Heap,
    /**
     * To be used on host only.
     */
    ManagedSharedAcceleratorDeviceMemory
  };

  std::string toString(MemoryLocation value);

  namespace internal {
    void* allocateRawData(
      std::size_t    size,
      MemoryLocation location,
      int            device
    );

    void* allocateRawData(
      std::size_t            size,
      MemoryLocation         location,
      int                    device,
      memory::AllocationMode mode
    );
  } // namespace internal

  /**
   * Allocates memory on the specified memory location
   *
   * The device id is an optional argument that is required for
   * memory allocation on an accelerator. Default is -1 (HostDevice).
   * For memory allocation on accelerators, passing a device id >= 0 is necessary.
   *
   *
   * By default, the data stems from the system, and the caller is free to
   * handle its memory as it sees fit. Compute kernels use this default. With
   * memory::AllocationMode::Recycle, the data comes from Peano's memory pool
   * tarch::memory::MemoryManager instead, which Peano's data management does,
   * e.g. the generated data classes of cells and faces. The pool serves
   * MemoryLocation::Heap only. Pooled data has to be released through
   * freeMemory() with the same mode.
   *
   * @param count Number of elements to allocate memory for.
   * @param location Location on where to allocate the memory.
   * @param device (Optional) device id for memory allocation on accelerators.
   *   The pool ignores it, as it holds host memory.
   * @param mode (Optional) memory::AllocationMode::Recycle picks the memory
   *   pool, memory::AllocationMode::Native (default) the system.
  */
  template <class T = double>
  T* allocateMemory(
    std::size_t count,
    MemoryLocation location,
    int device = accelerator::Device::HostDevice,
    memory::AllocationMode mode = memory::AllocationMode::Native
) {
    return reinterpret_cast<T*>(internal::allocateRawData(
      count * sizeof(T),
      location,
      device,
      mode
    ));
  }

  /**
   * Free memory
   *
   * This routine is thread-safe in the sense that it checks if data actually
   * point to something that is not nullptr. If data is the nullptr, the
   * operation degenerates to nop. This is important as we use the routine
   * within smart pointers, where we don't want to check manually if data is
   * actually nullptr or not.
   */
  void freeMemory(
    void* data,
    MemoryLocation location,
    int device = accelerator::Device::HostDevice
  );

  /**
   * Counterpart of allocateMemory() with a memory::AllocationMode: mode has
   * to be the one of the allocation. With memory::AllocationMode::Native, this
   * is freeMemory() without a mode, which is the one to release such data.
   * Releasing pooled data without memory::AllocationMode::Recycle corrupts
   * the pool, and this is only detected once the system hands out the same
   * address to the pool again.
   */
  void freeMemory(
    void*                  data,
    MemoryLocation         location,
    int                    device,
    memory::AllocationMode mode
  );

  /**
   * @return The smallest multiple of alignment which is not smaller than size.
   */
  std::size_t padSizeToAlignment(std::size_t size, std::size_t alignment);
} // namespace tarch
