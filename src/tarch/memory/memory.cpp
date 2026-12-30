#include "tarch/memory/memory.h"

#include "tarch/Assertions.h"
#include "tarch/compiler/CompilerSpecificSettings.h"
#include "tarch/memory/MemoryManager.h"

#include <cstdlib>

std::string tarch::toString(MemoryLocation value) {
  switch (value) {
  case MemoryLocation::Heap:
    return "heap";
  case MemoryLocation::ManagedSharedAcceleratorDeviceMemory:
    return "managed-shared-accelerator-device";
  }
  return "<undef>";
}

void* tarch::internal::allocateRawData(
  std::size_t size, [[maybe_unused]] MemoryLocation location, [[maybe_unused]] int device
) {
  assertion2(size > 0, size, toString(location));
  #if defined(GPUOffloadingSYCL)
  assertion1(device == accelerator::Device::HostDevice, device);
  #endif
  // Aligned alloc requires size to be a multiple of the alignment
  void* data = std::aligned_alloc(
    AlignmentOnHeap,
    padSizeToAlignment(size, AlignmentOnHeap)
  );
  assertion(data);
  return data;
}

void tarch::freeMemory(void* data, MemoryLocation, [[maybe_unused]] int device) {
  #if defined(GPUOffloadingSYCL)
  assertion1(device == accelerator::Device::HostDevice, device);
  #endif
  std::free(data);
}

std::size_t tarch::padSizeToAlignment(std::size_t size, std::size_t alignment) {
  assertion(size > 0);
  assertion(alignment > 0);
  // Aligned alloc requires size to be a multiple of alignment, therefore we
  // need to check it. Also see:
  // https://en.cppreference.com/w/c/memory/aligned_alloc
  // Pad to nearest multiple of alignment.
  int padding = size % alignment == 0 ? 0 : alignment - (size % alignment);
  return size + padding;
}

void* tarch::internal::allocateRawData(
  std::size_t                   size,
  MemoryLocation                location,
  int                           device,
  tarch::memory::AllocationMode mode
) {
  if (mode == tarch::memory::AllocationMode::Native) {
    return allocateRawData(size, location, device);
  }
  assertion2(location == MemoryLocation::Heap, size, toString(location));
  return tarch::memory::MemoryManager::getInstance().allocateRawData(size);
}

void tarch::freeMemory(
  void*                         data,
  MemoryLocation                location,
  int                           device,
  tarch::memory::AllocationMode mode
) {
  if (mode == tarch::memory::AllocationMode::Native) {
    freeMemory(data, location, device);
    return;
  }
  assertion1(location == MemoryLocation::Heap, toString(location));
  tarch::memory::MemoryManager::getInstance().free(data);
}
