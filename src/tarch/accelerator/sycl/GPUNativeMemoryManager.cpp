// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "tarch/accelerator/GPUNativeMemoryManager.h"

#include "tarch/Assertions.h"

#if defined(GPUOffloadingSYCL)

#include "tarch/accelerator/accelerator.h"

void* tarch::accelerator::GPUNativeMemoryManager::allocateRawData(std::size_t size, tarch::MemoryLocation location) {
  assertion1(not isHost(location), location);
  return ::sycl::malloc_device(size, getSYCLQueue(location));
}

void tarch::accelerator::GPUNativeMemoryManager::free(void* pointer, tarch::MemoryLocation location) {
  if (pointer != nullptr) {
    ::sycl::free(pointer, getSYCLQueue(location));
  }
}

void tarch::accelerator::GPUNativeMemoryManager::copyData(
  void*                 destination,
  void*                 source,
  std::size_t           length,
  tarch::MemoryLocation destinationLocation,
  tarch::MemoryLocation sourceLocation
) {
  getSYCLQueue(isHost(destinationLocation) ? sourceLocation : destinationLocation)
    .memcpy(destination, source, length)
    .wait();
}

void tarch::accelerator::GPUNativeMemoryManager::clear() {}

std::size_t tarch::accelerator::GPUNativeMemoryManager::getAllocatedMemory() const { return 0; }

#if defined(MemoryUsageStatistics)
std::size_t tarch::accelerator::GPUNativeMemoryManager::getUsedMemory() const { return 0; }
#endif

std::string tarch::accelerator::GPUNativeMemoryManager::toString() const { return "(native-device)"; }

#endif
