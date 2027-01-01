// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "tarch/accelerator/GPUNativeMemoryManager.h"

#include "tarch/Assertions.h"

#if defined(GPUOffloadingOMP)

#include <omp.h>
#include <cstdlib>
#include <cstring>

#if defined(OMPUnifiedSharedMemory)
#pragma omp requires unified_shared_memory
#endif

void* tarch::accelerator::GPUNativeMemoryManager::allocateRawData(std::size_t size, tarch::MemoryLocation location) {
  assertion1(not isHost(location), location);
  #if defined(OMPUnifiedSharedMemory)
  return std::malloc(size);
  #else
  return omp_target_alloc(size, location);
  #endif
}

void tarch::accelerator::GPUNativeMemoryManager::free(void* pointer, [[maybe_unused]] tarch::MemoryLocation location) {
  #if defined(OMPUnifiedSharedMemory)
  std::free(pointer);
  #else
  omp_target_free(pointer, location);
  #endif
}

void tarch::accelerator::GPUNativeMemoryManager::copyData(
  void*                 destination,
  void*                 source,
  std::size_t           length,
  tarch::MemoryLocation destinationLocation,
  tarch::MemoryLocation sourceLocation
) {
  #if defined(OMPUnifiedSharedMemory)
  std::memcpy(destination, source, length);
  #else
  // OpenMP numbers the host after the devices, not -1
  omp_target_memcpy(
    destination, source, length, 0, 0,
    isHost(destinationLocation) ? omp_get_initial_device() : destinationLocation,
    isHost(sourceLocation) ? omp_get_initial_device() : sourceLocation
  );
  #endif
}

void tarch::accelerator::GPUNativeMemoryManager::clear() {}

std::size_t tarch::accelerator::GPUNativeMemoryManager::getAllocatedMemory() const { return 0; }

#if defined(MemoryUsageStatistics)
std::size_t tarch::accelerator::GPUNativeMemoryManager::getUsedMemory() const { return 0; }
#endif

std::string tarch::accelerator::GPUNativeMemoryManager::toString() const { return "(native-device)"; }

#endif
