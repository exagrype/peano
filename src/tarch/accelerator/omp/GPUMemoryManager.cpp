#include "tarch/accelerator/GPUMemoryManager.h"

#include "tarch/Assertions.h"

#if defined(GPUOffloadingOMP)

#include <omp.h>
#include <cstdlib>
#include <cstring>

#if defined(OMPUnifiedSharedMemory)
#pragma omp requires unified_shared_memory
#endif

tarch::accelerator::GPUMemoryManager::DevicePool::~DevicePool() {
  clear();
}

tarch::accelerator::GPUMemoryManager::DevicePool::DeviceKey
tarch::accelerator::GPUMemoryManager::toKey(DeviceType device) {
  return device;
}

void* tarch::accelerator::GPUMemoryManager::DevicePool::acquirePage(
  std::size_t size, DeviceKey device
) {
  #if defined(OMPUnifiedSharedMemory)
  return std::malloc(size);
  #else
  return omp_target_alloc(size, static_cast<int>(device));
  #endif
}

void tarch::accelerator::GPUMemoryManager::DevicePool::releasePage(
  void* page, DeviceKey device
) {
  #if defined(OMPUnifiedSharedMemory)
  std::free(page);
  #else
  omp_target_free(page, static_cast<int>(device));
  #endif
}

void* tarch::accelerator::GPUMemoryManager::allocateRawData(
  std::size_t size, tarch::memory::AllocationMode
) {
  assertion1(false, size);
  return nullptr;
}

void* tarch::accelerator::GPUMemoryManager::allocateRawData(
  std::size_t size, DeviceType device, tarch::memory::AllocationMode mode
) {
  return _devicePool.allocateOnDevice(size, toKey(device), mode);
}

void tarch::accelerator::GPUMemoryManager::free(
  void* pointer, tarch::memory::AllocationMode
) {
  assertion1(pointer == nullptr, pointer);
}

void tarch::accelerator::GPUMemoryManager::free(
  void* devicePointer, DeviceType device, tarch::memory::AllocationMode mode
) {
  _devicePool.freeOnDevice(devicePointer, toKey(device), mode);
}

void tarch::accelerator::GPUMemoryManager::clear() { _devicePool.clear(); }

std::size_t tarch::accelerator::GPUMemoryManager::getAllocatedMemory() const {
  return _devicePool.getAllocatedMemory();
}

#if defined(MemoryUsageStatistics)
std::size_t tarch::accelerator::GPUMemoryManager::getUsedMemory() const {
  return _devicePool.getUsedMemory();
}
#endif

std::string tarch::accelerator::GPUMemoryManager::toString() const {
  return _devicePool.toString();
}

void tarch::accelerator::GPUMemoryManager::copyData(
  void*                          destination,
  void*                          source,
  std::size_t                    length,
  tarch::accelerator::DeviceType destinationDevice,
  tarch::accelerator::DeviceType sourceDevice
) {
  #if defined(OMPUnifiedSharedMemory)
  std::memcpy(destination, source, length);
  #else
  omp_target_memcpy(
    destination, source, length, 0, 0, destinationDevice, sourceDevice
  );
  #endif
}
#endif
