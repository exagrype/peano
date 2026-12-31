#include "tarch/accelerator/GPUMemoryManager.h"

#include "tarch/Assertions.h"

#if defined(GPUOffloadingSYCL)

#include "tarch/accelerator/accelerator.h"

tarch::accelerator::GPUMemoryManager::DevicePool::~DevicePool() {
  clear();
}

tarch::accelerator::GPUMemoryManager::DevicePool::DeviceKey
tarch::accelerator::GPUMemoryManager::toKey(DeviceType device) {
  return reinterpret_cast<DevicePool::DeviceKey>(&device);
}

void* tarch::accelerator::GPUMemoryManager::DevicePool::acquirePage(
  std::size_t size, DeviceKey device
) {
  return ::sycl::malloc_device(size, *reinterpret_cast<::sycl::queue*>(device));
}

void tarch::accelerator::GPUMemoryManager::DevicePool::releasePage(
  void* page, DeviceKey device
) {
  ::sycl::free(page, *reinterpret_cast<::sycl::queue*>(device));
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
  void*  destination,
  void*  source,
  std::size_t length,
  ::sycl::queue& destinationDevice,
  ::sycl::queue&
) {
  destinationDevice.memcpy(destination, source, length).wait();
}

#endif
