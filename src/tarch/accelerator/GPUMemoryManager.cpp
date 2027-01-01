// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "tarch/accelerator/GPUMemoryManager.h"

#include "tarch/Assertions.h"

#if defined(GPUOffloadingOMP) or defined(GPUOffloadingSYCL)

tarch::accelerator::GPUMemoryManager::DevicePool::~DevicePool() {
  clear();
}

void* tarch::accelerator::GPUMemoryManager::DevicePool::acquirePage(std::size_t size, tarch::MemoryLocation location) {
  return device.allocateRawData(size, location);
}

void tarch::accelerator::GPUMemoryManager::DevicePool::releasePage(void* page, tarch::MemoryLocation location) {
  device.free(page, location);
}

void* tarch::accelerator::GPUMemoryManager::allocateRawData(std::size_t size, tarch::MemoryLocation location) {
  assertion1(not isHost(location), location);
  return _devicePool.grabPage(size, location);
}

void tarch::accelerator::GPUMemoryManager::free(void* devicePointer, tarch::MemoryLocation location) {
  _devicePool.returnPage(devicePointer, location);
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
  void*                 destination,
  void*                 source,
  std::size_t           length,
  tarch::MemoryLocation destinationLocation,
  tarch::MemoryLocation sourceLocation
) {
  _devicePool.device.copyData(destination, source, length, destinationLocation, sourceLocation);
}

#endif
