#include "tarch/memory/MemoryManager.h"

#include "tarch/Assertions.h"
#include "tarch/memory/PMRMemoryManager.h"

#if defined(GPUOffloadingOMP) || defined(GPUOffloadingSYCL)
#include "tarch/accelerator/GPUMemoryManager.h"
#endif


tarch::memory::MemoryManager tarch::memory::MemoryManager::_singleton;


tarch::memory::MemoryManager::MemoryManager():
  _hostManager(new PMRMemoryManager()) {
#if defined(GPUOffloadingOMP) || defined(GPUOffloadingSYCL)
  _deviceManager = new tarch::accelerator::GPUMemoryManager();
#endif
}


tarch::memory::MemoryManager& tarch::memory::MemoryManager::getInstance() { return _singleton; }


void tarch::memory::MemoryManager::resetMemoryManager(AbstractMemoryManager* manager, DeviceType device) {
  assertion(manager != nullptr);
  AbstractMemoryManager*& current = isHost(device) ? _hostManager : _deviceManager;
  assertionMsg(current != nullptr, "code has been built without GPU offloading");
  if (manager != current) {
    assertion1(current->getUsedMemory() == 0, current->toString());
    delete current;
    current = manager;
  }
}


void* tarch::memory::MemoryManager::allocateRawData(std::size_t size, AllocationMode mode) {
  return _hostManager->allocateRawData(size, mode);
}


void* tarch::memory::MemoryManager::allocateRawData(std::size_t size, DeviceType device, AllocationMode mode) {
  if (isHost(device)) {
    return allocateRawData(size, mode);
  }
  assertionMsg(_deviceManager != nullptr, "code has been built without GPU offloading");
  return _deviceManager->allocateRawData(size, device, mode);
}


void tarch::memory::MemoryManager::free(void* pointer, AllocationMode mode) {
  _hostManager->free(pointer, mode);
}


void tarch::memory::MemoryManager::free(void* pointer, DeviceType device, AllocationMode mode) {
  if (isHost(device)) {
    free(pointer, mode);
  } else {
    assertionMsg(_deviceManager != nullptr, "code has been built without GPU offloading");
    _deviceManager->free(pointer, device, mode);
  }
}


void tarch::memory::MemoryManager::clear() {
  _hostManager->clear();
  if (_deviceManager != nullptr) {
    _deviceManager->clear();
  }
}


std::size_t tarch::memory::MemoryManager::getAllocatedMemory() const {
  std::size_t result = _hostManager->getAllocatedMemory();
  if (_deviceManager != nullptr) {
    result += _deviceManager->getAllocatedMemory();
  }
  return result;
}


#if defined(MemoryUsageStatistics)
std::size_t tarch::memory::MemoryManager::getUsedMemory() const {
  std::size_t result = _hostManager->getUsedMemory();
  if (_deviceManager != nullptr) {
    result += _deviceManager->getUsedMemory();
  }
  return result;
}
#endif


std::string tarch::memory::MemoryManager::toString() const {
  std::string result = "(host=" + _hostManager->toString();
  if (_deviceManager != nullptr) {
    result += ",devices=" + _deviceManager->toString();
  }
  return result + ")";
}


void tarch::memory::MemoryManager::copyData(
  void* destination, void* source, std::size_t length, DeviceType destinationDevice, DeviceType sourceDevice
) {
  if (isHost(destinationDevice) and isHost(sourceDevice)) {
    _hostManager->copyData(destination, source, length, destinationDevice, sourceDevice);
  } else {
    assertionMsg(_deviceManager != nullptr, "code has been built without GPU offloading");
    _deviceManager->copyData(destination, source, length, destinationDevice, sourceDevice);
  }
}
