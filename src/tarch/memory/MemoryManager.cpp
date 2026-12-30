// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "tarch/memory/MemoryManager.h"

#include "tarch/Assertions.h"
#include "tarch/memory/NativeMemoryManager.h"
#if defined(UseManualPooledMemoryManagerForHost)
#include "tarch/memory/ManualPooledMemoryManager.h"
#else
#include "tarch/memory/PMRMemoryManager.h"
#endif

#if defined(GPUOffloadingOMP) || defined(GPUOffloadingSYCL)
#include "tarch/accelerator/GPUMemoryManager.h"
#include "tarch/accelerator/GPUNativeMemoryManager.h"
#endif


// Construct the singleton in front of all other static objects, which might
// allocate memory
#if defined(__GNUC__)
__attribute__((init_priority(101)))
#endif
tarch::memory::MemoryManager tarch::memory::MemoryManager::_singleton;


namespace {
  int toIndex(tarch::memory::AllocationMode mode) { return mode == tarch::memory::AllocationMode::Native ? 0 : 1; }

  bool isHost(tarch::MemoryLocation location) { return location == tarch::accelerator::Device::HostDevice; }
} // namespace


tarch::memory::MemoryManager::MemoryManager() {
  _hostManagers[toIndex(AllocationMode::Native)]  = new NativeMemoryManager();
#if defined(UseManualPooledMemoryManagerForHost)
  _hostManagers[toIndex(AllocationMode::Recycle)] = new ManualPooledMemoryManager();
#else
  _hostManagers[toIndex(AllocationMode::Recycle)] = new PMRMemoryManager();
#endif
#if defined(GPUOffloadingOMP) || defined(GPUOffloadingSYCL)
  _deviceManagers[toIndex(AllocationMode::Native)]  = new tarch::accelerator::GPUNativeMemoryManager();
  _deviceManagers[toIndex(AllocationMode::Recycle)] = new tarch::accelerator::GPUMemoryManager();
#endif
}


tarch::memory::MemoryManager& tarch::memory::MemoryManager::getInstance() { return _singleton; }


tarch::memory::AbstractMemoryManager& tarch::memory::MemoryManager::getManager(
  MemoryLocation location, AllocationMode mode
) const {
  AbstractMemoryManager* result = isHost(location) ? _hostManagers[toIndex(mode)] : _deviceManagers[toIndex(mode)];
  assertionMsg(result != nullptr, "code has been built without GPU offloading");
  return *result;
}


void tarch::memory::MemoryManager::resetMemoryManager(
  AbstractMemoryManager* manager, MemoryLocation location, AllocationMode mode
) {
  assertion(manager != nullptr);
  AbstractMemoryManager*& current = isHost(location) ? _hostManagers[toIndex(mode)] : _deviceManagers[toIndex(mode)];
  assertionMsg(current != nullptr, "code has been built without GPU offloading");
  if (manager != current) {
#if defined(MemoryUsageStatistics)
    assertion1(current->getUsedMemory() == 0, current->toString());
#endif
    delete current;
    current = manager;
  }
}


void* tarch::memory::MemoryManager::allocateRawData(std::size_t size, MemoryLocation location, AllocationMode mode) {
  return getManager(location, mode).allocateRawData(size, location);
}


void tarch::memory::MemoryManager::free(void* pointer, MemoryLocation location, AllocationMode mode) {
  getManager(location, mode).free(pointer, location);
}


void tarch::memory::MemoryManager::clear() {
  for (AbstractMemoryManager* manager : _hostManagers) {
    manager->clear();
  }
  for (AbstractMemoryManager* manager : _deviceManagers) {
    if (manager != nullptr) {
      manager->clear();
    }
  }
}


std::size_t tarch::memory::MemoryManager::getAllocatedMemory() const {
  std::size_t result = 0;
  for (AbstractMemoryManager* manager : _hostManagers) {
    result += manager->getAllocatedMemory();
  }
  for (AbstractMemoryManager* manager : _deviceManagers) {
    if (manager != nullptr) {
      result += manager->getAllocatedMemory();
    }
  }
  return result;
}


#if defined(MemoryUsageStatistics)
std::size_t tarch::memory::MemoryManager::getUsedMemory() const {
  std::size_t result = 0;
  for (AbstractMemoryManager* manager : _hostManagers) {
    result += manager->getUsedMemory();
  }
  for (AbstractMemoryManager* manager : _deviceManagers) {
    if (manager != nullptr) {
      result += manager->getUsedMemory();
    }
  }
  return result;
}
#endif


std::string tarch::memory::MemoryManager::toString() const {
  std::string result = "(host-native=" + _hostManagers[toIndex(AllocationMode::Native)]->toString()
                       + ",host-pooled=" + _hostManagers[toIndex(AllocationMode::Recycle)]->toString();
  if (_deviceManagers[toIndex(AllocationMode::Recycle)] != nullptr) {
    result += ",devices-native=" + _deviceManagers[toIndex(AllocationMode::Native)]->toString()
              + ",devices-pooled=" + _deviceManagers[toIndex(AllocationMode::Recycle)]->toString();
  }
  return result + ")";
}


void tarch::memory::MemoryManager::copyData(
  void*          destination,
  void*          source,
  std::size_t    length,
  MemoryLocation destinationLocation,
  MemoryLocation sourceLocation
) {
  const MemoryLocation device = isHost(destinationLocation) ? sourceLocation : destinationLocation;
  getManager(device, AllocationMode::Native)
    .copyData(destination, source, length, destinationLocation, sourceLocation);
}
