#include "tarch/memory/ManualPooledMemoryManager.h"

#include "tarch/memory/memory.h"
#include "tarch/Assertions.h"
#include "tarch/compiler/CompilerSpecificSettings.h"
#include "tarch/multicore/Lock.h"

#include <cstring>
#include <new>
#include <sstream>

tarch::logging::Log tarch::memory::ManualPooledMemoryManager::_log(
  "tarch::memory::ManualPooledMemoryManager"
);

tarch::memory::ManualPooledMemoryManager::~ManualPooledMemoryManager() { clear(); }

void* tarch::memory::ManualPooledMemoryManager::acquirePage(
  std::size_t size, [[maybe_unused]] DeviceKey device
) {
  return ::operator new[](size, std::align_val_t(AlignmentOnHeap));
}

void tarch::memory::ManualPooledMemoryManager::releasePage(
  void* page, [[maybe_unused]] DeviceKey device
) {
  ::operator delete[](page, std::align_val_t(AlignmentOnHeap));
}

void* tarch::memory::ManualPooledMemoryManager::grabPage(
  std::size_t size, DeviceKey device
) {
  assertion1(size > 0, device);

  tarch::multicore::Lock lock(_semaphore);

  DeviceMemory&       deviceMemory = _deviceMemory[device];
  std::vector<void*>& freePages    = deviceMemory.freePages[size];

  void* result = nullptr;
  if (freePages.empty()) {
    result = acquirePage(size, device);
    assertion2(result != nullptr, size, device);
    _allocatedMemory += size;
  } else {
    result = freePages.back();
    freePages.pop_back();
  }

  const bool isNewEntry = deviceMemory.usedPages.emplace(result, size).second;
  if (not isNewEntry) {
    logError(
      "grabPage()",
      "got pointer "
        << result << " on device " << device << " which is already in use. "
        << "Has it been released through std::free() or delete[]?"
    );
    assertion2(false, result, device);
  }

  #if defined(MemoryUsageStatistics)
  _usedMemory += size;
  _maxUsedMemory = std::max(_maxUsedMemory, _usedMemory);
  #endif

  return result;
}

void tarch::memory::ManualPooledMemoryManager::returnPage(void* page, DeviceKey device) {
  tarch::multicore::Lock lock(_semaphore);

  DeviceMemory& deviceMemory = _deviceMemory[device];
  auto          usedPage     = deviceMemory.usedPages.find(page);

  if (usedPage == deviceMemory.usedPages.end()) {
    logError(
      "returnPage()",
      "pointer " << page << " on device " << device
                 << " has not been allocated through this manager"
    );
    assertion2(false, page, device);
    return;
  }

  const std::size_t size = usedPage->second;
  deviceMemory.usedPages.erase(usedPage);
  deviceMemory.freePages[size].push_back(page);
  #if defined(MemoryUsageStatistics)
  _usedMemory -= size;
  #endif
}

void* tarch::memory::ManualPooledMemoryManager::allocateOnDevice(
  std::size_t size, DeviceKey device, AllocationMode mode
) {
  if (mode == AllocationMode::Native) {
    void* result = acquirePage(size, device);
    assertion2(result != nullptr, size, device);
    return result;
  }
  return grabPage(size, device);
}

void tarch::memory::ManualPooledMemoryManager::freeOnDevice(
  void* pointer, DeviceKey device, AllocationMode mode
) {
  if (pointer == nullptr) {
    return;
  }

  if (mode == AllocationMode::Recycle) {
    returnPage(pointer, device);
    return;
  }

  #if PeanoDebug >= 1
  {
    tarch::multicore::Lock lock(_semaphore);
    if (_deviceMemory[device].usedPages.count(pointer) != 0) {
      logError(
        "freeOnDevice()",
        "pointer " << pointer << " on device " << device
                   << " is a recycled one, but is freed as native one"
      );
      assertion2(false, pointer, device);
    }
  }
  #endif

  releasePage(pointer, device);
}

void* tarch::memory::ManualPooledMemoryManager::allocateRawData(
  std::size_t size, AllocationMode mode
) {
  if (mode == AllocationMode::Native) {
    return allocateOnDevice(size, accelerator::Device::HostDevice, mode);
  }

  const std::size_t pageSize = tarch::padSizeToAlignment(size, AlignmentOnHeap);
  void*             result   = allocateOnDevice(
    pageSize, accelerator::Device::HostDevice, mode
  );
  #if PeanoDebug >= 1
  std::memset(result, 0xFF, pageSize);
  #endif
  return result;
}

void tarch::memory::ManualPooledMemoryManager::free(void* pointer, AllocationMode mode) {
  freeOnDevice(pointer, accelerator::Device::HostDevice, mode);
}

void* tarch::memory::ManualPooledMemoryManager::allocateRawData(
  std::size_t size, DeviceType device, AllocationMode mode
) {
  assertion1(isHost(device), size);
  return allocateRawData(size, mode);
}

void tarch::memory::ManualPooledMemoryManager::free(
  void* pointer, DeviceType device, AllocationMode mode
) {
  assertion1(isHost(device), pointer);
  free(pointer, mode);
}

void tarch::memory::ManualPooledMemoryManager::clear() {
  tarch::multicore::Lock lock(_semaphore);

  for (auto& [device, deviceMemory] : _deviceMemory) {
    for (auto& [size, pages] : deviceMemory.freePages) {
      for (void* page : pages) {
        releasePage(page, device);
        _allocatedMemory -= size;
      }
      pages.clear();
    }
  }
}

std::size_t tarch::memory::ManualPooledMemoryManager::getAllocatedMemory() const {
  tarch::multicore::Lock lock(_semaphore);
  return _allocatedMemory;
}

#if defined(MemoryUsageStatistics)
std::size_t tarch::memory::ManualPooledMemoryManager::getUsedMemory() const {
  tarch::multicore::Lock lock(_semaphore);
  return _usedMemory;
}
#endif

std::string tarch::memory::ManualPooledMemoryManager::toString() const {
  tarch::multicore::Lock lock(_semaphore);

  std::ostringstream message;
  message << "(allocated=" << _allocatedMemory;
  #if defined(MemoryUsageStatistics)
  message << ",used=" << _usedMemory << ",max-used=" << _maxUsedMemory;
  #endif
  message << ")";
  return message.str();
}


void tarch::memory::ManualPooledMemoryManager::copyData(
  void* destination, void* source, std::size_t length, DeviceType, DeviceType
) {
  std::memcpy(destination, source, length);
}
