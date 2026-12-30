// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "tarch/memory/ManualPooledMemoryManager.h"

#include "tarch/memory/memory.h"
#include "tarch/Assertions.h"
#include "tarch/multicore/Lock.h"

#include <cstring>
#include <new>
#include <sstream>

tarch::logging::Log tarch::memory::ManualPooledMemoryManager::_log(
  "tarch::memory::ManualPooledMemoryManager"
);

tarch::memory::ManualPooledMemoryManager::ManualPooledMemoryManager(std::size_t alignment):
  _alignment(alignment) {}

tarch::memory::ManualPooledMemoryManager::~ManualPooledMemoryManager() { clear(); }

void* tarch::memory::ManualPooledMemoryManager::acquirePage(
  std::size_t size, [[maybe_unused]] MemoryLocation location
) {
  return _alignment == 0 ? ::operator new[](size) : ::operator new[](size, std::align_val_t(_alignment));
}

void tarch::memory::ManualPooledMemoryManager::releasePage(
  void* page, [[maybe_unused]] MemoryLocation location
) {
  if (_alignment == 0) {
    ::operator delete[](page);
  } else {
    ::operator delete[](page, std::align_val_t(_alignment));
  }
}

void* tarch::memory::ManualPooledMemoryManager::grabPage(
  std::size_t size, MemoryLocation location
) {
  assertion1(size > 0, location);

  tarch::multicore::Lock lock(_semaphore);

  LocationMemory&     locationMemory = _memory[location];
  std::vector<void*>& freePages    = locationMemory.freePages[size];

  void* result = nullptr;
  if (freePages.empty()) {
    result = acquirePage(size, location);
    assertion2(result != nullptr, size, location);
    _allocatedMemory += size;
  } else {
    result = freePages.back();
    freePages.pop_back();
  }

  const bool isNewEntry = locationMemory.usedPages.emplace(result, size).second;
  if (not isNewEntry) {
    logError(
      "grabPage()",
      "got pointer "
        << result << " at location " << location << " which is already in use. "
        << "Has it been released through std::free() or delete[]?"
    );
    assertion2(false, result, location);
  }

  #if defined(MemoryUsageStatistics)
  _usedMemory += size;
  _maxUsedMemory = std::max(_maxUsedMemory, _usedMemory);
  #endif

  return result;
}

void tarch::memory::ManualPooledMemoryManager::returnPage(void* page, MemoryLocation location) {
  if (page == nullptr) {
    return;
  }

  tarch::multicore::Lock lock(_semaphore);

  LocationMemory& locationMemory = _memory[location];
  auto          usedPage     = locationMemory.usedPages.find(page);

  if (usedPage == locationMemory.usedPages.end()) {
    logError(
      "returnPage()",
      "pointer " << page << " at location " << location
                 << " has not been allocated through this manager"
    );
    assertion2(false, page, location);
    return;
  }

  const std::size_t size = usedPage->second;
  locationMemory.usedPages.erase(usedPage);
  locationMemory.freePages[size].push_back(page);
  #if defined(MemoryUsageStatistics)
  _usedMemory -= size;
  #endif
}

void* tarch::memory::ManualPooledMemoryManager::allocateRawData(std::size_t size, MemoryLocation location) {
  assertion1(isHost(location), location);
  const std::size_t pageSize = _alignment == 0 ? size : tarch::padSizeToAlignment(size, _alignment);
  void*             result   = grabPage(pageSize, location);
  #if PeanoDebug >= 1
  std::memset(result, 0xFF, pageSize);
  #endif
  return result;
}

void tarch::memory::ManualPooledMemoryManager::free(void* pointer, MemoryLocation location) {
  assertion1(isHost(location), location);
  returnPage(pointer, location);
}

void tarch::memory::ManualPooledMemoryManager::clear() {
  tarch::multicore::Lock lock(_semaphore);

  for (auto& [location, locationMemory] : _memory) {
    for (auto& [size, pages] : locationMemory.freePages) {
      for (void* page : pages) {
        releasePage(page, location);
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
