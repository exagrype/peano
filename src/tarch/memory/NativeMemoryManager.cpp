// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "tarch/memory/NativeMemoryManager.h"

#include "tarch/Assertions.h"

#include <new>


tarch::memory::NativeMemoryManager::NativeMemoryManager(std::size_t alignment):
  _alignment(alignment) {
  assertion1((alignment & (alignment - 1)) == 0, alignment);
}


void* tarch::memory::NativeMemoryManager::allocateRawData(std::size_t size, [[maybe_unused]] MemoryLocation location) {
  assertion1(isHost(location), location);
  assertion(size > 0);
  return _alignment == 0 ? ::operator new[](size) : ::operator new[](size, std::align_val_t(_alignment));
}


void tarch::memory::NativeMemoryManager::free(void* pointer, [[maybe_unused]] MemoryLocation location) {
  assertion1(isHost(location), location);
  if (_alignment == 0) {
    ::operator delete[](pointer);
  } else {
    ::operator delete[](pointer, std::align_val_t(_alignment));
  }
}


void tarch::memory::NativeMemoryManager::clear() {}


std::size_t tarch::memory::NativeMemoryManager::getAllocatedMemory() const { return 0; }


#if defined(MemoryUsageStatistics)
std::size_t tarch::memory::NativeMemoryManager::getUsedMemory() const { return 0; }
#endif


std::string tarch::memory::NativeMemoryManager::toString() const {
  return "(native,alignment=" + std::to_string(_alignment) + ")";
}
