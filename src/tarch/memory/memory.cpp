// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "tarch/memory/memory.h"

#include "tarch/Assertions.h"
#include "tarch/memory/MemoryManager.h"

std::size_t tarch::padSizeToAlignment(std::size_t size, std::size_t alignment) {
  assertion(size > 0);
  assertion(alignment > 0);
  const std::size_t remainder = size % alignment;
  return remainder == 0 ? size : size + alignment - remainder;
}


void* tarch::internal::allocateRawData(std::size_t size, MemoryLocation location, memory::AllocationMode mode) {
  return memory::MemoryManager::getInstance().allocateRawData(size, location, mode);
}


void tarch::freeMemory(void* data, MemoryLocation location, memory::AllocationMode mode) {
  memory::MemoryManager::getInstance().free(data, location, mode);
}
