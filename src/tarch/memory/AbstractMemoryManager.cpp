// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "tarch/memory/AbstractMemoryManager.h"

#include "tarch/Assertions.h"

#include <cstring>


bool tarch::memory::AbstractMemoryManager::isHost(MemoryLocation location) {
  return location == tarch::accelerator::Device::HostDevice;
}


void tarch::memory::AbstractMemoryManager::copyData(
  void*          destination,
  void*          source,
  std::size_t    length,
  [[maybe_unused]] MemoryLocation destinationLocation,
  [[maybe_unused]] MemoryLocation sourceLocation
) {
  assertion2(isHost(destinationLocation) and isHost(sourceLocation), destinationLocation, sourceLocation);
  std::memcpy(destination, source, length);
}
