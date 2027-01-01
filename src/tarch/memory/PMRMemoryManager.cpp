// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "tarch/memory/PMRMemoryManager.h"

#include "tarch/memory/memory.h"
#include "tarch/Assertions.h"

#include <algorithm>
#include <cstring>
#include <new>
#include <sstream>

tarch::logging::Log tarch::memory::PMRMemoryManager::_log(
  "tarch::memory::PMRMemoryManager"
);

std::size_t tarch::memory::PMRMemoryManager::CountingResource::getAllocatedBytes(
) const {
  return _allocatedBytes;
}

void* tarch::memory::PMRMemoryManager::CountingResource::do_allocate(
  std::size_t bytes, std::size_t alignment
) {
  void* result = std::pmr::new_delete_resource()->allocate(bytes, alignment);
  _allocatedBytes += bytes;
  return result;
}

void tarch::memory::PMRMemoryManager::CountingResource::do_deallocate(
  void* pointer, std::size_t bytes, std::size_t alignment
) {
  std::pmr::new_delete_resource()->deallocate(pointer, bytes, alignment);
  _allocatedBytes -= bytes;
}

bool tarch::memory::PMRMemoryManager::CountingResource::do_is_equal(
  const std::pmr::memory_resource& other
) const noexcept {
  return this == &other;
}

tarch::memory::PMRMemoryManager::PMRMemoryManager(std::size_t alignment):
  _alignment(std::max(alignment, sizeof(Header))) {
  assertion1((_alignment & (_alignment - 1)) == 0, alignment);
}


void* tarch::memory::PMRMemoryManager::allocateRawData(std::size_t size, [[maybe_unused]] MemoryLocation location) {
  assertion1(isHost(location), location);
  assertion(size > 0);

  const std::size_t paddedSize = tarch::padSizeToAlignment(
    size, _alignment
  );
  char* block = static_cast<char*>(
    _pool.allocate(paddedSize + _alignment, _alignment)
  );
  *reinterpret_cast<Header*>(block) = Header{Marker, paddedSize};

  #if defined(MemoryUsageStatistics)
  const std::size_t used    = _usedMemory += paddedSize;
  std::size_t       maxUsed = _maxUsedMemory;
  while (used > maxUsed
         and not _maxUsedMemory.compare_exchange_weak(maxUsed, used)) {
  }
  #endif

  void* result = block + _alignment;
  #if PeanoDebug >= 1
  std::memset(result, 0xFF, paddedSize);
  #endif
  return result;
}

void tarch::memory::PMRMemoryManager::free(void* pointer, [[maybe_unused]] MemoryLocation location) {
  assertion1(isHost(location), location);
  if (pointer == nullptr) {
    return;
  }

  char*   block  = static_cast<char*>(pointer) - _alignment;
  Header* header = reinterpret_cast<Header*>(block);
  if (header->marker != Marker) {
    logError(
      "free()",
      "pointer " << pointer
                 << " has not been allocated through this manager or has been "
                    "freed before"
    );
    assertion1(false, pointer);
    return;
  }

  const std::size_t size = header->size;
  header->marker         = 0;
  #if defined(MemoryUsageStatistics)
  _usedMemory -= size;
  #endif
  _pool.deallocate(block, size + _alignment, _alignment);
}

void tarch::memory::PMRMemoryManager::clear() {
  #if defined(MemoryUsageStatistics)
  if (_usedMemory == 0) {
    _pool.release();
  }
  #endif
}

std::size_t tarch::memory::PMRMemoryManager::getAllocatedMemory() const {
  return _upstream.getAllocatedBytes();
}

#if defined(MemoryUsageStatistics)
std::size_t tarch::memory::PMRMemoryManager::getUsedMemory() const {
  return _usedMemory;
}
#endif

std::string tarch::memory::PMRMemoryManager::toString() const {
  std::ostringstream message;
  message << "(allocated=" << getAllocatedMemory();
  #if defined(MemoryUsageStatistics)
  message << ",used=" << _usedMemory << ",max-used=" << _maxUsedMemory;
  #endif
  message << ")";
  return message.str();
}
