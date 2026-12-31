// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "tarch/memory/tests/NativeMemoryManagerTest.h"

#include "tarch/memory/NativeMemoryManager.h"

#include <cstdint>


tarch::memory::tests::NativeMemoryManagerTest::NativeMemoryManagerTest():
  TestCase("tarch::memory::NativeMemoryManagerTest") {}


void tarch::memory::tests::NativeMemoryManagerTest::run() { testMethod(testAlignment); }


void tarch::memory::tests::NativeMemoryManagerTest::testAlignment() {
  for (std::size_t alignment : {std::size_t(0), tarch::memory::DefaultAlignment, std::size_t(4096)}) {
    tarch::memory::NativeMemoryManager manager(alignment);

    double* data = manager.allocate<double>(100);
    validate(alignment == 0 or reinterpret_cast<std::uintptr_t>(data) % alignment == 0);
    data[99] = 1.0;
    validateEquals(manager.getAllocatedMemory(), static_cast<std::size_t>(0));
    manager.free(data);
    manager.free(nullptr);
  }
}
