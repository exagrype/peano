#include "tarch/memory/tests/PMRMemoryManagerTest.h"

#include "tarch/memory/PMRMemoryManager.h"
#include "tarch/multicore/multicore.h"

#include <cstdint>
#include <thread>
#include <vector>

using tarch::memory::AllocationMode;

namespace {
  using LocalMemoryManager = tarch::memory::PMRMemoryManager;
} // namespace

tarch::memory::tests::PMRMemoryManagerTest::PMRMemoryManagerTest():
  TestCase("tarch::memory::PMRMemoryManagerTest") {}

void tarch::memory::tests::PMRMemoryManagerTest::run() {
  testMethod(testRecycleBlocks);
  testMethod(testAlignmentAndPadding);
  testMethod(testNativeMode);
#if defined(MemoryUsageStatistics)
  // Releasing the pool is safe only if the manager counts what is in use
  testMethod(testClear);
#endif
  testMethod(testConcurrentUse);
}

void tarch::memory::tests::PMRMemoryManagerTest::testRecycleBlocks() {
  LocalMemoryManager manager;

  manager.free(manager.allocate<double>(1000));
  const std::size_t allocated = manager.getAllocatedMemory();
  validate(allocated >= 1000 * sizeof(double));

  for (int i = 0; i < 100; i++) {
    manager.free(manager.allocate<double>(1000));
  }
  manager.free(nullptr);

  validateEquals(manager.getAllocatedMemory(), allocated);
#if defined(MemoryUsageStatistics)
  validateEquals(manager.getUsedMemory(), static_cast<std::size_t>(0));
#endif
}

void tarch::memory::tests::PMRMemoryManagerTest::testAlignmentAndPadding() {
  LocalMemoryManager manager;

  for (std::size_t size : {1, 100, 4097, 800000, 8000000}) {
    unsigned char* data = manager.allocate<unsigned char>(size);
    validate(reinterpret_cast<std::uintptr_t>(data) % AlignmentOnHeap == 0);
#if defined(MemoryUsageStatistics)
    validate(manager.getUsedMemory() >= size);
    validateEquals(manager.getUsedMemory() % AlignmentOnHeap, 0U);
#endif
#if PeanoDebug >= 1
    validate(data[0] == 0xFF and data[size - 1] == 0xFF);
#endif
    data[0]        = 0;
    data[size - 1] = 0;
    manager.free(data);
#if defined(MemoryUsageStatistics)
    validateEquals(manager.getUsedMemory(), static_cast<std::size_t>(0));
#endif
  }
}

void tarch::memory::tests::PMRMemoryManagerTest::testNativeMode() {
  LocalMemoryManager manager;
  // The pool may hold some bookkeeping of its own from the start
  const std::size_t allocatedBefore = manager.getAllocatedMemory();

  double* data = manager.allocate<double>(100, AllocationMode::Native);
  validate(reinterpret_cast<std::uintptr_t>(data) % AlignmentOnHeap == 0);
  data[99] = 1.0;
#if defined(MemoryUsageStatistics)
  validateEquals(manager.getUsedMemory(), static_cast<std::size_t>(0));
#endif
  validateEquals(manager.getAllocatedMemory(), allocatedBefore);
  manager.free(data, AllocationMode::Native);
  manager.free(nullptr, AllocationMode::Native);
}

void tarch::memory::tests::PMRMemoryManagerTest::testClear() {
  LocalMemoryManager manager;

  double* used = manager.allocate<double>(64);
  manager.free(manager.allocate<double>(64));

  const std::size_t allocated = manager.getAllocatedMemory();
  manager.clear();
  validateEquals(manager.getAllocatedMemory(), allocated);

  used[63] = 1.0;
  manager.free(used);
  manager.clear();
  manager.clear();
  validateEquals(manager.getAllocatedMemory(), static_cast<std::size_t>(0));

  // The pool can be used again
  manager.free(manager.allocate<double>(64));
}

void tarch::memory::tests::PMRMemoryManagerTest::testConcurrentUse() {
  LocalMemoryManager manager;

  constexpr int NumberOfThreads = 4;
  constexpr int NumberOfBlocks  = 500;

  std::vector<std::vector<int*>>
    blocks(NumberOfThreads, std::vector<int*>(NumberOfBlocks));

  auto allocate = [&](int thread) {
    for (int i = 0; i < NumberOfBlocks; i++) {
      blocks[thread][i]    = manager.allocate<int>(16 + (i % 3) * 64);
      blocks[thread][i][0] = thread * NumberOfBlocks + i;
    }
  };

  std::vector<std::thread> threads;
  for (int thread = 0; thread < NumberOfThreads; thread++) {
    threads.emplace_back(allocate, thread);
  }
  for (auto& thread : threads) {
    thread.join();
  }

  // No two threads have been handed the same block
  bool contentIsUnique = true;
  for (int thread = 0; thread < NumberOfThreads; thread++) {
    for (int i = 0; i < NumberOfBlocks; i++) {
      contentIsUnique &= blocks[thread][i][0] == thread * NumberOfBlocks + i;
    }
  }
  validate(contentIsUnique);

  threads.clear();
  for (int thread = 0; thread < NumberOfThreads; thread++) {
    threads.emplace_back([&, thread]() {
      for (int* block : blocks[(thread + 1) % NumberOfThreads]) {
        manager.free(block);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }

#if defined(MemoryUsageStatistics)
  validateEquals(manager.getUsedMemory(), static_cast<std::size_t>(0));
#endif
}
