#include "tarch/memory/tests/ManualPooledMemoryManagerTest.h"

#include "tarch/memory/ManualPooledMemoryManager.h"
#include "tarch/multicore/multicore.h"

#include <cstdint>
#include <thread>
#include <vector>

namespace {
  class CountingMemoryManager: public tarch::memory::ManualPooledMemoryManager {
  private:
    int& _acquiredPages;
    int& _releasedPages;

  protected:
    void* acquirePage(std::size_t size, tarch::MemoryLocation location) override {
      _acquiredPages++;
      return tarch::memory::ManualPooledMemoryManager::acquirePage(size, location);
    }

    void releasePage(void* page, tarch::MemoryLocation location) override {
      _releasedPages++;
      tarch::memory::ManualPooledMemoryManager::releasePage(page, location);
    }

  public:
    using tarch::memory::ManualPooledMemoryManager::grabPage;
    using tarch::memory::ManualPooledMemoryManager::returnPage;

    CountingMemoryManager(int& acquiredPages, int& releasedPages):
      _acquiredPages(acquiredPages),
      _releasedPages(releasedPages) {}

    ~CountingMemoryManager() override { clear(); }
  };
} // namespace

tarch::memory::tests::ManualPooledMemoryManagerTest::ManualPooledMemoryManagerTest():
  TestCase("tarch::memory::ManualPooledMemoryManagerTest") {}

void tarch::memory::tests::ManualPooledMemoryManagerTest::run() {
  testMethod(testRecyclePages);
  testMethod(testAlignmentAndPadding);
  testMethod(testSeparateDevices);
  testMethod(testClearKeepsUsedPages);
  testMethod(testDestructorOfSubclass);
  testMethod(testConcurrentUse);
}

void tarch::memory::tests::ManualPooledMemoryManagerTest::testRecyclePages() {
  int                   acquired = 0;
  int                   released = 0;
  CountingMemoryManager manager(acquired, released);

  double* first = manager.allocate<double>(1000);
  manager.free(first);
  double* second = manager.allocate<double>(1000);

  validate(first == second);
  validateEquals(acquired, 1);
  validateEquals(released, 0);

  double* third = manager.allocate<double>(1000);
  validate(third != second);
  validateEquals(acquired, 2);

  manager.free(second);
  manager.free(third);
  manager.free(nullptr);
#if defined(MemoryUsageStatistics)
  validateEquals(manager.getUsedMemory(), static_cast<std::size_t>(0));
#endif
}

#if defined(AlignmentOnHeap)
void tarch::memory::tests::ManualPooledMemoryManagerTest::testAlignmentAndPadding() {
  int                   acquired = 0;
  int                   released = 0;
  CountingMemoryManager manager(acquired, released);

  void* data = manager.allocateRawData(1);
  validate(reinterpret_cast<std::uintptr_t>(data) % AlignmentOnHeap == 0);
#if defined(MemoryUsageStatistics)
  validateEquals(
    manager.getUsedMemory(),
    static_cast<std::size_t>(AlignmentOnHeap)
  );
#endif
  manager.free(data);

#if PeanoDebug >= 1
  // A recycled page does not hold its old values anymore
  void* poisoned = manager.allocateRawData(1);
  validate(poisoned == data);
  static_cast<unsigned char*>(poisoned)[0] = 0;
  manager.free(poisoned);
  poisoned = manager.allocateRawData(1);
  validate(static_cast<unsigned char*>(poisoned)[0] == 0xFF);
  manager.free(poisoned);
#endif

  // Same size after padding, i.e. the page is recycled
  void* again = manager.allocateRawData(AlignmentOnHeap);
  validate(again == data);
  validateEquals(acquired, 1);
  manager.free(again);
}
#else
void tarch::memory::tests::ManualPooledMemoryManagerTest::testAlignmentAndPadding() {}
#endif

void tarch::memory::tests::ManualPooledMemoryManagerTest::testSeparateDevices() {
  int                   acquired = 0;
  int                   released = 0;
  CountingMemoryManager manager(acquired, released);

  void* onFirstDevice = manager.grabPage(128, 0);
  manager.returnPage(onFirstDevice, 0);
  void* onSecondDevice = manager.grabPage(128, 1);

  validate(onSecondDevice != onFirstDevice);
  validateEquals(acquired, 2);
  manager.returnPage(onSecondDevice, 1);
}

void tarch::memory::tests::ManualPooledMemoryManagerTest::testClearKeepsUsedPages() {
  int                   acquired = 0;
  int                   released = 0;
  CountingMemoryManager manager(acquired, released);

  double* used   = manager.allocate<double>(64);
  double* unused = manager.allocate<double>(64);
  manager.free(unused);

  manager.clear();
  validateEquals(released, 1);
#if defined(MemoryUsageStatistics)
  validateEquals(manager.getAllocatedMemory(), manager.getUsedMemory());
#endif

  used[63] = 1.0;
  manager.free(used);
  manager.clear();
  manager.clear();
  validateEquals(released, 2);
  validateEquals(manager.getAllocatedMemory(), static_cast<std::size_t>(0));
}

void tarch::memory::tests::ManualPooledMemoryManagerTest::testDestructorOfSubclass() {
  int acquired = 0;
  int released = 0;
  {
    CountingMemoryManager manager(acquired, released);
    manager.free(manager.allocate<int>(10));
  }
  validateEquals(acquired, 1);
  validateEquals(released, 1);
}

void tarch::memory::tests::ManualPooledMemoryManagerTest::testConcurrentUse() {
  int                   acquired = 0;
  int                   released = 0;
  CountingMemoryManager manager(acquired, released);

  constexpr int NumberOfThreads = 4;
  constexpr int NumberOfPages   = 500;

  std::vector<std::vector<int*>>
    pages(NumberOfThreads, std::vector<int*>(NumberOfPages));

  auto allocate = [&](int thread) {
    for (int i = 0; i < NumberOfPages; i++) {
      pages[thread][i]    = manager.allocate<int>(16 + (i % 3) * 64);
      pages[thread][i][0] = thread * NumberOfPages + i;
    }
  };

  std::vector<std::thread> threads;
  for (int thread = 0; thread < NumberOfThreads; thread++) {
    threads.emplace_back(allocate, thread);
  }
  for (auto& thread : threads) {
    thread.join();
  }

  // No two threads have been handed the same page
  bool contentIsUnique = true;
  for (int thread = 0; thread < NumberOfThreads; thread++) {
    for (int i = 0; i < NumberOfPages; i++) {
      contentIsUnique &= pages[thread][i][0] == thread * NumberOfPages + i;
    }
  }
  validate(contentIsUnique);

  threads.clear();
  for (int thread = 0; thread < NumberOfThreads; thread++) {
    threads.emplace_back([&, thread]() {
      for (int* page : pages[(thread + 1) % NumberOfThreads]) {
        manager.free(page);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }

#if defined(MemoryUsageStatistics)
  validateEquals(manager.getUsedMemory(), static_cast<std::size_t>(0));
#endif
  validateEquals(acquired, NumberOfThreads * NumberOfPages);
}
