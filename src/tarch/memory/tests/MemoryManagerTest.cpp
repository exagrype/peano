#include "tarch/memory/tests/MemoryManagerTest.h"

#include "tarch/memory/memory.h"
#include "tarch/memory/ManualPooledMemoryManager.h"
#include "tarch/memory/MemoryManager.h"
#include "tarch/memory/PMRMemoryManager.h"

using tarch::memory::AllocationMode;

tarch::memory::tests::MemoryManagerTest::MemoryManagerTest():
  TestCase("tarch::memory::MemoryManagerTest") {}

void tarch::memory::tests::MemoryManagerTest::run() {
  testMethod(testDelegationToHost);
  testMethod(testCentralAllocationRoutines);
  testMethod(testResetMemoryManager);
}

void tarch::memory::tests::MemoryManagerTest::testDelegationToHost() {
  tarch::memory::AbstractMemoryManager& manager
    = tarch::memory::MemoryManager::getInstance();
#if defined(MemoryUsageStatistics)
  const std::size_t usedBefore = manager.getUsedMemory();
#endif

  double* first = manager.allocate<double>(100);
#if defined(MemoryUsageStatistics)
  validate(manager.getUsedMemory() > usedBefore);
#endif
  manager.free(first);
#if defined(MemoryUsageStatistics)
  validateEquals(manager.getUsedMemory(), usedBefore);
#endif

#if !defined(GPUOffloadingSYCL)
  const int host   = tarch::accelerator::Device::HostDevice;
  double*   second = manager.allocate<double>(100, host);
#if defined(MemoryUsageStatistics)
  validate(manager.getUsedMemory() > usedBefore);
#endif
  manager.free(second, host);
#if defined(MemoryUsageStatistics)
  validateEquals(manager.getUsedMemory(), usedBefore);
#endif

  double source      = 42.0;
  double destination = 0.0;
  manager.copyData(&destination, &source, sizeof(double), host, host);
  validateEquals(destination, 42.0);
#endif
}

void tarch::memory::tests::MemoryManagerTest::testCentralAllocationRoutines() {
  tarch::memory::MemoryManager& pool = tarch::memory::MemoryManager::getInstance();
#if defined(MemoryUsageStatistics)
  const std::size_t usedBefore       = pool.getUsedMemory();
#endif

  // Without a mode, the pool is not involved
  double* plain = tarch::allocateMemory<double>(
    123, tarch::MemoryLocation::Heap
  );
#if defined(MemoryUsageStatistics)
  validateEquals(pool.getUsedMemory(), usedBefore);
#endif
  tarch::freeMemory(plain, tarch::MemoryLocation::Heap);

  double* pooled = tarch::allocateMemory<double>(
    123,
    tarch::MemoryLocation::Heap,
    tarch::accelerator::Device::HostDevice,
    AllocationMode::Recycle
  );
#if defined(MemoryUsageStatistics)
  validate(pool.getUsedMemory() > usedBefore);
#endif
  tarch::freeMemory(
    pooled,
    tarch::MemoryLocation::Heap,
    tarch::accelerator::Device::HostDevice,
    AllocationMode::Recycle
  );
#if defined(MemoryUsageStatistics)
  validateEquals(pool.getUsedMemory(), usedBefore);
#endif
}

void tarch::memory::tests::MemoryManagerTest::testResetMemoryManager() {
#if !defined(GPUOffloadingSYCL)
  tarch::memory::MemoryManager& dispatcher = tarch::memory::MemoryManager::getInstance();

  tarch::memory::ManualPooledMemoryManager* manualPool = new tarch::memory::ManualPooledMemoryManager();
  dispatcher.resetMemoryManager(manualPool, tarch::accelerator::Device::HostDevice);

  double* data = dispatcher.allocate<double>(100);
#if defined(MemoryUsageStatistics)
  validate(manualPool->getUsedMemory() > 0);
#endif
  dispatcher.free(data);
#if defined(MemoryUsageStatistics)
  validateEquals(manualPool->getUsedMemory(), 0);
#endif

  // Restore the default, which deletes manualPool
  dispatcher.resetMemoryManager(new tarch::memory::PMRMemoryManager(), tarch::accelerator::Device::HostDevice);
#endif
}
