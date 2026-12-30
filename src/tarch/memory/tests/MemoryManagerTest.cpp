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
  tarch::memory::MemoryManager& manager = tarch::memory::MemoryManager::getInstance();
  const int                     host    = tarch::accelerator::Device::HostDevice;
#if defined(MemoryUsageStatistics)
  const std::size_t usedBefore = manager.getUsedMemory();
#endif

  double* pooled = manager.allocate<double>(100, host, AllocationMode::Recycle);
#if defined(MemoryUsageStatistics)
  validate(manager.getUsedMemory() > usedBefore);
#endif
  manager.free(pooled, host, AllocationMode::Recycle);
#if defined(MemoryUsageStatistics)
  validateEquals(manager.getUsedMemory(), usedBefore);
#endif

  // Native blocks are not booked
  double* native = manager.allocate<double>(100, host, AllocationMode::Native);
#if defined(MemoryUsageStatistics)
  validateEquals(manager.getUsedMemory(), usedBefore);
#endif
  manager.free(native, host, AllocationMode::Native);

  double source      = 42.0;
  double destination = 0.0;
  manager.copyData(&destination, &source, sizeof(double), host, host);
  validateEquals(destination, 42.0);
}

void tarch::memory::tests::MemoryManagerTest::testCentralAllocationRoutines() {
#if defined(MemoryUsageStatistics)
  tarch::memory::MemoryManager& pool       = tarch::memory::MemoryManager::getInstance();
  const std::size_t             usedBefore = pool.getUsedMemory();
#endif

  // Without a mode, the data comes from the pool
  double* pooled = tarch::allocateMemory<double>(123);
#if defined(MemoryUsageStatistics)
  validate(pool.getUsedMemory() > usedBefore);
#endif
  tarch::freeMemory(pooled);
#if defined(MemoryUsageStatistics)
  validateEquals(pool.getUsedMemory(), usedBefore);
#endif

  double* native = tarch::allocateMemory<double>(123, tarch::accelerator::Device::HostDevice, AllocationMode::Native);
#if defined(MemoryUsageStatistics)
  validateEquals(pool.getUsedMemory(), usedBefore);
#endif
  tarch::freeMemory(native, tarch::accelerator::Device::HostDevice, AllocationMode::Native);
}

void tarch::memory::tests::MemoryManagerTest::testResetMemoryManager() {
  tarch::memory::MemoryManager& dispatcher = tarch::memory::MemoryManager::getInstance();
  const int                     host       = tarch::accelerator::Device::HostDevice;

  tarch::memory::ManualPooledMemoryManager* manualPool = new tarch::memory::ManualPooledMemoryManager();
  dispatcher.resetMemoryManager(manualPool, host, AllocationMode::Recycle);

  double* data = dispatcher.allocate<double>(100, host, AllocationMode::Recycle);
#if defined(MemoryUsageStatistics)
  validate(manualPool->getUsedMemory() > 0);
#endif
  dispatcher.free(data, host, AllocationMode::Recycle);
#if defined(MemoryUsageStatistics)
  validateEquals(manualPool->getUsedMemory(), 0);
#endif

  // Restore the default, which deletes manualPool
#if defined(UseManualPooledMemoryManagerForHost)
  tarch::memory::AbstractMemoryManager* defaultPool = new tarch::memory::ManualPooledMemoryManager();
#else
  tarch::memory::AbstractMemoryManager* defaultPool = new tarch::memory::PMRMemoryManager();
#endif
  dispatcher.resetMemoryManager(defaultPool, host, AllocationMode::Recycle);
}
