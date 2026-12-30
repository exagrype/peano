// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/tests/TestCase.h"

namespace tarch {
  namespace memory {
    namespace tests {
      class MemoryManagerTest;
    }
  } // namespace memory
} // namespace tarch

/**
 * Tests that tarch::memory::MemoryManager delegates. The devices are only
 * tested with GPU offloading.
 */
class tarch::memory::tests::MemoryManagerTest: public tarch::tests::TestCase {
  private:
    /**
     * Requests for the host, with and without the host as device, are served
     * by the host manager which the singleton owns.
     */
    void testDelegationToHost();

    /**
     * tarch::allocateMemory() uses the pool with AllocationMode::Recycle only.
     */
    void testCentralAllocationRoutines();

    /**
     * Make a ManualPooledMemoryManager the host manager, and restore the default.
     */
    void testResetMemoryManager();

  public:
    MemoryManagerTest();

    virtual ~MemoryManagerTest() {}

    virtual void run() override;

    virtual void setUp() {}
};
