// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/tests/TestCase.h"

namespace tarch {
  namespace memory {
    namespace tests {
      class ManualPooledMemoryManagerTest;
    }
  } // namespace memory
} // namespace tarch

/**
 * Tests the tarch::memory::ManualPooledMemoryManager. The tests work with a subclass of
 * their own, such that they can observe the pages. The subclass counts how many pages it
 * acquires and releases.
 */
class tarch::memory::tests::ManualPooledMemoryManagerTest: public tarch::tests::TestCase {
  private:
    /**
     * A page which has been freed serves the next request of its size.
     */
    void testRecyclePages();

    /**
     * Pages are aligned, and requests whose sizes agree after padding share
     * pages. In debug builds, a recycled page does not hold its old values.
     */
    void testAlignmentAndPadding();

    /**
     * A page of one device never serves a request for another one.
     */
    void testSeparateDevices();

    /**
     * With AllocationMode::Native, each request reaches the system and the
     * manager books nothing.
     */
    void testNativeMode();

    /**
     * clear() releases free pages only, and it can be called repeatedly.
     */
    void testClearKeepsUsedPages();

    /**
     * The pages of a subclass are released through the subclass.
     */
    void testDestructorOfSubclass();

    /**
     * One thread allocates, another one frees. This is the pattern of cell and
     * face data in Peano's task-based traversals.
     */
    void testConcurrentUse();

  public:
    ManualPooledMemoryManagerTest();

    virtual ~ManualPooledMemoryManagerTest() {}

    virtual void run() override;

    virtual void setUp() {}
};
