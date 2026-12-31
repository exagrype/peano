// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/tests/TestCase.h"

namespace tarch {
  namespace memory {
    namespace tests {
      class PMRMemoryManagerTest;
    }
  } // namespace memory
} // namespace tarch

/**
 * Tests the tarch::memory::PMRMemoryManager. The tests work with instances of
 * their own instead of the singleton, such that they neither depend on nor
 * affect other users of the manager. They do not rely on which block the
 * standard library's pool hands out next.
 */
class tarch::memory::tests::PMRMemoryManagerTest: public tarch::tests::TestCase {
  private:
    /**
     * Freed blocks serve later requests, i.e. the pool does not grow.
     */
    void testRecycleBlocks();

    /**
     * Blocks are aligned, and the manager books the padded size.
     */
    void testAlignmentAndPadding();

    /**
     * With AllocationMode::Native, the manager books nothing.
     */
    void testNativeMode();

    /**
     * clear() releases the pool only once no block is in use.
     */
    void testClear();

    /**
     * One thread allocates, another one frees. This is the pattern of cell and
     * face data in Peano's task-based traversals.
     */
    void testConcurrentUse();

  public:
    PMRMemoryManagerTest();

    virtual ~PMRMemoryManagerTest() {}

    virtual void run() override;

    virtual void setUp() {}
};
