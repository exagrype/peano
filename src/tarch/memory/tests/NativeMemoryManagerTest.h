// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/tests/TestCase.h"

namespace tarch {
  namespace memory {
    namespace tests {
      class NativeMemoryManagerTest;
    }
  } // namespace memory
} // namespace tarch

class tarch::memory::tests::NativeMemoryManagerTest: public tarch::tests::TestCase {
  private:
    /**
     * Blocks are aligned as requested, and nothing is booked.
     */
    void testAlignment();

  public:
    NativeMemoryManagerTest();

    virtual ~NativeMemoryManagerTest() {}

    virtual void run() override;

    virtual void setUp() {}
};
