// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/tests/TestCase.h"

namespace toolbox {
  namespace blockstructured {
    namespace tests {
      class CopyTest;
    } // namespace tests
  }   // namespace blockstructured
} // namespace toolbox


/**
 * Test toolbox::blockstructured::copyUnknowns()
 *
 * The routine is used to cut the halo off a patch (load from a checkpoint)
 * and to insert a patch without overlap into the middle of a patch with
 * overlap (optimistic Finite Volumes). Both tests check that exactly the
 * interior is touched, for all dimensions.
 */
class toolbox::blockstructured::tests::CopyTest: public tarch::tests::TestCase {
private:
  void testCutOffHalo();
  void testInsertIntoHalo();

public:
  CopyTest();
  virtual ~CopyTest() = default;

  virtual void run() override;
};
