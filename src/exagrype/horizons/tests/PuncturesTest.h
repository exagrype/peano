// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/tests/TestCase.h"


namespace exagrype {
  namespace horizons {
    namespace tests {
      class PuncturesTest;
    } // namespace tests
  }   // namespace horizons
} // namespace exagrype


/**
 * Checks of the puncture tracking, see exagrype/horizons/Punctures.h
 *
 * The regions hold phi = c |x - p|^2 around a puncture p, i.e. the leading
 * order of phi close to a puncture. The parabola fit of locatePuncture() is
 * exact for these data.
 *
 * - The puncture sits on a volume face, where the minimum of phi alone is off
 *   by half a volume.
 * - The window restricts the search to the volumes around a given point.
 * - measurePuncture() accepts a puncture which moves as predicted, takes the
 *   minimum near the prediction if the global minimum jumps, and rejects the
 *   measurement if there are no data near the prediction.
 * - advance() derives the velocity from the last two positions unless asked
 *   to keep it.
 */
class exagrype::horizons::tests::PuncturesTest: public tarch::tests::TestCase {
private:
  void testPunctureOnVolumeFace();
  void testWindow();
  void testJumpsOfThePuncture();
  void testVelocity();

public:
  PuncturesTest();

  virtual void run() override;
};
