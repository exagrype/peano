// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/tests/TestCase.h"


namespace exagrype {
  namespace horizons {
    namespace tests {
      class HorizonSearchTest;
    } // namespace tests
  }   // namespace horizons
} // namespace exagrype


/**
 * Checks of the coupling to the apparent-horizon finder, see
 * exagrype/horizons/HorizonSearch.h
 *
 * - findHorizon() finds the horizon of Schwarzschild in isotropic coordinates
 *   (r = M/2, irreducible mass M) on a region of patches, and the next search
 *   starts from the surface of the previous one.
 * - Without usable data, the search reports why instead of throwing.
 * - dataMargin(), needsMoreData() and halfWidthFor() give the room which the
 *   box leaves around a horizon, and when the box has to grow.
 */
class exagrype::horizons::tests::HorizonSearchTest:
  public tarch::tests::TestCase {
private:
  void testSchwarzschildHorizon();
  void testRegionWithoutData();
  void testRoomAroundTheHorizon();

public:
  HorizonSearchTest();

  virtual void run() override;
};
