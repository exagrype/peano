// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "HorizonSearchTest.h"

#include "exagrype/horizons/HorizonSearch.h"
#include "tarch/tests/TestMacros.h"

#include <array>
#include <cmath>


namespace {
  using ::exagrype::horizons::Patch;
  using ::exagrype::horizons::Point;
  using ::exagrype::horizons::Region;

  constexpr double Tolerance = 1e-12;

  /**
   * Schwarzschild of mass 1 in isotropic coordinates on [-1, 1]^3 as 3 x 3 x 3
   * patches of 8 volumes per axis: gammaTilde = delta, ATilde = 0, trace K =
   * 0 and phi = psi^-2 with psi = 1 + 1/(2r)
   */
  Region makeSchwarzschild() {
    Region       region;
    const double size = 2.0 / 3.0;
    const int    n    = 8;
    const double h    = size / n;
    for (int c = 0; c < 27; c++) {
      const Point offset = {
        -1.0 + (c % 3) * size,
        -1.0 + (c / 3 % 3) * size,
        -1.0 + (c / 9) * size};
      Patch patch{.offset = offset, .size = size, .volumesPerAxis = n};
      for (int k = 0; k < n; k++) {
        for (int j = 0; j < n; j++) {
          for (int i = 0; i < n; i++) {
            const double x   = patch.offset[0] + (i + 0.5) * h;
            const double y   = patch.offset[1] + (j + 0.5) * h;
            const double z   = patch.offset[2] + (k + 0.5) * h;
            const double psi = 1.0 + 0.5 / std::sqrt(x * x + y * y + z * z);
            const std::array<double, 14> fields{
              1.0,
              0.0,
              0.0,
              1.0,
              0.0,
              1.0,
              0.0,
              0.0,
              0.0,
              0.0,
              0.0,
              0.0,
              0.0,
              1.0 / (psi * psi)};
            patch.values
              .insert(patch.values.end(), fields.begin(), fields.end());
          }
        }
      }
      region.patches.push_back(std::move(patch));
    }
    return region;
  }
} // namespace


exagrype::horizons::tests::HorizonSearchTest::HorizonSearchTest():
  TestCase("exagrype::horizons::tests::HorizonSearchTest") {}


void exagrype::horizons::tests::HorizonSearchTest::run() {
  testMethod(testSchwarzschildHorizon);
  testMethod(testRegionWithoutData);
  testMethod(testRoomAroundTheHorizon);
}


void exagrype::horizons::tests::HorizonSearchTest::testSchwarzschildHorizon() {
  const Region region = makeSchwarzschild();
  const BlackHole
    blackHole{.id = "bh0", .position = {0.0, 0.0, 0.0}, .mass = 1.0};
  const SearchOptions options{.lMax = 2};
  PreviousSurfaces    previous;

  const SearchResult first = findHorizon(region, blackHole, options, previous);
  validateWithParams1(first.message.empty(), first.message);
  validateEquals(static_cast<int>(first.horizons.size()), 1);
  const Horizon& horizon = first.horizons[0];
  validate(horizon.found);
  validate(horizon.id == "bh0");
  validateEquals(
    static_cast<int>(first.points + first.skipped),
    27 * 8 * 8 * 8
  );
  validateNumericalEqualsWithEps(horizon.meanRadius, 0.5, 1e-2);
  validateNumericalEqualsWithEps(horizon.irreducibleMass, 1.0, 1e-2);
  validate(previous.contains("bh0"));
  // Without a previous surface, there are four coordinate spheres to try
  validateEquals(horizon.attempts, 4);

  // The second search starts from the first surface, which is converged
  // already
  const SearchResult second = findHorizon(region, blackHole, options, previous);
  validate(second.horizons[0].found);
  validateEquals(second.horizons[0].attempts, 6);
  validateEquals(second.horizons[0].attempt, 0);
  validateNumericalEqualsWithEps(
    second.horizons[0].irreducibleMass,
    horizon.irreducibleMass,
    1e-6
  );
}


void exagrype::horizons::tests::HorizonSearchTest::testRegionWithoutData() {
  PreviousSurfaces previous;
  const BlackHole
    blackHole{.id = "bh0", .position = {0.0, 0.0, 0.0}, .mass = 1.0};

  const SearchResult one = findHorizon(
    Region{},
    blackHole,
    SearchOptions{},
    previous
  );
  validateEquals(static_cast<int>(one.horizons.size()), 1);
  validate(not one.horizons[0].found);
  validate(not one.message.empty());

  const SearchResult several = findHorizons(
    Region{},
    {blackHole, {.id = "bh1", .position = {1.0, 0.0, 0.0}, .mass = 1.0}},
    SearchOptions{},
    false,
    previous
  );
  validate(several.horizons.empty());
  validate(not several.message.empty());
  validate(previous.empty());
}


void exagrype::horizons::tests::HorizonSearchTest::testRoomAroundTheHorizon() {
  Region region;
  region.patches.push_back(
    Patch{.offset = {0.0, 0.0, 0.0}, .size = 1.0, .volumesPerAxis = 1}
  );
  region.patches.push_back(
    Patch{.offset = {1.0, 0.0, 0.0}, .size = 1.0, .volumesPerAxis = 1}
  );

  // Closest edge of the data in y and z, 0.4 away from the centre
  const double margin = dataMargin(region, {0.8, 0.4, 0.5}, 0.2, 0.1);
  validateNumericalEqualsWithEps(margin, 0.1, Tolerance);

  SearchResult found;
  found.horizons.push_back(Horizon{.id = "bh0", .found = true});
  validate(not needsMoreData(found, 0.3, 0.2));
  validate(needsMoreData(found, 0.1, 0.2));

  SearchResult lost;
  lost.horizons.push_back(Horizon{.id = "bh0"});
  lost.message = "Newton step: surface leaves the sampled domain";
  validate(needsMoreData(lost, NAN, 0.2));
  lost.message = "no convergence";
  validate(not needsMoreData(lost, NAN, 0.2));

  Horizon horizon{
    .id        = "bh0",
    .found     = true,
    .centre    = {1.0, 0.5, 0.0},
    .maxRadius = 0.5};
  validateNumericalEqualsWithEps(
    halfWidthFor(horizon, horizon.centre, 0.1, 0.2, 0.3),
    1.25,
    Tolerance
  );
  validateNumericalEqualsWithEps(
    halfWidthFor(horizon, {0.0, 0.0, 0.0}, 0.1, 0.2, 0.3),
    2.25,
    Tolerance
  );
}
