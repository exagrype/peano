// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "PuncturesTest.h"

#include "exagrype/horizons/Punctures.h"
#include "tarch/tests/TestMacros.h"

#include <algorithm>
#include <cmath>
#include <functional>


namespace {
  using ::exagrype::horizons::Patch;
  using ::exagrype::horizons::Point;
  using ::exagrype::horizons::Region;

  constexpr double Tolerance = 1e-12;

  /** Patch [offset, offset + size]^3 whose fields are all phi(x) */
  Patch makePatch(
    const Point&                               offset,
    double                                     size,
    int                                        volumesPerAxis,
    const std::function<double(const Point&)>& phi
  ) {
    Patch
      patch{.offset = offset, .size = size, .volumesPerAxis = volumesPerAxis};
    const double h = patch.volumeSize();
    for (int k = 0; k < volumesPerAxis; k++) {
      for (int j = 0; j < volumesPerAxis; j++) {
        for (int i = 0; i < volumesPerAxis; i++) {
          const Point x = {
            offset[0] + (i + 0.5) * h,
            offset[1] + (j + 0.5) * h,
            offset[2] + (k + 0.5) * h};
          patch.values.insert(
            patch.values.end(),
            ::exahype2::ccz4::ahf::NumberOfCompactFields,
            phi(x)
          );
        }
      }
    }
    return patch;
  }

  /** Leading order of phi around a puncture at p */
  std::function<double(const Point&)> well(const Point& p, double depth = 0.0) {
    return [p, depth](const Point& x) {
      double r2 = 0.0;
      for (int d = 0; d < 3; d++) {
        r2 += (x[d] - p[d]) * (x[d] - p[d]);
      }
      return depth + 4.0 * r2;
    };
  }

  /** [-1, 1]^3 as 2 x 2 x 2 patches of 8 volumes per axis */
  Region makeRegion(const std::function<double(const Point&)>& phi) {
    Region region;
    for (int c = 0; c < 8; c++) {
      region.patches.push_back(makePatch(
        {-1.0 + (c % 2), -1.0 + (c / 2 % 2), -1.0 + (c / 4)},
        1.0,
        8,
        phi
      ));
    }
    return region;
  }
} // namespace


exagrype::horizons::tests::PuncturesTest::PuncturesTest():
  TestCase("exagrype::horizons::tests::PuncturesTest") {}


void exagrype::horizons::tests::PuncturesTest::run() {
  testMethod(testPunctureOnVolumeFace);
  testMethod(testWindow);
  testMethod(testJumpsOfThePuncture);
  testMethod(testVelocity);
}


void exagrype::horizons::tests::PuncturesTest::testPunctureOnVolumeFace() {
  // Volume faces at multiples of 1/8: the puncture lies on a face in y and
  // z, and on a patch face in z
  const Point  puncture = {0.03, -0.25, 0.0};
  const Region region   = makeRegion(well(puncture));
  validateNumericalEqualsWithEps(smallestVolume(region), 0.125, Tolerance);

  const std::optional<Point> found = locatePuncture(region);
  validate(found.has_value());
  for (int d = 0; d < 3; d++) {
    validateNumericalEqualsWithEpsWithParams1(
      (*found)[d],
      puncture[d],
      Tolerance,
      d
    );
  }

  validate(not locatePuncture(Region{}).has_value());
}


void exagrype::horizons::tests::PuncturesTest::testWindow() {
  // The deeper puncture at a, a second one at b
  const Point a = {-0.5, 0.2, 0.1}, b = {0.5, -0.3, 0.6};
  auto        twoWells = [a, b](const Point& x) {
    return std::min(well(a)(x), well(b, 0.1)(x));
  };
  const Region region = makeRegion(twoWells);

  const std::optional<Point> global = locatePuncture(region);
  validate(global.has_value());
  validateNumericalEqualsWithEps((*global)[0], a[0], Tolerance);

  const std::optional<Point> nearB = locatePuncture(region, b, 0.3);
  validate(nearB.has_value());
  for (int d = 0; d < 3; d++) {
    validateNumericalEqualsWithEpsWithParams1((*nearB)[d], b[d], Tolerance, d);
  }

  validate(not locatePuncture(region, {5.0, 5.0, 5.0}, 0.3).has_value());
}


void exagrype::horizons::tests::PuncturesTest::testJumpsOfThePuncture() {
  // The black hole sat at b at t = 1 and moves along x with speed 0.1
  const Point   a = {-0.5, 0.2, 0.1}, b = {0.5, -0.3, 0.6};
  PunctureTrack track{
    .measured = true,
    .time     = 1.0,
    .position = b,
    .velocity = {0.1, 0.0, 0.0}};
  const Point predicted = {0.6, -0.3, 0.6};

  // Moved as predicted
  {
    const PunctureMeasurement m = measurePuncture(
      makeRegion(well(predicted)),
      track,
      2.0,
      1.0
    );
    validate(m.status == PunctureStatus::Accepted);
    validateNumericalEqualsWithEps(m.position[0], 0.6, Tolerance);
  }

  // The deepest minimum jumps to a, but there is a minimum near the prediction
  auto twoWells = [a, predicted](const Point& x) {
    return std::min(well(a)(x), well(predicted, 0.1)(x));
  };
  {
    const PunctureMeasurement m = measurePuncture(
      makeRegion(twoWells),
      track,
      2.0,
      0.5
    );
    validate(m.status == PunctureStatus::NearPrediction);
    validateNumericalEqualsWithEps(m.minimumOfPhi[0], a[0], Tolerance);
    validateNumericalEqualsWithEps(m.predicted[0], predicted[0], Tolerance);
    validateNumericalEqualsWithEps(m.window, 0.5 + 2.0 * 0.125, Tolerance);
    for (int d = 0; d < 3; d++) {
      validateNumericalEqualsWithEpsWithParams1(
        m.position[d],
        predicted[d],
        Tolerance,
        d
      );
    }
  }

  // No check without a speed limit or without a previous measurement
  validate(
    measurePuncture(makeRegion(twoWells), track, 2.0, 0.0).status
    == PunctureStatus::Accepted
  );
  validate(
    measurePuncture(makeRegion(twoWells), PunctureTrack{}, 2.0, 0.5).status
    == PunctureStatus::Accepted
  );

  // No data near the prediction: only the patch around a
  {
    Region region;
    region.patches.push_back(makePatch({-1.0, 0.0, 0.0}, 1.0, 8, well(a)));
    const PunctureMeasurement m = measurePuncture(region, track, 2.0, 0.2);
    validate(m.status == PunctureStatus::Rejected);
  }

  validate(
    measurePuncture(Region{}, track, 2.0, 0.5).status
    == PunctureStatus::NotFound
  );
  validate(toString(PunctureStatus::NearPrediction) == "near-prediction");
}


void exagrype::horizons::tests::PuncturesTest::testVelocity() {
  PunctureTrack track;
  track = advance(track, {1.0, 0.0, 0.0}, 2.0);
  validate(track.measured);
  validateNumericalEqualsWithEps(track.velocity[0], 0.0, Tolerance);

  track = advance(track, {1.5, -1.0, 0.0}, 4.0);
  validateNumericalEqualsWithEps(track.velocity[0], 0.25, Tolerance);
  validateNumericalEqualsWithEps(track.velocity[1], -0.5, Tolerance);
  validateNumericalEqualsWithEps(track.predict(6.0)[0], 2.0, Tolerance);

  // A retry right after the previous measurement keeps the velocity
  track = advance(track, {1.6, -1.0, 0.0}, 4.01, false);
  validateNumericalEqualsWithEps(track.velocity[0], 0.25, Tolerance);
  validateNumericalEqualsWithEps(track.position[0], 1.6, Tolerance);
  validateNumericalEqualsWithEps(track.time, 4.01, Tolerance);
}
