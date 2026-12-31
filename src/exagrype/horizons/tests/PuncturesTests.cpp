// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "../../ahf/test/require-asserts.h"

#include "exagrype/horizons/Punctures.h"
#include "regions.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <random>


namespace exagrype::horizons::tests::punctures {
  namespace {
    constexpr double Tolerance = 1e-12;
    constexpr double NaN       = std::numeric_limits<double>::quiet_NaN();
    constexpr double Infinity  = std::numeric_limits<double>::infinity();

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
    Region makeUnitRegion(const std::function<double(const Point&)>& phi) {
      return makeRegion(phiOnly(phi), {0.0, 0.0, 0.0}, 1.0, 2, 8);
    }

    /** Set phi of the volume which contains x */
    void setPhi(Region& region, const Point& x, double phi) {
      for (Patch& patch : region.patches) {
        const double h = patch.volumeSize();
        int          index[3];
        bool         inside = true;
        for (int d = 0; d < 3; d++) {
          index[d] = static_cast<int>(std::floor((x[d] - patch.offset[d]) / h));
          inside   = inside and index[d] >= 0 and index[d] < patch.volumesPerAxis;
        }
        if (inside) {
          patch.values[phiIndex(patch, index[0], index[1], index[2])] = phi;
          return;
        }
      }
      assert(false);
    }

    void testPunctureOnVolumeFace() {
      // Volume faces at multiples of 1/8: the puncture lies on a face in y and
      // z, and on a patch face in z
      const Point  puncture = {0.03, -0.25, 0.0};
      const Region region   = makeUnitRegion(well(puncture));
      assert(std::abs(smallestVolume(region) - 0.125) < Tolerance);

      const std::optional<Point> found = locatePuncture(region);
      assert(found.has_value());
      for (int d = 0; d < 3; d++) {
        assert(std::abs((*found)[d] - puncture[d]) < Tolerance);
      }

      assert(not locatePuncture(Region{}).has_value());
      assert(smallestVolume(Region{}) == Infinity);
      std::cout << "The parabola through the minimum of phi finds a puncture on "
                   "a volume face"
                << std::endl;
    }

    void testWindow() {
      // The deeper puncture at a, a second one at b
      const Point a = {-0.5, 0.2, 0.1}, b = {0.5, -0.3, 0.6};
      const Region region = makeUnitRegion([a, b](const Point& x) {
        return std::min(well(a)(x), well(b, 0.1)(x));
      });

      const std::optional<Point> global = locatePuncture(region);
      assert(global.has_value());
      assert(std::abs((*global)[0] - a[0]) < Tolerance);

      const std::optional<Point> nearB = locatePuncture(region, b, 0.3);
      assert(nearB.has_value());
      for (int d = 0; d < 3; d++) {
        assert(std::abs((*nearB)[d] - b[d]) < Tolerance);
      }

      assert(not locatePuncture(region, {5.0, 5.0, 5.0}, 0.3).has_value());
      std::cout << "A window around a position picks the puncture there"
                << std::endl;
    }

    /**
     * The minimum of phi within a window is not always a puncture. If the
     * grid does not resolve a light black hole next to a heavy one, the
     * smallest phi in the window around the light puncture lies on the edge
     * towards the heavy one. The light puncture jumped there, the heavy
     * horizon enclosed its excluded point and was rejected, and the two
     * black holes merged into a common horizon which was the heavy horizon
     * only. A window without a puncture has to yield no position.
     */
    void testWindowWithoutPuncture() {
      // A single puncture at a, at distance 1 of b. A window around b holds
      // the slope of its well, whose lowest volume lies on the edge of the
      // window towards a
      const Point  a = {0.5, 0.1, 0.0}, b = {-0.5, 0.1, 0.0};
      const Region region = makeUnitRegion(well(a));
      assert(not locatePuncture(region, b, 0.5).has_value());
      assert(not locatePuncture(region, b, 0.6).has_value());
      // A puncture up to two volumes (0.25) outside the window, which it may
      // have just left, is found
      for (const double window : {0.8, 1.2}) {
        const std::optional<Point> found = locatePuncture(region, b, window);
        assert(found.has_value());
        assert(distance(*found, a) < Tolerance);
      }
      std::cout << "A window without a puncture yields no position" << std::endl;
    }

    /**
     * After testWindowWithoutPuncture(), the search descended only from the
     * smallest phi in the window. If the window around a light puncture
     * reaches the slope of a heavy one, that descent ends at the heavy
     * puncture, outside the window, and the light puncture stopped although
     * its well was still there, as in the evolved binary of mass ratio 4 from
     * t = 1.3. The shallow well at the previous position has to be found.
     */
    void testShallowWellNextToDeepWell() {
      // A light black hole at b, whose well of depth 0.8 is shallower than
      // the slope of the heavy one at a on the edge of the window around b,
      // where phi is 0.49. The heavy one lies 0.8 from b, further than the
      // window plus two volumes.
      const Point  a = {0.5, 0.1, 0.0}, b = {-0.3, 0.1, 0.0};
      const Region region = makeUnitRegion([a, b](const Point& x) {
        return std::min(well(a)(x), well(b, 0.8)(x));
      });
      const std::optional<Point> found = locatePuncture(region, b, 0.45);
      assert(found.has_value());
      assert(distance(*found, b) < Tolerance);
      std::cout << "A window finds a shallow well next to a deep one"
                << std::endl;
    }

    /**
     * The wells of all punctures, also of one on a face between two
     * volumes and patches, whose two volumes have the same phi. The border
     * of the region, where phi is lowest along the slope, adds no minimum,
     * and neither does a non-finite volume.
     */
    void testMinimaOfPhi() {
      const Point a = {0.5, 0.25, 0.0}, b = {-0.4, -0.3, 0.1};
      Region      region = makeUnitRegion([a, b](const Point& x) {
        return std::min(well(a)(x), well(b, 0.3)(x));
      });
      setPhi(region, {0.9, -0.9, -0.9}, NaN);
      const std::vector<MinimumOfPhi> minima = minimaOfPhi(region);
      assert(minima.size() == 2);
      assert(distance(minima[0].position, a) < Tolerance);
      assert(distance(minima[1].position, b) < Tolerance);
      assert(minima[0].phi < minima[1].phi);

      assert(minimaOfPhi(Region{}).empty());
      assert(minimaOfPhi(makeUnitRegion([](const Point& x) {
               return x[0];
             })).empty());
      std::cout << "The local minima of phi are the wells of the punctures"
                << std::endl;
    }

    void testJumpsOfThePuncture() {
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
          makeUnitRegion(well(predicted)),
          track,
          2.0,
          1.0
        );
        assert(m.status == PunctureStatus::Accepted);
        assert(std::abs(m.position[0] - 0.6) < Tolerance);
      }

      // The deepest minimum jumps to a, but there is a minimum near the
      // prediction
      const auto twoWells = [a, predicted](const Point& x) {
        return std::min(well(a)(x), well(predicted, 0.1)(x));
      };
      {
        const PunctureMeasurement m = measurePuncture(
          makeUnitRegion(twoWells),
          track,
          2.0,
          0.5
        );
        assert(m.status == PunctureStatus::NearPrediction);
        assert(std::abs(m.minimumOfPhi[0] - a[0]) < Tolerance);
        assert(std::abs(m.predicted[0] - predicted[0]) < Tolerance);
        assert(std::abs(m.window - (0.5 + 2.0 * 0.125)) < Tolerance);
        for (int d = 0; d < 3; d++) {
          assert(std::abs(m.position[d] - predicted[d]) < Tolerance);
        }
      }

      // No check without a speed limit or without a previous measurement
      assert(
        measurePuncture(makeUnitRegion(twoWells), track, 2.0, 0.0).status
        == PunctureStatus::Accepted
      );
      assert(
        measurePuncture(makeUnitRegion(twoWells), PunctureTrack{}, 2.0, 0.5)
          .status
        == PunctureStatus::Accepted
      );

      // No data near the prediction: only the patch around a
      {
        Region region;
        region.patches.push_back(
          makePatch({-1.0, 0.0, 0.0}, 1.0, 8, phiOnly(well(a)))
        );
        const PunctureMeasurement m = measurePuncture(region, track, 2.0, 0.2);
        assert(m.status == PunctureStatus::Rejected);
      }

      assert(
        measurePuncture(Region{}, track, 2.0, 0.5).status
        == PunctureStatus::NotFound
      );
      assert(toString(PunctureStatus::NearPrediction) == "near-prediction");
      std::cout << "A puncture which jumps further than the black hole can move "
                   "is looked for near the prediction"
                << std::endl;
    }

    void testVelocity() {
      PunctureTrack track;
      track = advance(track, {1.0, 0.0, 0.0}, 2.0);
      assert(track.measured);
      assert(std::abs(track.velocity[0]) < Tolerance);

      track = advance(track, {1.5, -1.0, 0.0}, 4.0);
      assert(std::abs(track.velocity[0] - 0.25) < Tolerance);
      assert(std::abs(track.velocity[1] + 0.5) < Tolerance);
      assert(std::abs(track.predict(6.0)[0] - 2.0) < Tolerance);

      // A retry right after the previous measurement keeps the velocity
      track = advance(track, {1.6, -1.0, 0.0}, 4.01, false);
      assert(std::abs(track.velocity[0] - 0.25) < Tolerance);
      assert(std::abs(track.position[0] - 1.6) < Tolerance);
      assert(std::abs(track.time - 4.01) < Tolerance);
      std::cout << "The velocity is the difference quotient of the last two "
                   "measurements"
                << std::endl;
    }

    /**
     * Review issue 8: a non-finite phi next to the minimum made the curvature
     * of the parabola NaN, curvature <= 0 is false for NaN and std::clamp
     * passes NaN through, so the puncture position became NaN.
     */
    void testNonFiniteNeighbours() {
      const Point puncture = {0.03, -0.2, 0.31};
      for (const double bad : {NaN, Infinity, -Infinity}) {
        Region region = makeUnitRegion(well(puncture));
        // The volume with the minimum has its centre at (0.0625, -0.1875,
        // 0.3125); its neighbours along x
        setPhi(region, {0.0625 - 0.125, -0.1875, 0.3125}, bad);
        setPhi(region, {0.0625 + 0.125, -0.1875, 0.3125}, bad);

        const std::optional<Point> found = locatePuncture(region);
        assert(found.has_value());
        assert(isFinite(*found));
        // x keeps the centre of the volume, y and z are exact
        assert(std::abs((*found)[0] - 0.0625) < Tolerance);
        assert(std::abs((*found)[1] - puncture[1]) < Tolerance);
        assert(std::abs((*found)[2] - puncture[2]) < Tolerance);
      }

      // The minimum itself not finite: it does not take part
      {
        Region region = makeUnitRegion(well(puncture));
        setPhi(region, {0.0625, -0.1875, 0.3125}, -Infinity);
        const std::optional<Point> found = locatePuncture(region);
        assert(found.has_value() and isFinite(*found));
        assert(distance(*found, puncture) < 0.25);
      }

      // No finite phi at all
      {
        const Region region = makeUnitRegion([](const Point&) { return NaN; });
        assert(not locatePuncture(region).has_value());
        PunctureTrack track{.measured = true, .time = 0.0};
        assert(
          measurePuncture(region, track, 1.0, 1.0).status
          == PunctureStatus::NotFound
        );
      }
      std::cout << "A non-finite phi next to the minimum leaves the puncture "
                   "finite"
                << std::endl;
    }

    /**
     * With follow, a NaN puncture moved the box to NaN. Every comparison with
     * NaN is false, so the box overlapped every cell and the next collection
     * gathered the whole mesh.
     */
    void testBoxOverlaps() {
      const Point h = {0.1, 0.1, 0.1};
      assert(boxOverlaps({0.0, 0.0, 0.0}, 1.0, {0.5, 0.5, 0.5}, h));
      assert(boxOverlaps({0.0, 0.0, 0.0}, 1.0, {1.04, 0.0, 0.0}, h));
      assert(not boxOverlaps({0.0, 0.0, 0.0}, 1.0, {1.06, 0.0, 0.0}, h));
      assert(not boxOverlaps({0.0, 0.0, 0.0}, 1.0, {0.0, -1.06, 0.0}, h));
      assert(not boxOverlaps({NaN, 0.0, 0.0}, 1.0, {0.0, 0.0, 0.0}, h));
      assert(not boxOverlaps({0.0, 0.0, Infinity}, 1.0, {0.0, 0.0, 0.0}, h));
      assert(not boxOverlaps({0.0, 0.0, 0.0}, NaN, {0.0, 0.0, 0.0}, h));
      assert(not boxOverlaps({0.0, 0.0, 0.0}, Infinity, {0.0, 0.0, 0.0}, h));
      assert(not boxOverlaps({0.0, 0.0, 0.0}, 0.0, {0.0, 0.0, 0.0}, h));
      assert(not boxOverlaps({0.0, 0.0, 0.0}, -1.0, {0.0, 0.0, 0.0}, h));
      std::cout << "A box which is not finite overlaps no cell" << std::endl;
    }

    /**
     * Many random punctures, with random non-finite volumes anywhere in the
     * region: the position is always finite and inside the region, and as
     * exact as without them unless a non-finite volume touches the minimum.
     */
    void testRandomPunctures() {
      std::mt19937                           random(20261207);
      std::uniform_real_distribution<double> coordinate(-0.85, 0.85);
      std::uniform_int_distribution<int>     holes(0, 12);
      const double                           bad[] = {NaN, Infinity, -Infinity};
      const int                              n     = iterations(300);
      int                                    exact = 0;
      for (int iteration = 0; iteration < n; iteration++) {
        const Point puncture = {
          coordinate(random),
          coordinate(random),
          coordinate(random)};
        Region     region = makeUnitRegion(well(puncture));
        const int  k      = holes(random);
        bool       near   = false;
        for (int hole = 0; hole < k; hole++) {
          const Point x = {coordinate(random), coordinate(random), coordinate(random)};
          setPhi(region, x, bad[hole % 3]);
          near = near or distance(x, puncture) < 2.0 * 0.125 * std::sqrt(3.0);
        }
        const std::optional<Point> found = locatePuncture(region);
        assert(found.has_value());
        assert(isFinite(*found));
        for (int d = 0; d < 3; d++) {
          assert((*found)[d] >= -1.0 and (*found)[d] <= 1.0);
        }
        // Within the volume of the minimum in any case
        assert(distance(*found, puncture) < 0.125 * std::sqrt(3.0));
        if (not near) {
          assert(distance(*found, puncture) < 1e-9);
          exact++;
        }

        // A track through these positions stays finite as well
        PunctureTrack track{.measured = true, .time = 0.0, .position = puncture};
        const PunctureMeasurement m = measurePuncture(region, track, 1.0, 0.5);
        assert(m.status != PunctureStatus::NotFound);
        assert(isFinite(m.position) and isFinite(m.predicted));
        track = advance(track, m.position, 1.0);
        assert(isFinite(track.velocity) and isFinite(track.predict(2.0)));
      }
      assert(exact > n / 4);
      std::cout << n << " random punctures with non-finite volumes: always "
                << "finite, " << exact << " exact" << std::endl;
    }
  } // namespace
} // namespace exagrype::horizons::tests::punctures


int main() {
  using namespace exagrype::horizons::tests::punctures;
  std::cout << "Puncture tracking tests begin..." << std::endl;
  testPunctureOnVolumeFace();
  testWindow();
  testWindowWithoutPuncture();
  testShallowWellNextToDeepWell();
  testMinimaOfPhi();
  testJumpsOfThePuncture();
  testVelocity();
  testNonFiniteNeighbours();
  testBoxOverlaps();
  testRandomPunctures();
  std::cout << "All puncture tracking tests completed." << std::endl;
  return 0;
}
