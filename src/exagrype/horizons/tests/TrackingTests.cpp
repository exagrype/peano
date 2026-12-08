// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "../../ahf/test/require-asserts.h"

#include "exagrype/horizons/HorizonSearch.h"
#include "regions.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>


/**
 * Sequences of collections, as HorizonTracker runs them, without MPI: track
 * the punctures, merge them, search and size the box with the functions the
 * tracker calls. Every collection checks what must hold whatever the data:
 * finite punctures, merges only of close punctures, no horizon above the
 * mass of the spacetime, no rejected surface as starting point, a common
 * horizon which once found is followed without jumping to another surface,
 * and a box which holds what it found.
 *
 * The searches interpolate within the default support of 2.5 volumes. A
 * simulation with several black holes uses 3.6 (CollectRegion), which costs
 * three times as much and decides nothing differently here. Each test is a
 * ctest of its own: horizons-tracking-tests runs the tests named on its
 * command line, or all of them.
 */
namespace exagrype::horizons::tests::tracking {
  namespace {
    constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

    /** HorizonTracker::collectSeveralBlackHoles() without MPI and output */
    struct Tracker {
      std::vector<Point>            positions;
      std::vector<double>           masses;
      std::vector<std::vector<int>> groups;
      PreviousSurfaces              previous;
      SearchOptions                 options;
      bool                          tryCommonAlways = true;
      bool                          search          = true;

      struct Collection {
        bool                   skipped = false;
        std::vector<BlackHole> blackHoles;
        SearchResult           result;
        double                 volume = NaN;
        double                 wanted = NaN;
      };

      Tracker(const std::vector<Puncture>& punctures, const SearchOptions& options_):
        options(options_) {
        for (const Puncture& p : punctures) {
          positions.push_back(p.position);
          masses.push_back(p.mass);
          groups.push_back({static_cast<int>(groups.size())});
        }
      }

      Collection collect(const Region& region, const Point& box, double halfWidth) {
        Collection collection;
        if (not usableRegion(region)) {
          collection.skipped = true;
          return collection;
        }
        collection.volume = smallestVolume(region);
        positions         = trackPunctures(region, positions);
        mergeCloseGroups(groups, positions, collection.volume);
        collection.blackHoles = blackHolesOfGroups(groups, positions, masses);
        if (search) {
          collection.result = findHorizons(
            region,
            collection.blackHoles,
            options,
            tryCommonAlways,
            previous
          );
        }
        collection.wanted = requestedHalfWidth(
          collection.result.horizons,
          collection.blackHoles,
          box,
          halfWidth,
          options.supportInVolumes * collection.volume,
          0.0,
          0.0
        );
        return collection;
      }
    };

    double totalMass(const std::vector<Puncture>& punctures) {
      double result = 0.0;
      for (const Puncture& p : punctures) {
        result += p.mass;
      }
      return result;
    }

    /** What holds after every collection of a Brill-Lindquist binary */
    void checkCollection(
      const Tracker&                    tracker,
      const Tracker::Collection&        collection,
      const std::vector<Puncture>&      truth,
      const Region&                     region,
      const Point&                      box,
      std::optional<double>&            commonMass
    ) {
      assert(not collection.skipped);
      const double h = collection.volume;
      for (const Point& p : tracker.positions) {
        assert(isFinite(p));
      }
      // Separate groups only while the punctures are apart, one group once
      // they came closer than two volumes
      if (tracker.groups.size() == 2) {
        for (std::size_t i = 0; i < truth.size(); i++) {
          assert(distance(tracker.positions[i], truth[i].position) < h);
        }
      }
      if (distance(truth[0].position, truth[1].position) < 1.5 * h) {
        assert(tracker.groups.size() == 1);
      }
      if (distance(truth[0].position, truth[1].position) > 2.5 * h) {
        assert(tracker.groups.size() == 2);
      }

      const std::string commonId = "common[bh0+bh1]";
      bool              followed = false;
      for (const Horizon& horizon : collection.result.horizons) {
        // Only found horizons are starting points, with their own surface
        if (horizon.found) {
          assert(tracker.previous.contains(horizon.id));
          assert(std::abs(tracker.previous.at(horizon.id).area - horizon.area) < 1e-12 * horizon.area);
          assert(horizon.irreducibleMass > 0.0);
          // Penrose: the outermost horizon of Brill-Lindquist data has at
          // most the ADM mass, the sum of the bare masses. An individual
          // horizon close to the other puncture can have a larger area.
          if (horizon.common or horizon.id.starts_with("common[")) {
            assert(horizon.irreducibleMass < 1.01 * totalMass(truth));
          } else {
            // An individual surface stays away from the other puncture
            const Point& other = truth[horizon.id == "bh0" ? 1 : 0].position;
            const double towards = ::exahype2::ccz4::ahf::SurfaceRadiusTowards(
              tracker.previous.at(horizon.id),
              {other[0], other[1], other[2]}
            );
            assert(towards < 2.0 / 3.0 * distance(horizon.centre, other));
          }
          // The box asked for holds it
          assert(collection.wanted >= halfWidthFor(horizon, box, tracker.options.supportInVolumes * h, 0.0, 0.0) - 1e-12);
          assert(horizonDataMargin(region, horizon, 0.0) > -1e-12);
        }
        if (horizon.validation == "rejected") {
          assert(not horizon.found);
        }
        if (horizon.id == commonId and horizon.found) {
          followed = true;
          // No jump to another surface, e.g. an inner one
          if (commonMass.has_value()) {
            assert(std::abs(horizon.irreducibleMass - *commonMass) < 0.03 * totalMass(truth));
          }
          commonMass = horizon.irreducibleMass;
        }
      }
      // A common horizon, once found, is followed: as common horizon of the
      // binary or as horizon of the merged black hole, which has its id
      if (commonMass.has_value()) {
        assert(followed);
      }
      assert(std::isfinite(collection.wanted) and collection.wanted > 0.0);
    }

    /**
     * Head-on Brill-Lindquist binaries of equal mass, closer and closer until
     * the punctures merge. Before the common horizon exists, the finder looks
     * for it anyway (common always), and a surface it rejects must not become
     * a starting point. Once it exists, it is followed through the merger.
     */
    void testHeadOnSequence() {
      const SearchOptions options{.lMax = 4};
      const Point         box       = {0.0, 0.0, 0.0};
      const double        halfWidth = 1.2;
      Tracker             tracker({{{0.45, 0.0, 0.0}, 0.5}, {{-0.45, 0.0, 0.0}, 0.5}}, options);
      std::optional<double> commonMass;
      int                   commons = 0;
      for (const double separation : {0.9, 0.6, 0.36, 0.1, 0.04}) {
        const std::vector<Puncture> truth{
          {{0.5 * separation + 0.01, 0.003, 0.0}, 0.5},
          {{-0.5 * separation + 0.01, 0.003, 0.0}, 0.5}};
        const Region region = makeRegion(brillLindquist(truth), box, halfWidth, 3, 10);
        const Tracker::Collection collection = tracker.collect(region, box, halfWidth);
        checkCollection(tracker, collection, truth, region, box, commonMass);
        commons += commonMass.has_value() ? 1 : 0;
        std::cout << "  separation " << separation << ": " << tracker.groups.size()
                  << " black hole(s), common M_irr "
                  << (commonMass.has_value() ? *commonMass : NaN) << std::endl;
      }
      assert(tracker.groups.size() == 1);
      assert(commons >= 3);
      std::cout << "A head-on binary is followed through the merger" << std::endl;
    }

    /**
     * Collections whose region is empty, off the mesh, not finite or full of
     * holes, mixed with good ones at random: the punctures stay finite, and
     * only real data merge them
     */
    void testDegenerateCollections() {
      std::mt19937                           random(7122026);
      std::uniform_real_distribution<double> uniform(0.0, 1.0);
      const int                              n = iterations(200);
      int                                    skipped = 0, merged = 0;
      for (int iteration = 0; iteration < n; iteration++) {
        const double separation = 0.7 + 0.5 * uniform(random);
        const Point  direction  = {uniform(random) - 0.5, uniform(random) - 0.5, uniform(random) - 0.5};
        const double length     = distance(direction, {0.0, 0.0, 0.0});
        std::vector<Puncture> truth(2);
        for (int d = 0; d < 3; d++) {
          truth[0].position[d] = 0.5 * separation * direction[d] / length;
          truth[1].position[d] = -truth[0].position[d];
        }
        truth[0].mass = 0.2 + 0.4 * uniform(random);
        truth[1].mass = 0.2 + 0.4 * uniform(random);

        Tracker tracker(truth, {});
        tracker.search = false;
        for (int step = 0; step < 6; step++) {
          Region region;
          switch (static_cast<int>(6.0 * uniform(random))) {
          case 0:  // the box missed the mesh
            break;
          case 1:  // patches without volumes
            region.patches.push_back(Patch{.offset = {0.0, 0.0, 0.0}, .size = 1.0, .volumesPerAxis = 0});
            break;
          case 2:  // data far away from the punctures
            region = makeRegion(brillLindquist(truth), {5.0, 5.0, 5.0}, 0.5, 2, 4);
            break;
          case 3:  // no finite phi
            region = makeRegion(phiOnly([](const Point&) { return NaN; }), {0.0, 0.0, 0.0}, 1.0, 2, 8);
            break;
          default:  // the binary, with holes
            region = makeRegion(brillLindquist(truth), {0.0, 0.0, 0.0}, 1.0, 2, 8);
            for (Patch& patch : region.patches) {
              for (double& value : patch.values) {
                if (uniform(random) < 0.02) {
                  value = NaN;
                }
              }
            }
          }
          const std::size_t         before     = tracker.groups.size();
          const Tracker::Collection collection = tracker.collect(region, {0.0, 0.0, 0.0}, 1.0);
          skipped += collection.skipped ? 1 : 0;
          for (const Point& p : tracker.positions) {
            assert(isFinite(p));
          }
          if (tracker.groups.size() < before) {
            merged++;
            // Only data with volumes of finite size merge, and only
            // punctures closer than two of them
            assert(not collection.skipped);
            assert(distance(tracker.positions[0], tracker.positions[1]) < 2.0 * collection.volume);
          }
          // The box which follows the black holes is finite
          for (const BlackHole& blackHole : collection.blackHoles) {
            assert(isFinite(blackHole.position));
            assert(boxOverlaps(blackHole.position, 1.0, blackHole.position, {0.1, 0.1, 0.1}));
          }
        }
        // These punctures are at least 0.7 apart, far more than two volumes plus the error of holes next to them
        assert(tracker.groups.size() == 2);
      }
      assert(skipped > 0);
      assert(merged == 0);
      std::cout << n << " runs of six collections with empty, far, non-finite and "
                << "holed regions: no NaN, no merger (" << skipped
                << " collections skipped)" << std::endl;
    }

    /**
     * Random binaries in a box that does not follow them, with random masses
     * and orientation, approaching in two steps
     */
    void testRandomBinaries() {
      std::mt19937                           random(20261208);
      std::uniform_real_distribution<double> uniform(0.0, 1.0);
      const int                              n = iterations(1);
      for (int iteration = 0; iteration < n; iteration++) {
        const double m0 = 0.3 + 0.3 * uniform(random), m1 = 0.3 + 0.3 * uniform(random);
        const Point  direction = {uniform(random) - 0.5, uniform(random) - 0.5, 0.2 * (uniform(random) - 0.5)};
        const double length    = distance(direction, {0.0, 0.0, 0.0});
        const Point  offset    = {0.1 * (uniform(random) - 0.5), 0.1 * (uniform(random) - 0.5), 0.0};
        const SearchOptions options{.lMax = 4};
        Tracker             tracker({{offset, m0}, {offset, m1}}, options);
        std::optional<double> commonMass;
        bool                  first = true;
        for (const double separation : {0.5, 0.3}) {
          std::vector<Puncture> truth{{offset, m0}, {offset, m1}};
          for (int d = 0; d < 3; d++) {
            truth[0].position[d] += separation * m1 / (m0 + m1) * direction[d] / length;
            truth[1].position[d] -= separation * m0 / (m0 + m1) * direction[d] / length;
          }
          if (first) {
            tracker.positions = {truth[0].position, truth[1].position};
            first             = false;
          }
          const Point  box       = {0.0, 0.0, 0.0};
          const double halfWidth = 1.2;
          const Region region    = makeRegion(brillLindquist(truth), box, halfWidth, 3, 12);
          checkCollection(tracker, tracker.collect(region, box, halfWidth), truth, region, box, commonMass);
        }
        std::cout << "  masses " << m0 << " and " << m1 << ": common M_irr "
                  << (commonMass.has_value() ? *commonMass : NaN) << std::endl;
      }
      std::cout << n << " random binaries followed" << std::endl;
    }

    /**
     * Review issues 5 and 6: one black hole drifts across a box which does
     * not follow it, and auto size picks the half width of the next
     * collection. It has to account for the distance from the box centre, or
     * the horizon and its support leave the data.
     */
    void testDriftWithoutFollow() {
      const SearchOptions options{.lMax = 2};
      const Point         box       = {0.0, 0.0, 0.0};
      double              halfWidth = 0.9;
      const double        step      = 0.06;
      const double        motion    = step;
      PreviousSurfaces    previous;
      for (int k = 0; k < 8; k++) {
        const Point     puncture = {0.01 + step * k, 0.5 * step * k, 0.0};
        const Region    region   = makeRegion(brillLindquist({{puncture, 1.0}}), box, halfWidth, 3, 8);
        const BlackHole blackHole{.id = "bh0", .position = puncture, .mass = 1.0};
        const SearchResult result  = findHorizon(region, blackHole, options, previous);
        const Horizon&     horizon = result.horizons[0];
        const double       support = options.supportInVolumes * smallestVolume(region);
        assert(horizon.found);
        const double margin = horizonDataMargin(region, horizon, support);
        assert(margin >= 0.0);
        assert(not needsMoreData(result, margin, 0.0));
        halfWidth = requestedHalfWidth({horizon}, {blackHole}, box, halfWidth, support, motion, 0.0);
      }
      std::cout << "A horizon drifting across a fixed box keeps its data, half "
                   "width "
                << halfWidth << std::endl;
    }
  } // namespace
} // namespace exagrype::horizons::tests::tracking


int main(int argc, char** argv) {
  using namespace exagrype::horizons::tests::tracking;
  const std::vector<std::string> selected(argv + 1, argv + argc);
  std::size_t                    ran = 0;
  std::cout << "Horizon tracking tests begin..." << std::endl;
  for (const auto& [name, test] : std::initializer_list<std::pair<const char*, void (*)()>>{
         {"degenerate", testDegenerateCollections},
         {"drift", testDriftWithoutFollow},
         {"head-on", testHeadOnSequence},
         {"random-binaries", testRandomBinaries}}) {
    if (not selected.empty() and std::find(selected.begin(), selected.end(), name) == selected.end()) {
      continue;
    }
    const auto start = std::chrono::steady_clock::now();
    test();
    ran++;
    std::cout << "  (" << name << ": "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
              << " s)" << std::endl;
  }
  // A misspelt name would otherwise pass without testing anything
  if (not selected.empty() and ran != selected.size()) {
    std::cerr << "Unknown test name: the tests are degenerate, drift, head-on and random-binaries" << std::endl;
    return 1;
  }
  std::cout << "All horizon tracking tests completed." << std::endl;
  return 0;
}
