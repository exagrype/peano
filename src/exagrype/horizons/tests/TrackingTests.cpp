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
#include <numbers>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>


/**
 * Sequences of collections, as HorizonTracker runs them, without MPI: track
 * the punctures, merge them, search and size the box with the functions the
 * tracker calls. Every collection checks what must hold whatever the data:
 * finite punctures, merges only of close punctures, one horizon per set of
 * punctures named after them, no outermost horizon above the mass of the
 * spacetime, no individual surface beyond its excluded points, no rejected
 * surface as starting point, a reason in the output for each horizon not
 * found, a common horizon which once found is followed without jumping to
 * another surface, and a box which holds what it found. Where the data
 * resolve all horizons, every black hole has one, its own or a common one.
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

    /** Whether a found horizon is the one of the black hole or a common
     * horizon around all of its punctures */
    bool covers(const Horizon& horizon, const std::string& blackHole) {
      return horizon.found
             and (horizon.id == blackHole
                  or (horizon.id.starts_with("common[")
                      and commonHorizonId({horizon.id, blackHole}) == horizon.id));
    }

    /**
     * What holds after every collection of Brill-Lindquist data
     *
     * @param complete Every black hole has a horizon: its own, or a common
     *   one around it
     */
    void checkCollection(
      const Tracker&                    tracker,
      const Tracker::Collection&        collection,
      const std::vector<Puncture>&      truth,
      const Region&                     region,
      const Point&                      box,
      std::optional<double>&            commonMass,
      bool                              complete = false
    ) {
      assert(not collection.skipped);
      const double h = collection.volume;
      for (const Point& p : tracker.positions) {
        assert(isFinite(p));
      }
      // Separate groups only while the punctures are apart, one group once
      // they came closer than two volumes
      if (tracker.groups.size() == truth.size()) {
        for (std::size_t i = 0; i < truth.size(); i++) {
          assert(distance(tracker.positions[i], truth[i].position) < h);
        }
      }
      if (truth.size() == 2) {
        if (distance(truth[0].position, truth[1].position) < 1.5 * h) {
          assert(tracker.groups.size() == 1);
        }
        if (distance(truth[0].position, truth[1].position) > 2.5 * h) {
          assert(tracker.groups.size() == 2);
        }
      }

      std::vector<std::string> punctures;
      for (std::size_t i = 0; i < truth.size(); i++) {
        punctures.push_back("bh" + std::to_string(i));
      }
      const std::string commonId = commonHorizonId(punctures);
      // One horizon per set of punctures, named after the punctures
      for (std::size_t i = 0; i < collection.result.horizons.size(); i++) {
        const std::string& id = collection.result.horizons[i].id;
        assert(id.find("common[", 1) == std::string::npos);
        for (std::size_t j = 0; j < i; j++) {
          assert(collection.result.horizons[j].id != id);
        }
      }
      bool              followed = false;
      for (const Horizon& horizon : collection.result.horizons) {
        // Only found horizons are starting points, with their own surface
        if (horizon.found) {
          assert(tracker.previous.contains(horizon.id));
          assert(std::abs(tracker.previous.at(horizon.id).area - horizon.area) < 1e-12 * horizon.area);
          assert(horizon.irreducibleMass > 0.0);
          // Penrose: the outermost horizon of Brill-Lindquist data, around
          // all punctures, has at most the ADM mass, the sum of the bare
          // masses. A horizon close to another puncture, e.g. an individual
          // one or the one of two merged punctures next to a third one, can
          // have a larger area.
          if (horizon.id == commonId) {
            assert(horizon.irreducibleMass < 1.01 * totalMass(truth));
          } else if (not horizon.id.starts_with("common[")) {
            // An individual surface stays away from the other punctures, see
            // exahype2::ccz4::ahf::MakeIndividualHorizonTargets()
            const std::size_t own = std::stoul(horizon.id.substr(2));
            for (std::size_t j = 0; j < truth.size(); j++) {
              if (j != own) {
                const Point& other   = truth[j].position;
                const double towards = ::exahype2::ccz4::ahf::SurfaceRadiusTowards(
                  tracker.previous.at(horizon.id),
                  {other[0], other[1], other[2]}
                );
                const double fraction = 0.5 * (1.0 + truth[own].mass / (truth[own].mass + truth[j].mass));
                assert(towards < fraction * distance(horizon.centre, other));
              }
            }
          }
          // The box asked for holds it
          assert(collection.wanted >= halfWidthFor(horizon, box, tracker.options.supportInVolumes * h, 0.0, 0.0) - 1e-12);
          assert(horizonDataMargin(region, horizon, 0.0) > -1e-12);
        }
        if (horizon.validation == "rejected") {
          assert(not horizon.found);
        }
        // The output says why a horizon was not found
        if (not horizon.found) {
          assert(collection.result.message.find(horizon.id + ":") != std::string::npos);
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
      if (complete) {
        for (const BlackHole& blackHole : collection.blackHoles) {
          assert(std::any_of(
            collection.result.horizons.begin(),
            collection.result.horizons.end(),
            [&](const Horizon& horizon) { return covers(horizon, blackHole.id); }
          ));
        }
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
     * Review issue: a binary of mass ratio 4 approaching head-on. The
     * heavier black hole's horizon reaches up to 0.70 of the way to the
     * lighter one, beyond a fixed exclusion 2/3 of the way, which rejected
     * every attempt for it and grew the box at every collection. Both
     * horizons have to be found at every collection. With lMax 4, the
     * finder rejects the heavier one's elongated surface as aliased.
     */
    void testUnequalMasses() {
      const SearchOptions   options{.lMax = 6};
      const double          halfWidth = 0.75;
      std::optional<double> commonMass;
      std::optional<Tracker> tracker;
      for (const double separation : {0.45, 0.3}) {
        const std::vector<Puncture> truth{
          {{0.2 * separation, 0.003, 0.0}, 0.8},
          {{-0.8 * separation, 0.003, 0.0}, 0.2}};
        if (not tracker.has_value()) {
          tracker.emplace(truth, options);
          tracker->tryCommonAlways = false;
        }
        const Point  box    = {-0.3 * separation, 0.0, 0.0};
        const Region region = makeRegion(brillLindquist(truth), box, halfWidth, 3, 20);
        const Tracker::Collection collection = tracker->collect(region, box, halfWidth);
        checkCollection(*tracker, collection, truth, region, box, commonMass, true);
        // Both individual horizons, not only the common one, and the box
        // does not grow by 25%
        assert(collection.result.horizons[0].id == "bh0" and collection.result.horizons[0].found);
        assert(collection.result.horizons[1].id == "bh1" and collection.result.horizons[1].found);
        assert(collection.wanted < 1.25 * halfWidth);
        std::cout << "  separation " << separation << ": M_irr "
                  << collection.result.horizons[0].irreducibleMass << " and "
                  << collection.result.horizons[1].irreducibleMass << std::endl;
      }
      std::cout << "Both horizons of a binary of mass ratio 4 are followed" << std::endl;
    }

    /**
     * Review issue: three black holes, of which two merge first. The common
     * horizon of all three is then searched for as the common horizon of the
     * merged black hole and the third one, and has to be stored under the id
     * the black hole of all three punctures gets, so that this black hole
     * starts from it once the third one merges too.
     */
    void testThreeBlackHoles() {
      const SearchOptions   options{.lMax = 4};
      const Point           box       = {0.0, 0.1, 0.0};
      const double          halfWidth = 1.2;
      const std::string     all       = "common[bh0+bh1+bh2]";
      std::optional<double> commonMass;
      std::optional<Tracker> tracker;
      bool                   foundBefore = false;
      for (const auto& [a, b] : std::initializer_list<std::pair<double, double>>{
             {0.15, 0.6}, {0.02, 0.45}, {0.01, 0.3}, {0.007, 0.17}, {0.005, 0.08}, {0.004, 0.03}}) {
        const std::vector<Puncture> truth{
          {{a + 0.01, 0.003, 0.0}, 0.3},
          {{-a + 0.01, 0.003, 0.0}, 0.3},
          {{0.01, b + 0.003, 0.0}, 0.4}};
        if (not tracker.has_value()) {
          tracker.emplace(truth, options);
        }
        const std::size_t   before = tracker->groups.size();
        const Region        region = makeRegion(brillLindquist(truth), box, halfWidth, 3, 16);
        const Tracker::Collection collection = tracker->collect(region, box, halfWidth);
        checkCollection(*tracker, collection, truth, region, box, commonMass, true);
        if (tracker->groups.size() == 1 and before > 1) {
          // The merged black hole of all three starts from the common
          // horizon found before
          assert(foundBefore);
          assert(collection.blackHoles.size() == 1 and collection.blackHoles[0].id == all);
          const Horizon& merged = collection.result.horizons[0];
          assert(merged.id == all and merged.found and merged.attempt == 0);
        }
        if (tracker->groups.size() > 1 and tracker->previous.contains(all)) {
          foundBefore = true;
        }
        std::cout << "  a = " << a << ", b = " << b << ": " << tracker->groups.size()
                  << " black hole(s), common M_irr "
                  << (commonMass.has_value() ? *commonMass : NaN) << std::endl;
      }
      assert(tracker->groups.size() == 1);
      std::cout << "Three black holes are followed through two mergers" << std::endl;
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
     * Binaries on circular orbits of separation 1, collected every step
     * degrees of the orbit. The punctures move further than half their
     * separation between two collections, out of the window of the
     * tracking, already from the first collection on, before any velocity
     * is known. Before, the light puncture stayed where it was. Each
     * puncture has to be followed with its own identity at every
     * collection. Equal masses are ambiguous from a quarter orbit on, as
     * the wells are then as close to the old position of the other
     * puncture as to their own.
     */
    void testCircularOrbits() {
      using Case = std::pair<double, double>;
      const std::initializer_list<Case> cases{
        {1.0, 75.0}, {4.0, 110.0}, {10.0, 150.0}};
      for (const auto [ratio, step] : cases) {
        const double heavy = ratio / (1.0 + ratio);
        const double light = 1.0 / (1.0 + ratio);
        const Point  offset = {0.013, 0.007, 0.0};
        const auto   orbit  = [&](double angle) {
          const double c = std::cos(angle), s = std::sin(angle);
          return std::vector<Puncture>{
            {{light * c + offset[0], light * s + offset[1], 0.0}, heavy},
            {{-heavy * c + offset[0], -heavy * s + offset[1], 0.0}, light}};
        };
        std::vector<Point> positions;
        for (const Puncture& p : orbit(0.0)) {
          positions.push_back(p.position);
        }
        double worst = 0.0;
        for (int k = 1; k <= 12; k++) {
          const std::vector<Puncture> truth = orbit(k * step * std::numbers::pi / 180.0);
          const Region region = makeRegion(
            brillLindquist(truth), {0.0, 0.0, 0.0}, 1.3, 3, 10
          );
          positions = trackPunctures(region, positions);
          for (std::size_t i = 0; i < 2; i++) {
            worst = std::max(worst, distance(positions[i], truth[i].position));
          }
          assert(worst < 0.5 * smallestVolume(region));
        }
        std::cout << "  mass ratio " << ratio << ", " << step
                  << " degrees per collection: largest error " << worst
                  << std::endl;
      }
      std::cout << "Binaries on circular orbits keep their punctures"
                << std::endl;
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
         {"circular-orbits", testCircularOrbits},
         {"degenerate", testDegenerateCollections},
         {"drift", testDriftWithoutFollow},
         {"head-on", testHeadOnSequence},
         {"random-binaries", testRandomBinaries},
         {"three", testThreeBlackHoles},
         {"unequal", testUnequalMasses}}) {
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
    std::cerr << "Unknown test name: the tests are circular-orbits, degenerate, drift, head-on, random-binaries, three and unequal" << std::endl;
    return 1;
  }
  std::cout << "All horizon tracking tests completed." << std::endl;
  return 0;
}
