// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "../../ahf/test/require-asserts.h"

#include "exagrype/ahf/peano-input.h"
#include "exagrype/horizons/HorizonSearch.h"
#include "regions.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>


namespace exagrype::horizons::tests::search {
  namespace {
    namespace ahf = ::exahype2::ccz4::ahf;

    constexpr double Tolerance = 1e-12;
    constexpr double NaN       = std::numeric_limits<double>::quiet_NaN();
    constexpr double Infinity  = std::numeric_limits<double>::infinity();

    using Status = ahf::AHCommonHorizonValidationStatus;

    /** Schwarzschild of mass 1 at the origin in isotropic coordinates on
     * [-1, 1]^3 as 3 x 3 x 3 patches of 8 volumes per axis */
    Region makeSchwarzschild(double halfWidth = 1.0) {
      return makeRegion(
        brillLindquist({{{0.0, 0.0, 0.0}, 1.0}}),
        {0.0, 0.0, 0.0},
        halfWidth,
        3,
        8
      );
    }

    /** A converged surface of the finder, as far as the tracker reads it */
    ahf::AHFinderResult surface(
      const Point& centre,
      double       meanRadius,
      double       area
    ) {
      ahf::AHFinderResult result;
      result.solver.converged = true;
      result.solver.stop      = ahf::SpectralNewtonStop::Converged;
      result.referencePoint   = {centre[0], centre[1], centre[2]};
      result.minRadius        = 0.9 * meanRadius;
      result.meanRadius       = meanRadius;
      result.maxRadius        = 1.1 * meanRadius;
      result.area             = area;
      result.irreducibleMass  = std::sqrt(area / (16.0 * M_PI));
      result.surfaceAvailable = true;
      return result;
    }

    ahf::AHCommonHorizonCatalogueEntry commonEntry(
      bool   converged,
      Status status
    ) {
      ahf::AHCommonHorizonCatalogueEntry entry;
      entry.id        = "common[bh0+bh1]";
      entry.memberIds = {"bh0", "bh1"};
      entry.search.id = entry.id;
      entry.search.attempts.resize(3);
      if (converged) {
        entry.search.converged         = true;
        entry.search.successfulAttempt = 1;
        entry.search.horizon = surface({0.0, 0.1, 0.0}, 0.15, 66.2);
      }
      entry.validation.status = status;
      return entry;
    }

    void testSchwarzschildHorizon() {
      const Region        region = makeSchwarzschild();
      const BlackHole     blackHole{.id = "bh0", .position = {0.0, 0.0, 0.0}, .mass = 1.0};
      const SearchOptions options{.lMax = 2};
      PreviousSurfaces    previous;

      const SearchResult first = findHorizon(region, blackHole, options, previous);
      assert(first.message.empty());
      assert(first.horizons.size() == 1);
      const Horizon& horizon = first.horizons[0];
      assert(horizon.found);
      assert(horizon.id == "bh0");
      assert(first.points + first.skipped == 27 * 8 * 8 * 8);
      assert(std::abs(horizon.meanRadius - 0.5) < 1e-2);
      assert(std::abs(horizon.irreducibleMass - 1.0) < 1e-2);
      assert(previous.contains("bh0"));
      // Without a previous surface, there are four coordinate spheres to try
      assert(horizon.attempts == 4);
      assert(not first.leftData);

      // The second search starts from the first surface, which is converged
      // already
      const SearchResult second = findHorizon(region, blackHole, options, previous);
      assert(second.horizons[0].found);
      assert(second.horizons[0].attempts == 6);
      assert(second.horizons[0].attempt == 0);
      assert(
        std::abs(second.horizons[0].irreducibleMass - horizon.irreducibleMass)
        < 1e-6
      );
      std::cout << "The horizon of Schwarzschild is found and is the starting "
                   "surface of the next search"
                << std::endl;
    }

    void testRegionWithoutData() {
      PreviousSurfaces previous;
      const BlackHole  blackHole{.id = "bh0", .position = {0.0, 0.0, 0.0}, .mass = 1.0};

      const SearchResult one = findHorizon(Region{}, blackHole, SearchOptions{}, previous);
      assert(one.horizons.size() == 1);
      assert(not one.horizons[0].found);
      assert(not one.message.empty());
      assert(not one.leftData);

      const SearchResult several = findHorizons(
        Region{},
        {blackHole, {.id = "bh1", .position = {1.0, 0.0, 0.0}, .mass = 1.0}},
        SearchOptions{},
        false,
        previous
      );
      assert(several.horizons.empty());
      assert(not several.message.empty());
      assert(previous.empty());
      std::cout << "A region without data finds nothing and stores nothing"
                << std::endl;
    }

    /**
     * Review issue 4: needsMoreData() matched the text of the messages. A
     * Newton step that leaves the data does not say "leaves the sampled
     * domain", and the joined messages of all attempts contain that text as
     * soon as a starting sphere is larger than the box.
     */
    void testRoomAroundTheHorizon() {
      Region region;
      region.patches.push_back(
        Patch{.offset = {0.0, 0.0, 0.0}, .size = 1.0, .volumesPerAxis = 1}
      );
      region.patches.push_back(
        Patch{.offset = {1.0, 0.0, 0.0}, .size = 1.0, .volumesPerAxis = 1}
      );

      // Closest edge of the data in y and z, 0.4 away from the centre
      assert(std::abs(dataMargin(region, {0.8, 0.4, 0.5}, 0.2, 0.1) - 0.1) < Tolerance);

      SearchResult found;
      found.horizons.push_back(Horizon{.id = "bh0", .found = true});
      assert(not needsMoreData(found, 0.3, 0.2));
      assert(needsMoreData(found, 0.1, 0.2));

      SearchResult lost;
      lost.horizons.push_back(Horizon{.id = "bh0"});
      lost.message = "SolvePDEforAH: the initial guess leaves the sampled domain";
      assert(not needsMoreData(lost, NaN, 0.2));
      lost.leftData = true;
      lost.message  = "line search failed (every trial surface was non-finite)";
      assert(needsMoreData(lost, NaN, 0.2));

      Horizon horizon{.id = "bh0", .found = true, .centre = {1.0, 0.5, 0.0}, .maxRadius = 0.5};
      assert(std::abs(halfWidthFor(horizon, horizon.centre, 0.1, 0.2, 0.3) - 1.25) < Tolerance);
      assert(std::abs(halfWidthFor(horizon, {0.0, 0.0, 0.0}, 0.1, 0.2, 0.3) - 2.25) < Tolerance);
      std::cout << "The data margin decides about more data for a found horizon, "
                   "the cause of the failure for a lost one"
                << std::endl;
    }

    void testRanOutOfData() {
      ahf::AHSearchResult search;
      search.attempts.resize(3);
      // Starting spheres larger than the box, and attempts which fail inside
      search.attempts[0].result.solver.stop = ahf::SpectralNewtonStop::InitialGuessOutsideData;
      search.attempts[1].result.solver.stop = ahf::SpectralNewtonStop::InitialGuessNotEvaluable;
      search.attempts[2].result.solver.stop = ahf::SpectralNewtonStop::NoDescent;
      assert(not ranOutOfData(search));
      for (const ahf::SpectralNewtonStop stop :
           {ahf::SpectralNewtonStop::MaxIterations,
            ahf::SpectralNewtonStop::LeftValidRange,
            ahf::SpectralNewtonStop::LinearSolveFailed}) {
        search.attempts[2].result.solver.stop = stop;
        assert(not ranOutOfData(search));
      }
      // A Newton step which took the surface out of the data
      search.attempts[2].result.solver.stop = ahf::SpectralNewtonStop::NoEvaluableTrialSurface;
      assert(ranOutOfData(search));
      assert(not ranOutOfData(ahf::AHSearchResult{}));

      // Schwarzschild in a box which just holds the horizon (r = 0.5) but not
      // its interpolation support: the search either fails as the surface
      // leaves the data, or finds the horizon without the margin it needs.
      // Either way it asks for more data, and with all the data it does not.
      for (const double halfWidth : {0.6, 1.0}) {
        PreviousSurfaces   previous;
        const Region       region = makeSchwarzschild(halfWidth);
        const SearchResult result = findHorizon(
          region,
          {.id = "bh0", .position = {0.0, 0.0, 0.0}, .mass = 1.0},
          {.lMax = 2},
          previous
        );
        const double support = 2.5 * smallestVolume(region);
        const double margin  = horizonDataMargin(region, result.horizons[0], support);
        assert(needsMoreData(result, margin, 0.0) == (halfWidth < 0.8));
      }
      std::cout << "Only a Newton step which leaves the data, or a horizon too "
                   "close to its edge, asks for more data"
                << std::endl;
    }

    /**
     * Review issue 5: the margin of a single black hole was measured from the
     * puncture, but the radii of the surface from its reference point, which
     * is the old puncture position if the previous surface won unmoved
     */
    void testMarginFromReferencePoint() {
      const Region region = makeRegion(
        phiOnly([](const Point&) { return 1.0; }),
        {0.0, 0.0, 0.0},
        1.0,
        2,
        4
      );
      const Horizon horizon{
        .id        = "bh0",
        .found     = true,
        .centre    = {0.3, 0.0, 0.0},
        .maxRadius = 0.5};
      assert(std::abs(horizonDataMargin(region, horizon, 0.1) - (1.0 - 0.3 - 0.5 - 0.1)) < Tolerance);
      assert(std::isnan(horizonDataMargin(region, Horizon{.id = "bh0"}, 0.1)));
      std::cout << "The data margin is measured from the reference point of the "
                   "surface"
                << std::endl;
    }

    /**
     * Review issues 1 and 2: an absolute bound on the expansion at the
     * collocation points rejected correct common horizons on evolved data,
     * and the bound on the spectral residual did not scale with the mass
     */
    void testCommonSearchOptions() {
      PreviousSurfaces previous;
      previous["bh0"] = surface({0.2, 0.0, 0.0}, 0.15, 1.0);
      previous["bh0"].solver.coefficients.assign(
        ahf::BuildSpectralBasis(4).nModes,
        0.1
      );
      previous["bh1"] = surface({-0.2, 0.0, 0.0}, 0.15, 1.0);  // other lMax

      const std::vector<BlackHole> blackHoles{
        {.id = "bh0", .position = {0.25, 0.0, 0.0}, .mass = 0.3},
        {.id = "bh1", .position = {-0.25, 0.0, 0.0}, .mass = 0.5}};
      const SearchOptions options{.lMax = 4, .tolerance = 1e-8};
      const ahf::AHCommonHorizonSearchOptions search = makeCommonSearchOptions(
        blackHoles,
        options,
        true,
        {},
        previous
      );
      assert(search.validation.pointwiseExpansionTolerance == Infinity);
      assert(search.validation.relativeExpansionTolerance == ahf::AHCommonHorizonValidationOptions{}.relativeExpansionTolerance);
      assert(std::abs(search.validation.spectralResidualTolerance - 1e-8 / 0.3) < 1e-20);
      // The solver stops at tolerance / mass, which the validation accepts
      assert(search.validation.spectralResidualTolerance >= search.solver.tolerance / 0.3);
      assert(search.candidates.unconditionalAllBlackHoles);
      assert(search.solver.tolerance == 1e-8);
      assert(std::abs(search.solver.massScale - 0.8) < Tolerance);
      assert(search.lMax == 4);
      assert(search.individualsExcludeOtherBlackHoles);
      assert(std::abs(search.individualsExclusionFraction - 2.0 / 3.0) < Tolerance);

      // bh0 starts from its previous surface, moved to the new puncture
      assert(search.blackHoles.size() == 2);
      assert(search.blackHoles[0].attempts.size() == 5);
      assert(not search.blackHoles[0].attempts[0].initialCoefficients.empty());
      assert(search.blackHoles[0].attempts[0].referencePoint.x == 0.25);
      assert(search.blackHoles[0].physicalPosition->x == 0.25);
      // bh1's previous surface has another lMax
      assert(search.blackHoles[1].attempts.size() == 4);
      assert(search.blackHoles[1].attempts[0].initialRadius == 0.4 * 0.5);

      assert(not makeCommonSearchOptions(blackHoles, options, false, {}, {})
                   .candidates.unconditionalAllBlackHoles);

      const ahf::AHSearchOptions single = makeSearchOptions(
        {.id = "bh0", .position = {0.25, 0.0, 0.0}, .mass = 0.3},
        options,
        {},
        previous
      );
      assert(single.attempts.size() == 6);
      assert(single.solver.massScale == 0.3);
      assert(single.attempts[1].referencePoint.x == 0.2);  // unmoved
      std::cout << "The common horizons are validated as by the postprocessing"
                << std::endl;
    }

    /**
     * Review issue 3: a rejected common horizon counted as found, sized the
     * box and, after the merger, was the first starting surface of the merged
     * black hole
     */
    void testCommonHorizonRecording() {
      PreviousSurfaces previous;

      const ahf::AHCommonHorizonCatalogueEntry rejected = commonEntry(true, Status::Rejected);
      const Horizon horizon = commonHorizon(rejected);
      assert(horizon.common);
      assert(not horizon.found);
      assert(horizon.validation == "rejected");
      assert(horizon.attempts == 3);
      // The surface stays in the output
      assert(std::abs(horizon.meanRadius - 0.15) < Tolerance);
      recordHorizon(horizon, *rejected.search.horizon, previous);
      assert(previous.empty());

      for (const Status status : {Status::ProvisionallyValidated, Status::FullyValidated}) {
        const ahf::AHCommonHorizonCatalogueEntry valid = commonEntry(true, status);
        const Horizon                            found = commonHorizon(valid);
        assert(found.found);
        assert(found.attempt == 1);
        recordHorizon(found, *valid.search.horizon, previous);
        assert(previous.contains("common[bh0+bh1]"));
        previous.clear();
      }

      const Horizon lost = commonHorizon(commonEntry(false, Status::Rejected));
      assert(not lost.found and std::isnan(lost.meanRadius));

      // The rejected horizon does not size the box either
      const double wanted = requestedHalfWidth(
        {horizon},
        {{.id = "common[bh0+bh1]", .position = {0.0, 0.0, 0.0}, .mass = 1.0}},
        {0.0, 0.0, 0.0},
        1.0,
        0.1,
        0.0,
        0.0
      );
      assert(wanted == 1.25);
      std::cout << "A rejected common horizon is reported, but neither found nor "
                   "a starting surface"
                << std::endl;
    }

    void testReplacesPlannedCommonHorizon() {
      // The previous common surface failed or was rejected: the plan stays
      assert(not replacesPlannedCommonHorizon(Status::Rejected, 0.5, std::nullopt, NaN));
      assert(not replacesPlannedCommonHorizon(Status::FullyValidated, NaN, std::nullopt, NaN));
      // Nothing valid planned
      assert(replacesPlannedCommonHorizon(Status::FullyValidated, 0.5, std::nullopt, NaN));
      assert(replacesPlannedCommonHorizon(Status::ProvisionallyValidated, 0.5, Status::Rejected, 0.15));
      // Both valid: the outer surface, i.e. the larger mean radius
      assert(replacesPlannedCommonHorizon(Status::FullyValidated, 0.46, Status::ProvisionallyValidated, 0.15));
      assert(not replacesPlannedCommonHorizon(Status::FullyValidated, 0.15, Status::FullyValidated, 0.46));
      assert(replacesPlannedCommonHorizon(Status::FullyValidated, 0.46, Status::FullyValidated, 0.46));
      std::cout << "The outer of two valid common surfaces is the horizon" << std::endl;
    }

    /**
     * The binary of the single-black-hole benchmark after the merger: from
     * the previous common horizon (M_irr 0.929, mean radius 0.46), the finder's
     * own common search converged to an inner surface (1.148, 0.15), which
     * has the larger area, and the search kept it. nestedSpheres() has such
     * an inner surface. The finder's planned search lands on it (the first
     * attempt converges), the search from the previous horizon finds the
     * horizon again, and the outer one wins.
     */
    void testInnerCommonSurfaceWithLargerArea() {
      const Region region = makeRegion(nestedSpheres(), {0.013, 0.007, 0.0}, 0.9, 3, 8);
      const SearchOptions options{.lMax = 2};
      const std::vector<BlackHole> blackHoles{
        {.id = "bh0", .position = {0.05, 0.0, 0.0}, .mass = 0.5},
        {.id = "bh1", .position = {-0.05, 0.0, 0.0}, .mass = 0.5}};
      const std::string id = ahf::MakeCommonHorizonId({"bh0", "bh1"});

      // The horizon, from a sphere outside the bump
      PreviousSurfaces previous;
      {
        ahf::AHSearchOptions search;
        search.lMax              = options.lMax;
        search.interpolation     = interpolationOptions(region, options);
        search.solver.massScale  = 1.0;
        search.attempts.push_back({.referencePoint = {0.0, 0.0, 0.0}, .initialRadius = 0.6});
        ahf::GridData grid;
        ahf::ReadGridFromPeano(region, grid);
        const ahf::AHSearchResult horizon = ahf::FindApparentHorizon(grid, search);
        assert(horizon.converged and horizon.horizon.has_value());
        assert(std::abs(horizon.horizon->meanCoordinateRadius - 0.676) < 0.01);
        previous[id] = *horizon.horizon;
      }

      const SearchResult result = findHorizons(region, blackHoles, options, true, previous);
      const Horizon*     common = nullptr;
      for (const Horizon& horizon : result.horizons) {
        if (horizon.id == id) {
          common = &horizon;
        }
      }
      assert(common != nullptr and common->found);
      // Chosen from the previous horizon, not the planned first attempt
      assert(common->attempt > 0);
      assert(std::abs(common->meanRadius - 0.676) < 0.01);
      assert(std::abs(common->irreducibleMass - 1.030) < 0.002);
      assert(std::abs(previous.at(id).meanCoordinateRadius - 0.676) < 0.01);
      std::cout << "An inner common surface with a larger area does not replace "
                   "the horizon, M_irr = "
                << common->irreducibleMass << std::endl;
    }

    /**
     * Review issue 6: with auto size but without follow, the single black
     * hole measured its horizon from its own centre, so the distance to the
     * box centre was always 0
     */
    void testRequestedHalfWidth() {
      const Horizon horizon{
        .id        = "bh0",
        .found     = true,
        .centre    = {0.4, 0.0, 0.0},
        .maxRadius = 0.5};
      const std::vector<BlackHole> one{{.id = "bh0", .position = {0.4, 0.0, 0.0}, .mass = 1.0}};
      // The box stays at the origin
      assert(std::abs(requestedHalfWidth({horizon}, one, {0.0, 0.0, 0.0}, 1.0, 0.1, 0.2, 0.3) - 1.65) < Tolerance);
      // Followed to the horizon
      assert(std::abs(requestedHalfWidth({horizon}, one, {0.4, 0.0, 0.0}, 1.0, 0.1, 0.2, 0.3) - 1.25) < Tolerance);
      // Not found: grow by 25 %
      assert(requestedHalfWidth({Horizon{.id = "bh0"}}, one, {0.0, 0.0, 0.0}, 1.0, 0.1, 0.2, 0.3) == 1.25);

      // Two black holes, one without a horizon: at least 25 % more, and the
      // found one fits
      const std::vector<BlackHole> two{
        one[0],
        {.id = "bh1", .position = {-0.4, 0.0, 0.0}, .mass = 1.0}};
      assert(std::abs(requestedHalfWidth({horizon, Horizon{.id = "bh1"}}, two, {0.0, 0.0, 0.0}, 1.0, 0.1, 0.2, 0.3) - 1.65) < Tolerance);
      assert(requestedHalfWidth({horizon, Horizon{.id = "bh1"}}, two, {0.0, 0.0, 0.0}, 2.0, 0.1, 0.2, 0.3) == 2.5);
      std::cout << "The box is sized from where it will be, not from the horizon"
                << std::endl;
    }

    /**
     * Review issue 7: with an empty region, smallestVolume() is infinite, so
     * every pair of punctures was closer than two volumes and merged for the
     * rest of the run
     */
    void testMergeCloseGroups() {
      const std::vector<Point> apart{{0.5, 0.0, 0.0}, {-0.5, 0.0, 0.0}, {0.0, 0.8, 0.0}};
      for (const double volume : {Infinity, NaN, 0.0, -0.1}) {
        std::vector<std::vector<int>> groups{{0}, {1}, {2}};
        assert(not mergeCloseGroups(groups, apart, volume));
        assert(groups.size() == 3);
      }
      std::vector<std::vector<int>> groups{{0}, {1}, {2}};
      assert(not mergeCloseGroups(groups, apart, 0.1));

      // NaN positions never merge
      {
        std::vector<std::vector<int>> g{{0}, {1}};
        assert(not mergeCloseGroups(g, {{NaN, 0.0, 0.0}, {0.0, 0.0, 0.0}}, 0.1));
      }

      // bh0 and bh1 meet, then bh2 meets them
      std::vector<Point> positions{{0.05, 0.0, 0.0}, {-0.05, 0.0, 0.0}, {0.0, 0.8, 0.0}};
      assert(mergeCloseGroups(groups, positions, 0.1));
      assert(groups.size() == 2);
      assert((groups[0] == std::vector<int>{0, 1}));
      positions[2] = {0.0, 0.15, 0.0};
      assert(mergeCloseGroups(groups, positions, 0.1));
      assert(groups.size() == 1 and groups[0].size() == 3);
      // Merged groups stay merged
      assert(not mergeCloseGroups(groups, apart, 0.1));
      assert(groups.size() == 1);

      assert(not usableRegion(Region{}));
      Region empty;
      empty.patches.push_back(Patch{.offset = {0.0, 0.0, 0.0}, .size = 1.0, .volumesPerAxis = 0});
      assert(not usableRegion(empty));
      assert(usableRegion(makeSchwarzschild()));
      std::cout << "Only punctures closer than two volumes of real data merge"
                << std::endl;
    }

    void testTrackAndGroup() {
      const std::vector<Puncture> binary{{{0.2, 0.0, 0.0}, 0.5}, {{-0.2, 0.0, 0.0}, 0.3}};
      const Region region = makeRegion(brillLindquist(binary), {0.0, 0.0, 0.0}, 1.0, 3, 8);
      const std::vector<Point> tracked = trackPunctures(
        region,
        {{0.25, 0.05, 0.0}, {-0.15, 0.0, -0.05}}
      );
      for (std::size_t i = 0; i < 2; i++) {
        assert(isFinite(tracked[i]));
        assert(distance(tracked[i], binary[i].position) < 0.5 * smallestVolume(region));
      }
      // Without data, the punctures keep their positions
      const std::vector<Point> kept = trackPunctures(Region{}, tracked);
      assert(kept == tracked);

      const std::vector<BlackHole> two = blackHolesOfGroups({{0}, {1}}, tracked, {0.5, 0.3});
      assert(two.size() == 2 and two[0].id == "bh0" and two[1].id == "bh1");
      assert(two[1].mass == 0.3);
      const std::vector<BlackHole> merged = blackHolesOfGroups({{1, 0}}, tracked, {0.5, 0.3});
      assert(merged.size() == 1);
      assert(merged[0].id == ahf::MakeCommonHorizonId({"bh0", "bh1"}));
      assert(merged[0].id == "common[bh0+bh1]");
      assert(std::abs(merged[0].mass - 0.8) < Tolerance);
      assert(std::abs(merged[0].position[0] - 0.5 * (tracked[0][0] + tracked[1][0])) < Tolerance);
      std::cout << "Punctures are tracked and grouped into black holes" << std::endl;
    }

    /**
     * Head-on Brill-Lindquist binary of masses 0.5 at separation 0.25. From
     * the starting sphere of radius 0.2, the search of bh1 converges to a
     * surface which passes next to bh0, with M_irr 1.65 instead of 1.00.
     * Rejected, the next attempt finds the individual horizon, which reaches
     * less than half of the way to the other puncture. As both have the same
     * mass, so have their horizons.
     */
    void testNoIndividualNextToTheOtherPuncture() {
      const std::vector<Puncture> binary{{{0.135, 0.003, 0.0}, 0.5}, {{-0.115, 0.003, 0.0}, 0.5}};
      const Region region = makeRegion(brillLindquist(binary), {0.0, 0.0, 0.0}, 1.2, 3, 10);
      const std::vector<BlackHole> blackHoles{
        {.id = "bh0", .position = binary[0].position, .mass = 0.5},
        {.id = "bh1", .position = binary[1].position, .mass = 0.5}};
      PreviousSurfaces   previous;
      const SearchResult result = findHorizons(region, blackHoles, {.lMax = 4}, true, previous);

      assert(result.horizons.size() >= 2);
      for (int i = 0; i < 2; i++) {
        const Horizon& horizon = result.horizons[i];
        assert(horizon.id == blackHoles[i].id and horizon.found);
        const Point&              other = binary[1 - i].position;
        const ahf::AHFinderResult& found = previous.at(horizon.id);
        const double              towards = ahf::SurfaceRadiusTowards(found, {other[0], other[1], other[2]});
        assert(towards < 0.5 * distance(horizon.centre, other));
      }
      assert(std::abs(result.horizons[0].irreducibleMass - result.horizons[1].irreducibleMass) < 0.02);
      std::cout << "No individual horizon passes next to the other puncture, "
                   "M_irr = "
                << result.horizons[0].irreducibleMass << " and "
                << result.horizons[1].irreducibleMass << std::endl;
    }

    /**
     * Brill-Lindquist binary with a total mass below 1, where the absolute
     * residual bound rejected a converged common horizon, searched twice:
     * the second search also starts from the previous common surface.
     */
    void testBrillLindquistBinary() {
      const std::vector<Puncture> binary{{{0.12, 0.0, 0.0}, 0.3}, {{-0.12, 0.0, 0.0}, 0.3}};
      const Region region = makeRegion(brillLindquist(binary), {0.0, 0.0, 0.0}, 0.75, 3, 12);
      const std::vector<BlackHole> blackHoles{
        {.id = "bh0", .position = binary[0].position, .mass = 0.3},
        {.id = "bh1", .position = binary[1].position, .mass = 0.3}};
      const SearchOptions options{.lMax = 4};
      PreviousSurfaces    previous;

      const SearchResult first = findHorizons(region, blackHoles, options, true, previous);
      const Horizon*     common = nullptr;
      for (const Horizon& horizon : first.horizons) {
        if (horizon.common) {
          common = &horizon;
        }
      }
      assert(common != nullptr);
      assert(common->found);
      assert(common->validation != "rejected");
      // Brill-Lindquist: the irreducible mass is at most the ADM mass 0.6
      assert(common->irreducibleMass > 0.5 and common->irreducibleMass < 0.6 * 1.01);
      assert(previous.contains(common->id));
      for (const Horizon& horizon : first.horizons) {
        assert(horizon.found == previous.contains(horizon.id));
      }

      const SearchResult second = findHorizons(region, blackHoles, options, true, previous);
      const Horizon*     again  = nullptr;
      for (const Horizon& horizon : second.horizons) {
        if (horizon.common) {
          again = &horizon;
        }
      }
      assert(again != nullptr and again->found);
      assert(again->attempts > common->attempts);
      assert(std::abs(again->irreducibleMass - common->irreducibleMass) < 1e-4);
      std::cout << "The common horizon of a Brill-Lindquist binary of mass 0.6 "
                   "is validated, M_irr = "
                << common->irreducibleMass << ", and followed from its surface"
                << std::endl;
    }
  } // namespace
} // namespace exagrype::horizons::tests::search


int main() {
  using namespace exagrype::horizons::tests::search;
  std::cout << "Horizon search tests begin..." << std::endl;
  testSchwarzschildHorizon();
  testRegionWithoutData();
  testRoomAroundTheHorizon();
  testRanOutOfData();
  testMarginFromReferencePoint();
  testCommonSearchOptions();
  testCommonHorizonRecording();
  testReplacesPlannedCommonHorizon();
  testInnerCommonSurfaceWithLargerArea();
  testRequestedHalfWidth();
  testMergeCloseGroups();
  testTrackAndGroup();
  testBrillLindquistBinary();
  testNoIndividualNextToTheOtherPuncture();
  std::cout << "All horizon search tests completed." << std::endl;
  return 0;
}
