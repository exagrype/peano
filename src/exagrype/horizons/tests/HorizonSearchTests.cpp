// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "../../ahf/test/require-asserts.h"

#include "exagrype/ahf/peano-input.h"
#include "exagrype/horizons/HorizonSearch.h"
#include "regions.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <vector>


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
      result.irreducibleMass  = std::sqrt(area / (16.0 * std::numbers::pi));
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
      assert(one.message.rfind("bh0: ", 0) == 0);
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

      // bh0 starts from its previous surface, moved to the new puncture
      assert(search.blackHoles.size() == 2);
      assert(search.blackHoles[0].attempts.size() == 5);
      assert(not search.blackHoles[0].attempts[0].initialCoefficients.empty());
      assert(search.blackHoles[0].attempts[0].referencePoint.x == 0.25);
      assert(search.blackHoles[0].physicalPosition->x == 0.25);
      // Only the spheres keep three quarters of the previous area
      assert(search.blackHoles[0].attempts[0].minimumArea == 0.0);
      for (std::size_t i = 1; i < 5; i++) {
        assert(search.blackHoles[0].attempts[i].minimumArea == 0.75);
      }
      // bh1's previous surface has another lMax
      assert(search.blackHoles[1].attempts.size() == 4);
      assert(search.blackHoles[1].attempts[0].initialRadius == 0.4 * 0.5);
      assert(search.blackHoles[1].attempts[0].minimumArea == 0.75);

      assert(not makeCommonSearchOptions(blackHoles, options, false, {}, {})
                   .candidates.unconditionalAllBlackHoles);

      // The punctures are 0.5 apart, the previous surfaces reach 0.165 each:
      // a gap of 0.17 is within half the total mass, so the pair is asked
      // for. Without previous surfaces, the gap of 0.5 is not.
      const std::vector<std::vector<std::string>> pair{{"bh0", "bh1"}};
      assert(search.candidates.requestedSubsets == pair);
      assert(makeCommonSearchOptions(blackHoles, options, true, {}, {})
               .candidates.requestedSubsets.empty());

      const ahf::AHSearchOptions single = makeSearchOptions(
        {.id = "bh0", .position = {0.25, 0.0, 0.0}, .mass = 0.3},
        options,
        {},
        previous
      );
      assert(single.attempts.size() == 6);
      assert(single.solver.massScale == 0.3);
      assert(single.attempts[1].referencePoint.x == 0.2);  // unmoved
      assert(single.attempts[1].minimumArea == 0.0);
      assert(single.attempts[2].minimumArea == 0.75);
      const ahf::AHSearchOptions first = makeSearchOptions(
        {.id = "bh2", .position = {0.25, 0.0, 0.0}, .mass = 0.3},
        options,
        {},
        previous
      );
      assert(first.attempts.size() == 4);
      assert(first.attempts[0].minimumArea == 0.0);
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
    /**
     * Shortly before the merger of a binary of mass ratio 4, the search from
     * the previous surface of the heavy black hole failed and a starting
     * sphere converged to a surface inside its horizon. Its irreducible mass
     * fell from 0.81 to 0.60, and it kept falling, as the surface was the
     * next starting one, until the common horizon formed. Here the first
     * sphere converges to the minimal sphere of innerSphere() inside the
     * horizon.
     */
    void testSphereInsideTheHorizon() {
      const Region region
        = makeRegion(innerSphere(), {0.013, 0.007, 0.0}, 0.9, 3, 16);
      const SearchOptions options{.lMax = 2};
      const BlackHole     blackHole{
            .id       = "bh0",
            .position = {0.0, 0.0, 0.0},
            .mass     = 0.45};

      // Without a previous surface, the first sphere, of radius 0.225, finds it
      PreviousSurfaces previous;
      const Horizon    inner
        = findHorizon(region, blackHole, options, previous).horizons[0];
      assert(inner.found and inner.attempt == 0);
      assert(std::abs(inner.irreducibleMass - 0.710) < 0.015);

      // The horizon as the previous surface, without its coefficients, so
      // that only the spheres run, as when the search from it fails
      ahf::AHSearchOptions search;
      search.lMax             = options.lMax;
      search.interpolation    = interpolationOptions(region, options);
      search.solver.massScale = 1.0;
      search.attempts.push_back(
        {.referencePoint = {0.0, 0.0, 0.0}, .initialRadius = 0.55}
      );
      ahf::GridData grid;
      ahf::ReadGridFromPeano(region, grid);
      const ahf::AHSearchResult horizon
        = ahf::FindApparentHorizon(grid, search);
      assert(horizon.converged and horizon.horizon.has_value());
      assert(std::abs(horizon.horizon->irreducibleMass - 1.0) < 0.002);
      previous["bh0"] = *horizon.horizon;
      previous["bh0"].solver.coefficients.clear();

      // The first sphere is rejected, the next two do not converge, and the
      // last one, of radius 0.45, finds the horizon
      const Horizon found
        = findHorizon(region, blackHole, options, previous).horizons[0];
      assert(found.found);
      assert(found.attempts == 4 and found.attempt == 3);
      assert(std::abs(found.irreducibleMass - 1.0) < 0.002);
      assert(std::abs(previous.at("bh0").irreducibleMass - 1.0) < 0.002);
      std::cout << "A sphere which converges inside the horizon is rejected, "
                   "M_irr = "
                << found.irreducibleMass << " instead of "
                << inner.irreducibleMass << std::endl;
    }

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
     * In evolved binaries with a light black hole the planned common search
     * converged to an inner surface, with an irreducible mass above the ADM
     * mass, and the search from the previous surface followed it. Without a
     * previous surface the outermost one has to be found.
     */
    void testOutermostCommonSurface() {
      const Region region = makeRegion(nestedSpheres(), {0.013, 0.007, 0.0}, 0.9, 3, 8);
      const std::vector<BlackHole> blackHoles{
        {.id = "bh0", .position = {0.05, 0.0, 0.0}, .mass = 0.5},
        {.id = "bh1", .position = {-0.05, 0.0, 0.0}, .mass = 0.5}};
      PreviousSurfaces   previous;
      const SearchResult result = findHorizons(region, blackHoles, {.lMax = 2}, true, previous);
      const Horizon*     common = nullptr;
      for (const Horizon& horizon : result.horizons) {
        if (horizon.common) {
          common = &horizon;
        }
      }
      assert(common != nullptr and common->found);
      assert(std::abs(common->meanRadius - 0.676) < 0.01);
      assert(std::abs(common->irreducibleMass - 1.030) < 0.002);
      std::cout << "The common horizon is the outermost surface, M_irr = "
                << common->irreducibleMass << std::endl;
    }

    /**
     * In an evolved binary of mass ratio 4 the common surface was first found
     * right after the merger, where there is no other one. It then split, and
     * the search from the previous surface followed the inner part, whose
     * irreducible mass fell from 0.931 to 0.910, until the planned search
     * found the outer one. Here the previous surface is the inner sphere of
     * nestedSpheres() with a larger area, so the surface from it lost area,
     * and the horizon further out has to be found.
     */
    void testCommonSurfaceWhichLostArea() {
      const Region region = makeRegion(nestedSpheres(), {0.013, 0.007, 0.0}, 0.9, 3, 8);
      const SearchOptions options{.lMax = 2};
      const std::vector<BlackHole> blackHoles{
        {.id = "bh0", .position = {0.05, 0.0, 0.0}, .mass = 0.5},
        {.id = "bh1", .position = {-0.05, 0.0, 0.0}, .mass = 0.5}};
      const std::string id = ahf::MakeCommonHorizonId({"bh0", "bh1"});

      // The maximal sphere between the minimal one and the horizon
      PreviousSurfaces previous;
      {
        ahf::AHSearchOptions search;
        search.lMax              = options.lMax;
        search.interpolation     = interpolationOptions(region, options);
        search.solver.massScale  = 1.0;
        search.attempts.push_back({.referencePoint = {0.0, 0.0, 0.0}, .initialRadius = 0.45});
        ahf::GridData grid;
        ahf::ReadGridFromPeano(region, grid);
        const ahf::AHSearchResult inner = ahf::FindApparentHorizon(grid, search);
        assert(inner.converged and inner.horizon.has_value());
        assert(std::abs(inner.horizon->meanCoordinateRadius - 0.446) < 0.01);
        previous[id] = *inner.horizon;
        previous[id].area *= 1.01;
      }

      const SearchResult result = findHorizons(region, blackHoles, options, true, previous);
      const Horizon*     common = nullptr;
      for (const Horizon& horizon : result.horizons) {
        if (horizon.id == id) {
          common = &horizon;
        }
      }
      assert(common != nullptr and common->found);
      assert(std::abs(common->meanRadius - 0.676) < 0.01);
      assert(std::abs(common->irreducibleMass - 1.030) < 0.002);
      assert(std::abs(previous.at(id).meanCoordinateRadius - 0.676) < 0.01);
      std::cout << "The search looks outside a common surface which lost "
                   "area, M_irr = "
                << common->irreducibleMass << std::endl;
    }

    /**
     * The search outside a common surface starts from spheres of 1.5 and 2
     * times its largest radius, but the finder stopped at the first one which
     * converged. In wideInnerSphere() the smaller sphere converges back to
     * the inner surface, and only the larger one finds the horizon. Without a
     * previous surface the planned search lands on the inner surface, and
     * with one which lost area the search from it does.
     */
    void testLargerSphereOutsideCommonSurface() {
      const Region region = makeRegion(wideInnerSphere(), {0.013, 0.007, 0.0}, 0.9, 3, 8);
      const SearchOptions options{.lMax = 2};
      const std::vector<BlackHole> blackHoles{
        {.id = "bh0", .position = {0.05, 0.0, 0.0}, .mass = 0.5},
        {.id = "bh1", .position = {-0.05, 0.0, 0.0}, .mass = 0.5}};
      const std::string id = ahf::MakeCommonHorizonId({"bh0", "bh1"});

      PreviousSurfaces inner;
      {
        ahf::AHSearchOptions search;
        search.lMax              = options.lMax;
        search.interpolation     = interpolationOptions(region, options);
        search.solver.massScale  = 1.0;
        search.attempts.push_back({.referencePoint = {0.0, 0.0, 0.0}, .initialRadius = 0.25});
        ahf::GridData grid;
        ahf::ReadGridFromPeano(region, grid);
        const ahf::AHSearchResult surface = ahf::FindApparentHorizon(grid, search);
        assert(surface.converged and surface.horizon.has_value());
        assert(std::abs(surface.horizon->meanCoordinateRadius - 0.253) < 0.01);
        inner[id] = *surface.horizon;
        inner[id].area *= 1.01;
      }

      for (PreviousSurfaces previous : {PreviousSurfaces{}, inner}) {
        const SearchResult result = findHorizons(region, blackHoles, options, true, previous);
        const Horizon*     common = nullptr;
        for (const Horizon& horizon : result.horizons) {
          if (horizon.id == id) {
            common = &horizon;
          }
        }
        assert(common != nullptr and common->found);
        assert(std::abs(common->meanRadius - 0.610) < 0.01);
        assert(std::abs(common->irreducibleMass - 1.016) < 0.002);
        assert(std::abs(previous.at(id).meanCoordinateRadius - 0.610) < 0.01);
      }
      std::cout << "The larger sphere outside a common surface runs if the "
                   "smaller one comes back to it"
                << std::endl;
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
     * Brill-Lindquist binary of mass ratio 90 on volumes of 0.1: the light
     * puncture is no local minimum of phi on the grid, the well of the heavy
     * one is deeper all the way to it. Within half of the separation around
     * the light puncture, phi is smallest on the edge towards the heavy one,
     * which is no puncture. The light puncture jumped there and merged with
     * the heavy one. It has to keep its position.
     */
    void testUnresolvedLightPuncture() {
      const std::vector<Puncture> binary{{{0.3, 0.003, 0.0}, 0.9}, {{-0.3, 0.003, 0.0}, 0.01}};
      const Region region = makeRegion(brillLindquist(binary), {0.0, 0.0, 0.0}, 1.2, 3, 8);
      const std::vector<Point> start{binary[0].position, binary[1].position};
      std::vector<Point> tracked = trackPunctures(region, start);
      assert(distance(tracked[0], binary[0].position) < 0.5 * smallestVolume(region));
      assert(tracked[1] == start[1]);
      // Also after several collections
      for (int i = 0; i < 3; i++) {
        tracked = trackPunctures(region, tracked);
      }
      assert(tracked[1] == start[1]);
      std::cout << "An unresolved puncture keeps its position" << std::endl;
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
     * Brill-Lindquist binary of mass ratio 4 at separation 0.3. The heavier
     * black hole's horizon reaches 0.70 of the way to the lighter one, so a
     * fixed point 2/3 of the way rejected every attempt for it. The excluded
     * point of the heavier one lies 0.9 of the way, that of the lighter one
     * 0.6 of the way. Analytic M_irr: 1.065 and 0.467. With lMax 4, the
     * finder rejects the heavier one's elongated surface as aliased.
     */
    void testHorizonsOfUnequalMasses() {
      const std::vector<Puncture> binary{{{0.07, 0.003, 0.0}, 0.8}, {{-0.23, 0.003, 0.0}, 0.2}};
      const Region region = makeRegion(brillLindquist(binary), {-0.03, 0.0, 0.0}, 0.75, 3, 20);
      const std::vector<BlackHole> blackHoles{
        {.id = "bh0", .position = binary[0].position, .mass = 0.8},
        {.id = "bh1", .position = binary[1].position, .mass = 0.2}};
      PreviousSurfaces   previous;
      const SearchResult result = findHorizons(region, blackHoles, {.lMax = 6}, false, previous);

      const double expected[] = {1.065, 0.467};
      const double reach[]    = {0.70, 0.13};
      for (int i = 0; i < 2; i++) {
        const Horizon& horizon = result.horizons[i];
        assert(horizon.id == blackHoles[i].id and horizon.found);
        assert(std::abs(horizon.irreducibleMass - expected[i]) < 0.01 * expected[i]);
        const Point& other = binary[1 - i].position;
        const double towards = ahf::SurfaceRadiusTowards(previous.at(horizon.id), {other[0], other[1], other[2]});
        assert(std::abs(towards / distance(horizon.centre, other) - reach[i]) < 0.03);
      }
      // With lMax 4, the output says why the heavier one was not found
      PreviousSurfaces   coarse;
      const SearchResult aliased = findHorizons(region, blackHoles, {.lMax = 4}, false, coarse);
      assert(not aliased.horizons[0].found and aliased.horizons[1].found);
      assert(aliased.message.starts_with("bh0: converged (rejected: relative expansion error"));
      assert(aliased.message.find("bh1:") == std::string::npos);
      std::cout << "The horizons of a binary of mass ratio 4 are found, M_irr = "
                << result.horizons[0].irreducibleMass << " and "
                << result.horizons[1].irreducibleMass << std::endl;
    }

    /**
     * Brill-Lindquist binary of mass ratio 4 at separation 0.3, as in
     * testHorizonsOfUnequalMasses(), with volumes of 0.0625. The finder does
     * not resolve the horizon of the lighter black hole, so it plans no
     * common search from the individual horizons, and the common horizon of
     * evolved binaries of mass ratios 3, 4 and 10 was never found. The pair
     * has to be asked for, as the punctures are close, and the common horizon
     * found. Its M_irr is at most the ADM mass 1.
     */
    void testCommonHorizonOfUnresolvedLightBlackHole() {
      const std::vector<Puncture> binary{{{0.07, 0.003, 0.0}, 0.8}, {{-0.23, 0.003, 0.0}, 0.2}};
      const Region region = makeRegion(brillLindquist(binary), {-0.03, 0.0, 0.0}, 0.75, 3, 8);
      const std::vector<BlackHole> blackHoles{
        {.id = "bh0", .position = binary[0].position, .mass = 0.8},
        {.id = "bh1", .position = binary[1].position, .mass = 0.2}};
      PreviousSurfaces   previous;
      const SearchResult result = findHorizons(region, blackHoles, {.lMax = 6}, false, previous);

      assert(result.horizons.size() == 3);
      assert(result.horizons[0].found and not result.horizons[1].found);
      const Horizon& common = result.horizons[2];
      assert(common.id == "common[bh0+bh1]" and common.found);
      assert(common.irreducibleMass > 0.95 and common.irreducibleMass < 1.0 * 1.01);
      std::cout << "The common horizon of a binary with an unresolved light "
                   "black hole is found, M_irr = "
                << common.irreducibleMass << std::endl;
    }

    /**
     * Review issue: with three black holes, the finder names the common
     * horizon of a merged black hole and another one after their ids, e.g.
     * common[bh2+common[bh0+bh1]], but the black hole of all three punctures
     * is common[bh0+bh1+bh2]. Both have to be the same id.
     */
    void testCommonHorizonIds() {
      assert(commonHorizonId({"bh0", "bh1"}) == "common[bh0+bh1]");
      assert(commonHorizonId({"bh1", "bh0"}) == "common[bh0+bh1]");
      assert(commonHorizonId({"common[bh0+bh1]", "bh2"}) == "common[bh0+bh1+bh2]");
      assert(commonHorizonId({"bh2", "common[bh0+bh1]"}) == "common[bh0+bh1+bh2]");
      assert(commonHorizonId({"common[bh1+bh3]", "common[bh0+bh2]"}) == "common[bh0+bh1+bh2+bh3]");
      const std::vector<Point> positions{{0.0, 0.0, 0.0}, {0.01, 0.0, 0.0}, {0.02, 0.0, 0.0}, {1.0, 0.0, 0.0}};
      const std::vector<double> masses{0.25, 0.25, 0.25, 0.25};
      const std::vector<BlackHole> two = blackHolesOfGroups({{0, 1}, {2}}, positions, masses);
      const std::vector<BlackHole> one = blackHolesOfGroups({{0, 1, 2}}, positions, masses);
      assert(commonHorizonId({two[0].id, two[1].id}) == one[0].id);

      // A catalogue entry of the finder enters the output with that id
      ahf::AHCommonHorizonCatalogueEntry entry = commonEntry(true, Status::FullyValidated);
      entry.memberIds = {"bh2", "common[bh0+bh1]"};
      entry.id        = ahf::MakeCommonHorizonId(entry.memberIds);
      assert(entry.id != one[0].id);
      PreviousSurfaces previous;
      const Horizon    horizon = commonHorizon(entry);
      recordHorizon(horizon, *entry.search.horizon, previous);
      assert(horizon.id == one[0].id and previous.contains(one[0].id));
      std::cout << "Common horizons have the ids of their punctures" << std::endl;
    }

    /**
     * Two merged punctures and a third black hole, searched twice: the
     * second search also starts from the common horizon of all three, which
     * the first one stored as common[bh0+bh1+bh2]
     */
    void testCommonHorizonOfMergedBlackHole() {
      const std::vector<Puncture> punctures{
        {{0.02, 0.003, 0.0}, 0.3}, {{0.0, 0.003, 0.0}, 0.3}, {{0.01, 0.303, 0.0}, 0.4}};
      const Region region = makeRegion(brillLindquist(punctures), {0.0, 0.1, 0.0}, 1.2, 3, 16);
      const std::vector<BlackHole> blackHoles = blackHolesOfGroups(
        {{0, 1}, {2}},
        {punctures[0].position, punctures[1].position, punctures[2].position},
        {0.3, 0.3, 0.4}
      );
      const std::string all = "common[bh0+bh1+bh2]";
      const SearchOptions options{.lMax = 4};
      PreviousSurfaces    previous;
      const auto commonOfAll = [&](const SearchResult& result) {
        const Horizon* found = nullptr;
        for (const Horizon& horizon : result.horizons) {
          assert(horizon.id.find("common[", 1) == std::string::npos);
          if (horizon.id == all) {
            assert(found == nullptr);
            found = &horizon;
          }
        }
        assert(found != nullptr and found->found);
        return *found;
      };
      const Horizon first = commonOfAll(findHorizons(region, blackHoles, options, true, previous));
      assert(previous.contains(all));
      const Horizon second = commonOfAll(findHorizons(region, blackHoles, options, true, previous));
      // Found by the search from the previous surface, after the planned one
      assert(second.attempt > first.attempt);
      assert(std::abs(second.irreducibleMass - first.irreducibleMass) < 1e-4);
      std::cout << "The common horizon of a merged black hole and a third one is "
                   "followed from its surface, M_irr = "
                << second.irreducibleMass << std::endl;
    }

    /**
     * Review issue: a black hole without an individual horizon, but inside a
     * found common horizon, does not grow the box
     */
    void testCoveredByCommonHorizon() {
      const std::vector<BlackHole> blackHoles{
        {.id = "bh0", .position = {0.1, 0.0, 0.0}, .mass = 0.5},
        {.id = "bh1", .position = {-0.1, 0.0, 0.0}, .mass = 0.5},
        {.id = "bh2", .position = {2.0, 0.0, 0.0}, .mass = 0.5}};
      Horizon common{.id = "common[bh0+bh1]", .common = true, .found = true, .centre = {0.0, 0.0, 0.0}, .maxRadius = 0.5};
      const Horizon third{.id = "bh2", .found = true, .centre = {2.0, 0.0, 0.0}, .maxRadius = 0.25};
      const double  support = 0.1;
      const double  covered = requestedHalfWidth({common, third}, blackHoles, {1.0, 0.0, 0.0}, 4.0, support, 0.0, 0.0);
      assert(std::abs(covered - halfWidthFor(common, {1.0, 0.0, 0.0}, support, 0.0, 0.0)) < Tolerance);
      assert(covered < 4.0);
      // Not found, or not around bh1: the box grows
      common.found = false;
      assert(requestedHalfWidth({common, third}, blackHoles, {1.0, 0.0, 0.0}, 4.0, support, 0.0, 0.0) >= 5.0);
      common.found = true;
      common.id    = "common[bh0+bh2]";
      assert(requestedHalfWidth({common, third}, blackHoles, {1.0, 0.0, 0.0}, 4.0, support, 0.0, 0.0) >= 5.0);
      // A merged black hole is covered by a common horizon of its punctures
      // and more
      const std::vector<BlackHole> merged{
        {.id = "common[bh0+bh1]", .position = {0.0, 0.0, 0.0}, .mass = 1.0},
        {.id = "bh2", .position = {0.3, 0.0, 0.0}, .mass = 0.5}};
      common.id = "common[bh0+bh1+bh2]";
      assert(requestedHalfWidth({common}, merged, {0.0, 0.0, 0.0}, 4.0, support, 0.0, 0.0) < 4.0);
      std::cout << "A black hole inside a common horizon counts as found"
                << std::endl;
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
      // Found by the search from the previous surface, after the planned one
      assert(again->attempt > common->attempt);
      assert(std::abs(again->irreducibleMass - common->irreducibleMass) < 1e-4);
      std::cout << "The common horizon of a Brill-Lindquist binary of mass 0.6 "
                   "is validated, M_irr = "
                << common->irreducibleMass << ", and followed from its surface"
                << std::endl;
    }
  } // namespace
} // namespace exagrype::horizons::tests::search


int main(int argc, char** argv) {
  using namespace exagrype::horizons::tests::search;
  const std::vector<std::string> selected(argv + 1, argv + argc);
  std::size_t                    ran = 0;
  std::cout << "Horizon search tests begin..." << std::endl;
  for (const auto& [name, test] : std::initializer_list<std::pair<const char*, void (*)()>>{
         {"schwarzschild-horizon", testSchwarzschildHorizon},
         {"region-without-data", testRegionWithoutData},
         {"room-around-the-horizon", testRoomAroundTheHorizon},
         {"ran-out-of-data", testRanOutOfData},
         {"margin-from-reference-point", testMarginFromReferencePoint},
         {"common-search-options", testCommonSearchOptions},
         {"common-horizon-recording", testCommonHorizonRecording},
         {"replaces-planned-common-horizon", testReplacesPlannedCommonHorizon},
         {"sphere-inside-the-horizon", testSphereInsideTheHorizon},
         {"inner-common-surface-with-larger-area", testInnerCommonSurfaceWithLargerArea},
         {"outermost-common-surface", testOutermostCommonSurface},
         {"common-surface-which-lost-area", testCommonSurfaceWhichLostArea},
         {"larger-sphere-outside-common-surface", testLargerSphereOutsideCommonSurface},
         {"requested-half-width", testRequestedHalfWidth},
         {"merge-close-groups", testMergeCloseGroups},
         {"track-and-group", testTrackAndGroup},
         {"unresolved-light-puncture", testUnresolvedLightPuncture},
         {"brill-lindquist-binary", testBrillLindquistBinary},
         {"no-individual-next-to-the-other-puncture", testNoIndividualNextToTheOtherPuncture},
         {"horizons-of-unequal-masses", testHorizonsOfUnequalMasses},
         {"common-horizon-ids", testCommonHorizonIds},
         {"covered-by-common-horizon", testCoveredByCommonHorizon},
         {"common-horizon-of-merged-black-hole", testCommonHorizonOfMergedBlackHole},
         {"common-horizon-of-unresolved-light-black-hole", testCommonHorizonOfUnresolvedLightBlackHole}}) {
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
    std::cerr << "Unknown test name, see the list in main()" << std::endl;
    return 1;
  }
  std::cout << "All horizon search tests completed." << std::endl;
  return 0;
}
