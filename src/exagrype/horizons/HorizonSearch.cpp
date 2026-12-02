// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "HorizonSearch.h"

#include "exagrype/ahf/ah-search.h"
#include "exagrype/ahf/common-horizon-search.h"
#include "exagrype/ahf/harmonics.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <limits>
#include <stdexcept>


namespace {
  namespace ahf = ::exahype2::ccz4::ahf;

  using ::exagrype::horizons::Horizon;
  using ::exagrype::horizons::Point;
  using ::exagrype::horizons::Region;
  using ::exagrype::horizons::SearchOptions;

  ahf::CartesianToSurfaceOptions interpolation(
    const Region&        region,
    const SearchOptions& options
  ) {
    ahf::CartesianToSurfaceOptions result;
    result.method = ahf::CartesianToSurfaceMethod::RadiusWeightedPolynomial;
    result.polynomialDegree = options.polynomialDegree;
    result.supportRadius    = options.supportInVolumes
                           * ::exagrype::horizons::smallestVolume(region);
    result.rankToleranceMultiplier = 64.0;
    result.allowOrderReduction     = false;
    return result;
  }

  ahf::GridData toGridData(const Region& region, std::size_t& skipped) {
    ahf::GridData grid;
    skipped = ahf::ReadGridFromPeano(region, grid);
    if (grid.numberOfPoints() == 0) {
      throw std::runtime_error("no usable points");
    }
    return grid;
  }

  ahf::ReferencePoint toReferencePoint(const Point& p) {
    return {p[0], p[1], p[2]};
  }

  /** Copy a successful search of the finder into horizon */
  void fill(
    Horizon&                   horizon,
    const ahf::AHFinderResult& result,
    std::size_t                successfulAttempt
  ) {
    horizon.found      = true;
    horizon.attempt    = static_cast<int>(successfulAttempt);
    horizon.iterations = result.solver.iterations;
    horizon.centre     = {
      result.referencePoint.x,
      result.referencePoint.y,
      result.referencePoint.z};
    horizon.minRadius       = result.minRadius;
    horizon.meanRadius      = result.meanRadius;
    horizon.maxRadius       = result.maxRadius;
    horizon.area            = result.area;
    horizon.irreducibleMass = result.irreducibleMass;
    horizon.maxAbsExpansion = result.maxAbsExpansion;
    horizon.residual        = result.spectralResidualInfinityNorm;
  }

  double secondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::
      duration<double>(std::chrono::steady_clock::now() - start)
        .count();
  }
} // namespace


exagrype::horizons::SearchResult exagrype::horizons::findHorizon(
  const Region&        region,
  const BlackHole&     blackHole,
  const SearchOptions& options,
  PreviousSurfaces&    previous
) {
  SearchResult result;
  Horizon      horizon{.id = blackHole.id};
  const auto   start = std::chrono::steady_clock::now();
  try {
    const ahf::GridData grid = toGridData(region, result.skipped);
    result.points            = grid.numberOfPoints();

    ahf::AHSearchOptions search;
    search.lMax                 = options.lMax;
    search.interpolation        = interpolation(region, options);
    search.solver.tolerance     = options.tolerance;
    search.solver.massScale     = blackHole.mass;
    search.solver.maxIterations = options.maxIterations;

    const ahf::ReferencePoint centre = toReferencePoint(blackHole.position);
    const std::size_t modes = ahf::BuildSpectralBasis(options.lMax).nModes;
    const auto        old   = previous.find(blackHole.id);
    const bool        hasPrevious = old != previous.end();
    if (hasPrevious and old->second.solver.coefficients.size() == modes) {
      search.attempts.push_back(
        {.referencePoint      = centre,
         .initialRadius       = old->second.meanRadius,
         .initialCoefficients = old->second.solver.coefficients}
      );
      search.attempts.push_back(ahf::MakePreviousSurfaceAttempt(old->second));
    }
    for (double factor : {0.5, 0.8, 0.35, 1.0}) {
      search.attempts.push_back(
        {.referencePoint = centre, .initialRadius = factor * blackHole.mass}
      );
    }
    horizon.attempts = static_cast<int>(search.attempts.size());

    const ahf::AHSearchResult found = ahf::FindApparentHorizon(grid, search);
    if (found.converged and found.horizon.has_value()) {
      fill(horizon, *found.horizon, found.successfulAttempt);
      previous[blackHole.id] = *found.horizon;
    } else {
      for (const ahf::AHSearchAttemptResult& attempt : found.attempts) {
        if (not result.message.empty()) {
          result.message += " | ";
        }
        result.message += attempt.result.solver.message;
      }
    }
  } catch (const std::exception& error) {
    result.message = error.what();
  }
  result.seconds = secondsSince(start);
  result.horizons.push_back(horizon);
  return result;
}


exagrype::horizons::SearchResult exagrype::horizons::findHorizons(
  const Region&                 region,
  const std::vector<BlackHole>& blackHoles,
  const SearchOptions&          options,
  bool                          tryCommonAlways,
  PreviousSurfaces&             previous
) {
  SearchResult result;
  const auto   start = std::chrono::steady_clock::now();
  try {
    const ahf::GridData grid = toGridData(region, result.skipped);
    result.points            = grid.numberOfPoints();

    ahf::AHCommonHorizonSearchOptions search;
    const std::size_t modes     = ahf::BuildSpectralBasis(options.lMax).nModes;
    double            totalMass = 0.0;
    for (const BlackHole& blackHole : blackHoles) {
      const ahf::ReferencePoint centre = toReferencePoint(blackHole.position);
      ahf::AHPhysicalBlackHole  hole{
         .id               = blackHole.id,
         .mass             = blackHole.mass,
         .physicalPosition = centre};
      const auto old         = previous.find(blackHole.id);
      const bool hasPrevious = old != previous.end();
      if (hasPrevious and old->second.solver.coefficients.size() == modes) {
        hole.attempts.push_back(
          {.referencePoint      = centre,
           .initialRadius       = old->second.meanRadius,
           .initialCoefficients = old->second.solver.coefficients}
        );
      }
      for (double factor : {0.4, 0.25, 0.6, 1.0}) {
        hole.attempts.push_back(
          {.referencePoint = centre, .initialRadius = factor * blackHole.mass}
        );
      }
      search.blackHoles.push_back(hole);
      totalMass += blackHole.mass;
    }
    search.candidates.unconditionalAllBlackHoles  = tryCommonAlways;
    search.validation.pointwiseExpansionTolerance = 1.0e-4;
    search.lMax                                   = options.lMax;
    search.interpolation        = interpolation(region, options);
    search.solver.tolerance     = options.tolerance;
    search.solver.massScale     = totalMass;
    search.solver.maxIterations = std::max(options.maxIterations, 40);

    const ahf::AHHorizonCatalogue catalogue = ahf::FindApparentHorizons(
      grid,
      search
    );

    for (const ahf::AHHorizonTargetResult& target :
         catalogue.individuals.targets) {
      Horizon horizon{
        .id       = target.id,
        .attempts = static_cast<int>(target.attempts.size())};
      if (target.converged and target.horizon.has_value()) {
        fill(horizon, *target.horizon, target.successfulAttempt);
        previous[target.id] = *target.horizon;
      }
      result.horizons.push_back(horizon);
    }
    for (const ahf::AHCommonHorizonCatalogueEntry& common :
         catalogue.commonHorizons) {
      Horizon horizon{
        .id       = common.id,
        .common   = true,
        .attempts = static_cast<int>(common.search.attempts.size())};
      if (common.search.converged and common.search.horizon.has_value()) {
        fill(horizon, *common.search.horizon, common.search.successfulAttempt);
        previous[common.id] = *common.search.horizon;
      }
      switch (common.validation.status) {
      case ahf::AHCommonHorizonValidationStatus::FullyValidated:
        horizon.validation = "fully-validated";
        break;
      case ahf::AHCommonHorizonValidationStatus::ProvisionallyValidated:
        horizon.validation = "provisionally-validated";
        break;
      case ahf::AHCommonHorizonValidationStatus::Rejected:
        horizon.validation = "rejected";
        break;
      }
      result.horizons.push_back(horizon);
    }
  } catch (const std::exception& error) {
    result.message = error.what();
  }
  result.seconds = secondsSince(start);
  return result;
}


double exagrype::horizons::dataMargin(
  const Region& region,
  const Point&  centre,
  double        maxRadius,
  double        support
) {
  Point lower = {
    std::numeric_limits<double>::infinity(),
    std::numeric_limits<double>::infinity(),
    std::numeric_limits<double>::infinity()};
  Point upper = {-lower[0], -lower[1], -lower[2]};
  for (const Patch& patch : region.patches) {
    for (int d = 0; d < 3; d++) {
      lower[d] = std::min(lower[d], patch.offset[d]);
      upper[d] = std::max(upper[d], patch.offset[d] + patch.size);
    }
  }
  double margin = std::numeric_limits<double>::infinity();
  for (int d = 0; d < 3; d++) {
    margin = std::min({margin, centre[d] - lower[d], upper[d] - centre[d]});
  }
  return margin - maxRadius - support;
}


bool exagrype::horizons::
  needsMoreData(const SearchResult& result, double margin, double minMargin) {
  if (not result.horizons.empty() and result.horizons[0].found) {
    return margin < minMargin;
  }
  return result.message.find("leaves the sampled domain") != std::string::npos
         or result.message.find("outside the sampled") != std::string::npos;
}


double exagrype::horizons::halfWidthFor(
  const Horizon& horizon,
  const Point&   boxCentre,
  double         support,
  double         motion,
  double         minMargin
) {
  double extent = 0.0;
  for (int d = 0; d < 3; d++) {
    extent = std::max(extent, std::abs(horizon.centre[d] - boxCentre[d]));
  }
  return extent + 1.3 * horizon.maxRadius + support + motion + minMargin;
}
