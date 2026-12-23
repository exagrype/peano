// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "HorizonSearch.h"

#include "exagrype/ahf/harmonics.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>


namespace {
  namespace ahf = ::exahype2::ccz4::ahf;

  using ::exagrype::horizons::BlackHole;
  using ::exagrype::horizons::Horizon;
  using ::exagrype::horizons::Point;
  using ::exagrype::horizons::PreviousSurfaces;
  using ::exagrype::horizons::Region;
  using ::exagrype::horizons::SearchOptions;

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

  /** Copy a converged surface of the finder into horizon */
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

  std::string toString(ahf::AHCommonHorizonValidationStatus status) {
    switch (status) {
    case ahf::AHCommonHorizonValidationStatus::FullyValidated:
      return "fully-validated";
    case ahf::AHCommonHorizonValidationStatus::ProvisionallyValidated:
      return "provisionally-validated";
    case ahf::AHCommonHorizonValidationStatus::Rejected:
      return "rejected";
    }
    return "unknown";
  }

  /** Common horizon of a converged and validated (or rejected) surface */
  Horizon makeCommonHorizon(
    const std::string&                    id,
    const ahf::AHFinderResult*            surface,
    std::size_t                           successfulAttempt,
    std::size_t                           attempts,
    ahf::AHCommonHorizonValidationStatus status
  ) {
    Horizon horizon{
      .id         = id,
      .common     = true,
      .attempts   = static_cast<int>(attempts),
      .validation = toString(status)};
    if (surface != nullptr) {
      fill(horizon, *surface, successfulAttempt);
      horizon.found = status != ahf::AHCommonHorizonValidationStatus::Rejected;
    }
    return horizon;
  }

  /**
   * Why the search for a horizon failed: the solver's message of each
   * attempt, why the finder rejected a converged attempt, and why it rejected
   * a common surface
   */
  void appendMessages(
    std::string&                                    message,
    const std::string&                              id,
    const std::vector<ahf::AHSearchAttemptResult>& attempts,
    const std::vector<std::string>&                 reasons = {}
  ) {
    if (not message.empty()) {
      message += " | ";
    }
    message += id + ":";
    std::string separator = " ";
    for (const ahf::AHSearchAttemptResult& attempt : attempts) {
      message += separator + attempt.result.solver.message;
      if (not attempt.rejection.empty()) {
        message += " (rejected: " + attempt.rejection + ")";
      }
      separator = "; ";
    }
    for (const std::string& reason : reasons) {
      message += separator + reason;
      separator = "; ";
    }
  }

  /** A search for a common horizon outside the plan of the finder, and the
   * validation of its surface */
  struct CommonSearch {
    ahf::AHSearchResult             search;
    ahf::AHCommonHorizonValidation validation;
  };

  /** Search for the common horizon of blackHoles from attempts, and validate
   * the surface as the finder validates the planned ones */
  CommonSearch searchCommonHorizon(
    const ahf::GridData&                     grid,
    const std::vector<BlackHole>&            blackHoles,
    std::vector<ahf::AHSearchAttempt>        attempts,
    const ahf::AHCommonHorizonSearchOptions& options,
    const ahf::AHHorizonCatalogue&           catalogue,
    const std::string&                       failure
  ) {
    ahf::AHSearchOptions search;
    search.attempts      = std::move(attempts);
    search.lMax          = options.lMax;
    search.interpolation = options.interpolation;
    search.solver        = options.solver;
    search.solver.massScale = 0.0;
    std::map<std::string, double>    masses;
    std::vector<ahf::ReferencePoint> positions;
    for (const BlackHole& blackHole : blackHoles) {
      search.solver.massScale += blackHole.mass;
      masses[blackHole.id] = blackHole.mass;
      positions.push_back(toReferencePoint(blackHole.position));
    }

    CommonSearch result{.search = ahf::FindApparentHorizon(grid, search)};
    if (not result.search.converged or not result.search.horizon.has_value()) {
      result.validation.reasons.push_back(failure);
      return result;
    }
    std::vector<ahf::AHIndividualHorizonObservation> members;
    for (const ahf::AHHorizonTargetResult& target :
         catalogue.individuals.targets) {
      const auto mass = masses.find(target.id);
      if (mass != masses.end() and target.converged
          and target.horizon.has_value()) {
        members.push_back({target.id, mass->second, *target.horizon});
      }
    }
    result.validation = ahf::ValidateCommonHorizon(
      *result.search.horizon,
      members,
      positions,
      blackHoles.size(),
      options.validation
    );
    return result;
  }

  /** The common horizon of all black holes, searched for from its previous
   * surface */
  CommonSearch searchFromPreviousCommonHorizon(
    const ahf::GridData&                       grid,
    const std::vector<BlackHole>&              blackHoles,
    const ahf::AHFinderResult&                 previousSurface,
    const ahf::AHCommonHorizonSearchOptions&   options,
    const ahf::AHHorizonCatalogue&             catalogue
  ) {
    double totalMass = 0.0;
    Point  centre    = {0.0, 0.0, 0.0};
    for (const BlackHole& blackHole : blackHoles) {
      totalMass += blackHole.mass;
      for (int d = 0; d < 3; d++) {
        centre[d] += blackHole.mass * blackHole.position[d];
      }
    }
    for (int d = 0; d < 3; d++) {
      centre[d] /= totalMass;
    }
    return searchCommonHorizon(
      grid,
      blackHoles,
      {{.referencePoint      = toReferencePoint(centre),
        .initialRadius       = previousSurface.meanRadius,
        .initialCoefficients = previousSurface.solver.coefficients},
       ahf::MakePreviousSurfaceAttempt(previousSurface)},
      options,
      catalogue,
      "the search from the previous common surface did not converge"
    );
  }

  /** Does surface lie further out than inner? */
  bool liesOutside(
    const ahf::AHFinderResult& surface,
    const ahf::AHFinderResult& inner
  ) {
    return surface.meanCoordinateRadius
           > inner.meanCoordinateRadius * (1.0 + 1.0e-6);
  }

  /**
   * The common horizon of blackHoles, searched for from spheres of 1.5 and 2
   * times the largest radius of a common surface. The finder stops at the
   * first sphere which converges, and the sphere of 1.5 times the radius can
   * converge back to the surface or to one further in. So the larger sphere
   * runs as a search of its own unless the smaller one found a surface
   * further out. The result has the attempts of both.
   */
  CommonSearch searchOutsideCommonHorizon(
    const ahf::GridData&                     grid,
    const std::vector<BlackHole>&            blackHoles,
    const ahf::AHFinderResult&               surface,
    const ahf::AHCommonHorizonSearchOptions& options,
    const ahf::AHHorizonCatalogue&           catalogue
  ) {
    CommonSearch                            result;
    std::vector<ahf::AHSearchAttemptResult> attempts;
    for (double factor : {1.5, 2.0}) {
      result = searchCommonHorizon(
        grid,
        blackHoles,
        {{.referencePoint = surface.referencePoint,
          .initialRadius  = factor * surface.maxRadius}},
        options,
        catalogue,
        "the search outside the common surface did not converge"
      );
      if (result.search.converged) {
        result.search.successfulAttempt += attempts.size();
      }
      attempts.insert(
        attempts.end(),
        result.search.attempts.begin(),
        result.search.attempts.end()
      );
      result.search.attempts = attempts;
      if (result.search.horizon.has_value()
          and liesOutside(*result.search.horizon, surface)) {
        break;
      }
    }
    return result;
  }

  /** The punctures of a black hole or horizon id, e.g. bh0 and bh1 of
   * common[bh0+bh1] */
  std::vector<std::string> punctureIds(const std::string& id) {
    const std::string prefix = "common[";
    if (not id.starts_with(prefix) or not id.ends_with("]")) {
      return {id};
    }
    const std::string members = id.substr(
      prefix.size(),
      id.size() - prefix.size() - 1
    );
    std::vector<std::string> result;
    std::size_t              begin = 0;
    for (std::size_t end = members.find('+'); end != std::string::npos;
         end              = members.find('+', begin)) {
      result.push_back(members.substr(begin, end - begin));
      begin = end + 1;
    }
    result.push_back(members.substr(begin));
    return result;
  }

  /** Whether a found horizon is the one of the black hole or a common
   * horizon around all of its punctures */
  bool covers(const exagrype::horizons::Horizon& horizon, const std::string& blackHoleId) {
    if (not horizon.found) {
      return false;
    }
    if (horizon.id == blackHoleId) {
      return true;
    }
    const std::vector<std::string> enclosed = punctureIds(horizon.id);
    if (enclosed.size() < 2) {
      return false;
    }
    for (const std::string& puncture : punctureIds(blackHoleId)) {
      if (std::find(enclosed.begin(), enclosed.end(), puncture)
          == enclosed.end()) {
        return false;
      }
    }
    return true;
  }

  /**
   * The least area of a surface from a starting sphere, three quarters of
   * the previous surface of the black hole or zero without one. The area of a
   * horizon does not shrink, except by numerical error on the surface the
   * finder follows. A sphere which converges to a surface with far less area
   * found one inside the horizon, e.g. of a heavy black hole shortly before
   * the merger with a light one.
   */
  double minimumArea(const std::string& id, const PreviousSurfaces& previous) {
    constexpr double KeptAreaFraction = 0.75;
    const auto       old              = previous.find(id);
    if (old == previous.end() or not std::isfinite(old->second.area)) {
      return 0.0;
    }
    return KeptAreaFraction * old->second.area;
  }

  double secondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::
      duration<double>(std::chrono::steady_clock::now() - start)
        .count();
  }
} // namespace


::exahype2::ccz4::ahf::CartesianToSurfaceOptions exagrype::horizons::
  interpolationOptions(const Region& region, const SearchOptions& options) {
  ahf::CartesianToSurfaceOptions result;
  result.method = ahf::CartesianToSurfaceMethod::RadiusWeightedPolynomial;
  result.polynomialDegree = options.polynomialDegree;
  result.supportRadius    = options.supportInVolumes * smallestVolume(region);
  result.rankToleranceMultiplier = 64.0;
  result.allowOrderReduction     = false;
  // The shell is faster, but near a merger the search can converge on it to a
  // surface inside the outermost horizon.
  result.route = ahf::SurfaceInterpolationRoute::Direct;
  return result;
}


::exahype2::ccz4::ahf::AHSearchOptions exagrype::horizons::makeSearchOptions(
  const BlackHole&                      blackHole,
  const SearchOptions&                  options,
  const ahf::CartesianToSurfaceOptions& interpolation,
  const PreviousSurfaces&               previous
) {
  ahf::AHSearchOptions search;
  search.lMax                 = options.lMax;
  search.interpolation        = interpolation;
  search.solver.tolerance     = options.tolerance;
  search.solver.massScale     = blackHole.mass;
  search.solver.maxIterations = options.maxIterations;

  const ahf::ReferencePoint centre = toReferencePoint(blackHole.position);
  const std::size_t modes = ahf::BuildSpectralBasis(options.lMax).nModes;
  const auto        old   = previous.find(blackHole.id);
  if (old != previous.end() and old->second.solver.coefficients.size() == modes) {
    search.attempts.push_back(
      {.referencePoint      = centre,
       .initialRadius       = old->second.meanRadius,
       .initialCoefficients = old->second.solver.coefficients}
    );
    search.attempts.push_back(ahf::MakePreviousSurfaceAttempt(old->second));
  }
  for (double factor : {0.5, 0.8, 0.35, 1.0}) {
    search.attempts.push_back(
      {.referencePoint = centre,
       .initialRadius  = factor * blackHole.mass,
       .minimumArea    = minimumArea(blackHole.id, previous)}
    );
  }
  return search;
}


::exahype2::ccz4::ahf::AHCommonHorizonSearchOptions exagrype::horizons::
  makeCommonSearchOptions(
    const std::vector<BlackHole>&         blackHoles,
    const SearchOptions&                  options,
    bool                                  tryCommonAlways,
    const ahf::CartesianToSurfaceOptions& interpolation,
    const PreviousSurfaces&               previous
  ) {
  ahf::AHCommonHorizonSearchOptions search;
  const std::size_t modes = ahf::BuildSpectralBasis(options.lMax).nModes;
  double totalMass    = 0.0;
  double smallestMass = std::numeric_limits<double>::infinity();
  for (const BlackHole& blackHole : blackHoles) {
    const ahf::ReferencePoint centre = toReferencePoint(blackHole.position);
    ahf::AHPhysicalBlackHole  hole{
       .id               = blackHole.id,
       .mass             = blackHole.mass,
       .physicalPosition = centre};
    const auto old = previous.find(blackHole.id);
    if (old != previous.end()
        and old->second.solver.coefficients.size() == modes) {
      hole.attempts.push_back(
        {.referencePoint      = centre,
         .initialRadius       = old->second.meanRadius,
         .initialCoefficients = old->second.solver.coefficients}
      );
    }
    for (double factor : {0.4, 0.25, 0.6, 1.0}) {
      hole.attempts.push_back(
        {.referencePoint = centre,
         .initialRadius  = factor * blackHole.mass,
         .minimumArea    = minimumArea(blackHole.id, previous)}
      );
    }
    search.blackHoles.push_back(hole);
    totalMass += blackHole.mass;
    smallestMass = std::min(smallestMass, blackHole.mass);
  }
  search.candidates.unconditionalAllBlackHoles = tryCommonAlways;
  // The finder plans a common search only for two individual horizons it
  // found close together. Ask for the pair as soon as the punctures are
  // close, so the finder starts from the punctures if it misses one of the
  // individual horizons, e.g. of a light black hole the grid does not
  // resolve, or both. Close is as in its plan, with the largest radius of
  // the previous individual surface, or zero if there is none.
  const auto radius = [&](const BlackHole& blackHole) {
    const auto old = previous.find(blackHole.id);
    return old != previous.end() and std::isfinite(old->second.maxRadius)
             ? old->second.maxRadius
             : 0.0;
  };
  for (std::size_t i = 0; i < blackHoles.size(); i++) {
    for (std::size_t j = i + 1; j < blackHoles.size(); j++) {
      const BlackHole& a   = blackHoles[i];
      const BlackHole& b   = blackHoles[j];
      double           gap = 0.0;
      for (int d = 0; d < 3; d++) {
        gap += (a.position[d] - b.position[d]) * (a.position[d] - b.position[d]);
      }
      gap = std::sqrt(gap) - radius(a) - radius(b);
      if (gap <= search.candidates.searchMargin
                   + search.candidates.searchMarginPerMass * (a.mass + b.mass)) {
        search.candidates.requestedSubsets.push_back({a.id, b.id});
      }
    }
  }
  search.validation.spectralResidualTolerance  = options.tolerance
                                                / smallestMass;
  search.lMax                 = options.lMax;
  search.interpolation        = interpolation;
  search.solver.tolerance     = options.tolerance;
  search.solver.massScale     = totalMass;
  search.solver.maxIterations = std::max(options.maxIterations, 40);
  return search;
}


bool exagrype::horizons::ranOutOfData(
  const ::exahype2::ccz4::ahf::AHSearchResult& search
) {
  for (const ahf::AHSearchAttemptResult& attempt : search.attempts) {
    const ahf::SpectralNewtonStop stop = attempt.result.solver.stop;
    if (stop == ahf::SpectralNewtonStop::NoEvaluableTrialSurface) {
      return true;
    }
  }
  return false;
}


exagrype::horizons::Horizon exagrype::horizons::commonHorizon(
  const ::exahype2::ccz4::ahf::AHCommonHorizonCatalogueEntry& entry
) {
  const bool converged = entry.search.converged
                         and entry.search.horizon.has_value();
  return makeCommonHorizon(
    commonHorizonId(entry.memberIds),
    converged ? &*entry.search.horizon : nullptr,
    entry.search.successfulAttempt,
    entry.search.attempts.size(),
    entry.validation.status
  );
}


std::string exagrype::horizons::commonHorizonId(
  const std::vector<std::string>& blackHoleIds
) {
  std::vector<std::string> punctures;
  for (const std::string& id : blackHoleIds) {
    const std::vector<std::string> members = punctureIds(id);
    punctures.insert(punctures.end(), members.begin(), members.end());
  }
  return ahf::MakeCommonHorizonId(punctures);
}


void exagrype::horizons::recordHorizon(
  const Horizon&                               horizon,
  const ::exahype2::ccz4::ahf::AHFinderResult& surface,
  PreviousSurfaces&                            previous
) {
  if (horizon.found) {
    previous[horizon.id] = surface;
  }
}


bool exagrype::horizons::replacesPlannedCommonHorizon(
  ::exahype2::ccz4::ahf::AHCommonHorizonValidationStatus fromPrevious,
  double                                                 radiusFromPrevious,
  std::optional<::exahype2::ccz4::ahf::AHCommonHorizonValidationStatus>
         planned,
  double radiusPlanned
) {
  using Status = ahf::AHCommonHorizonValidationStatus;
  if (fromPrevious == Status::Rejected or not std::isfinite(radiusFromPrevious)) {
    return false;
  }
  if (not planned.has_value() or *planned == Status::Rejected
      or not std::isfinite(radiusPlanned)) {
    return true;
  }
  // Both surfaces are valid: the outer one, with a relative tolerance as
  // both may be the same surface
  return radiusPlanned <= radiusFromPrevious * (1.0 + 1.0e-6);
}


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

    const ahf::AHSearchOptions search = makeSearchOptions(
      blackHole,
      options,
      interpolationOptions(region, options),
      previous
    );
    horizon.attempts = static_cast<int>(search.attempts.size());

    const ahf::AHSearchResult found = ahf::FindApparentHorizon(grid, search);
    if (found.converged and found.horizon.has_value()) {
      fill(horizon, *found.horizon, found.successfulAttempt);
      recordHorizon(horizon, *found.horizon, previous);
    } else {
      appendMessages(result.message, blackHole.id, found.attempts);
      result.leftData = ranOutOfData(found);
    }
  } catch (const std::exception& error) {
    result.message = blackHole.id + ": " + error.what();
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

    const ahf::AHCommonHorizonSearchOptions search = makeCommonSearchOptions(
      blackHoles,
      options,
      tryCommonAlways,
      interpolationOptions(region, options),
      previous
    );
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
        recordHorizon(horizon, *target.horizon, previous);
      } else {
        appendMessages(result.message, target.id, target.attempts);
      }
      result.horizons.push_back(horizon);
    }

    // The common horizon of all black holes from its previous surface
    std::string                 allId;
    std::optional<CommonSearch> fromPrevious;
    double                      previousArea = NAN;
    if (blackHoles.size() >= 2) {
      std::vector<std::string> ids;
      for (const BlackHole& blackHole : blackHoles) {
        ids.push_back(blackHole.id);
      }
      allId                     = commonHorizonId(ids);
      const std::size_t modes   = ahf::BuildSpectralBasis(options.lMax).nModes;
      const auto        surface = previous.find(allId);
      if (surface != previous.end()
          and surface->second.solver.coefficients.size() == modes) {
        previousArea = surface->second.area;
        fromPrevious = searchFromPreviousCommonHorizon(
          grid,
          blackHoles,
          surface->second,
          search,
          catalogue
        );
      }
    }
    // Mean radius of the surface from the previous common horizon, if it
    // converged
    const auto radiusFromPrevious = [&]() {
      return fromPrevious->search.horizon.has_value()
               ? fromPrevious->search.horizon->meanCoordinateRadius
               : NAN;
    };
    const auto horizonFromPrevious = [&](std::size_t plannedAttempts) {
      const bool converged = fromPrevious->search.converged
                             and fromPrevious->search.horizon.has_value();
      Horizon horizon = makeCommonHorizon(
        allId,
        converged ? &*fromPrevious->search.horizon : nullptr,
        plannedAttempts + fromPrevious->search.successfulAttempt,
        plannedAttempts + fromPrevious->search.attempts.size(),
        fromPrevious->validation.status
      );
      return horizon;
    };

    bool allPlanned = false;
    for (const ahf::AHCommonHorizonCatalogueEntry& entry :
         catalogue.commonHorizons) {
      Horizon                    horizon = commonHorizon(entry);
      const ahf::AHFinderResult* surface = horizon.found
                                             ? &*entry.search.horizon
                                             : nullptr;
      bool followed = false;
      if (fromPrevious.has_value() and horizon.id == allId) {
        allPlanned = true;
        const std::optional<ahf::AHCommonHorizonValidationStatus> planned
          = entry.search.horizon.has_value()
              ? std::optional(entry.validation.status)
              : std::nullopt;
        if (replacesPlannedCommonHorizon(
              fromPrevious->validation.status,
              radiusFromPrevious(),
              planned,
              entry.search.horizon.has_value()
                ? entry.search.horizon->meanCoordinateRadius
                : NAN
            )) {
          horizon  = horizonFromPrevious(entry.search.attempts.size());
          surface  = &*fromPrevious->search.horizon;
          followed = true;
        } else {
          horizon.attempts += static_cast<int>(
            fromPrevious->search.attempts.size()
          );
        }
      }
      // The planned search starts from the smallest sphere around the
      // punctures and may converge to an inner common surface, which the
      // search from the previous surface would then follow. The apparent
      // horizon is the outermost surface, so search outside a planned surface
      // as long as that finds a valid surface further out. Right after the
      // merger the common surface splits into an outer one, whose area grows,
      // and an inner one, whose area shrinks. The search from the previous
      // surface follows the inner one, so search outside of a followed
      // surface which lost area too.
      constexpr std::size_t     SearchesOutside = 3;
      constexpr double          AreaTolerance   = 1.0e-3;
      std::vector<CommonSearch> outside;
      outside.reserve(SearchesOutside);
      const bool lostArea = followed
                            and surface->area
                                  < previousArea * (1.0 - AreaTolerance);
      if (horizon.found and (not followed or lostArea)) {
        std::vector<BlackHole> members;
        for (const BlackHole& blackHole : blackHoles) {
          const std::vector<std::string>& ids = entry.memberIds;
          if (std::find(ids.begin(), ids.end(), blackHole.id) != ids.end()) {
            members.push_back(blackHole);
          }
        }
        while (outside.size() < SearchesOutside) {
          const CommonSearch& next = outside.emplace_back(
            searchOutsideCommonHorizon(
              grid, members, *surface, search, catalogue
            )
          );
          const int before = horizon.attempts;
          horizon.attempts += static_cast<int>(next.search.attempts.size());
          if (not next.search.horizon.has_value()
              or next.validation.status
                   == ahf::AHCommonHorizonValidationStatus::Rejected
              or not liesOutside(*next.search.horizon, *surface)) {
            break;
          }
          horizon = makeCommonHorizon(
            horizon.id,
            &*next.search.horizon,
            before + next.search.successfulAttempt,
            horizon.attempts,
            next.validation.status
          );
          surface = &*next.search.horizon;
        }
      }
      if (horizon.found) {
        recordHorizon(horizon, *surface, previous);
      } else {
        appendMessages(
          result.message,
          horizon.id,
          entry.search.attempts,
          entry.validation.reasons
        );
      }
      result.horizons.push_back(horizon);
    }
    if (fromPrevious.has_value() and not allPlanned) {
      Horizon horizon = horizonFromPrevious(0);
      if (horizon.found) {
        recordHorizon(horizon, *fromPrevious->search.horizon, previous);
      } else {
        appendMessages(
          result.message,
          horizon.id,
          fromPrevious->search.attempts,
          fromPrevious->validation.reasons
        );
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


double exagrype::horizons::horizonDataMargin(
  const Region&  region,
  const Horizon& horizon,
  double         support
) {
  return horizon.found
           ? dataMargin(region, horizon.centre, horizon.maxRadius, support)
           : std::numeric_limits<double>::quiet_NaN();
}


bool exagrype::horizons::
  needsMoreData(const SearchResult& result, double margin, double minMargin) {
  if (not result.horizons.empty() and result.horizons[0].found) {
    return margin < minMargin;
  }
  return result.leftData;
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


double exagrype::horizons::requestedHalfWidth(
  const std::vector<Horizon>&   horizons,
  const std::vector<BlackHole>& blackHoles,
  const Point&                  boxCentre,
  double                        halfWidth,
  double                        support,
  double                        motion,
  double                        minMargin
) {
  double wanted   = 0.0;
  bool   complete = true;
  for (const BlackHole& blackHole : blackHoles) {
    bool found = false;
    for (const Horizon& horizon : horizons) {
      found = found or covers(horizon, blackHole.id);
    }
    complete = complete and found;
  }
  for (const Horizon& horizon : horizons) {
    if (horizon.found) {
      wanted = std::max(
        wanted,
        halfWidthFor(horizon, boxCentre, support, motion, minMargin)
      );
    }
  }
  if (not complete) {
    wanted = std::max(wanted, 1.25 * halfWidth);
  }
  return wanted;
}


bool exagrype::horizons::usableRegion(const Region& region) {
  const double volume = smallestVolume(region);
  return not region.patches.empty() and std::isfinite(volume) and volume > 0.0;
}


bool exagrype::horizons::mergeCloseGroups(
  std::vector<std::vector<int>>& groups,
  const std::vector<Point>&      positions,
  double                         volume
) {
  if (not std::isfinite(volume) or volume <= 0.0) {
    return false;
  }
  bool any = false;
  for (bool merged = true; merged;) {
    merged = false;
    for (std::size_t a = 0; a < groups.size() and not merged; a++) {
      for (std::size_t b = a + 1; b < groups.size() and not merged; b++) {
        const Point& p = positions[groups[a][0]];
        const Point& q = positions[groups[b][0]];
        const double gap = std::sqrt(
          (p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1])
          + (p[2] - q[2]) * (p[2] - q[2])
        );
        if (gap < 2.0 * volume) {
          groups[a].insert(groups[a].end(), groups[b].begin(), groups[b].end());
          groups.erase(groups.begin() + static_cast<std::ptrdiff_t>(b));
          merged = true;
          any    = true;
        }
      }
    }
  }
  return any;
}


std::vector<exagrype::horizons::Point> exagrype::horizons::trackPunctures(
  const Region&             region,
  const std::vector<Point>& positions
) {
  const auto distance = [](const Point& a, const Point& b) {
    return std::sqrt(
      (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1])
      + (a[2] - b[2]) * (a[2] - b[2])
    );
  };
  const double       volume = smallestVolume(region);
  std::vector<Point> result = positions;
  std::vector<bool>  lost(positions.size(), false);
  for (std::size_t i = 0; i < positions.size(); i++) {
    double closest = std::numeric_limits<double>::infinity();
    for (std::size_t j = 0; j < positions.size(); j++) {
      if (j != i) {
        closest = std::min(closest, distance(positions[i], positions[j]));
      }
    }
    const std::optional<Point> found = locatePuncture(
      region,
      positions[i],
      std::max(0.5 * closest, 2.0 * volume)
    );
    if (found.has_value()) {
      result[i] = *found;
    } else {
      lost[i] = true;
    }
  }
  if (std::find(lost.begin(), lost.end(), true) == lost.end()) {
    return result;
  }

  const std::vector<MinimumOfPhi> minima = minimaOfPhi(region);
  std::vector<bool>               taken(minima.size(), false);
  for (std::size_t m = 0; m < minima.size(); m++) {
    for (std::size_t i = 0; i < positions.size(); i++) {
      if (not lost[i]
          and distance(minima[m].position, result[i]) <= 2.0 * volume) {
        taken[m] = true;
      }
    }
  }
  while (true) {
    double      shortest = std::numeric_limits<double>::infinity();
    std::size_t puncture = 0;
    std::size_t minimum  = 0;
    for (std::size_t i = 0; i < positions.size(); i++) {
      const std::optional<double> phiThere = phiAt(region, positions[i]);
      if (not lost[i] or not phiThere.has_value()) {
        continue;
      }
      for (std::size_t m = 0; m < minima.size(); m++) {
        const double d = distance(minima[m].position, positions[i]);
        if (not taken[m] and minima[m].phi < *phiThere and d < shortest) {
          shortest = d;
          puncture = i;
          minimum  = m;
        }
      }
    }
    if (not std::isfinite(shortest)) {
      return result;
    }
    result[puncture] = minima[minimum].position;
    lost[puncture]   = false;
    taken[minimum]   = true;
  }
}


std::vector<exagrype::horizons::BlackHole> exagrype::horizons::
  blackHolesOfGroups(
    const std::vector<std::vector<int>>& groups,
    const std::vector<Point>&            positions,
    const std::vector<double>&           masses
  ) {
  std::vector<BlackHole> result;
  for (const std::vector<int>& group : groups) {
    std::vector<int> members = group;
    std::sort(members.begin(), members.end());
    BlackHole blackHole{
      .id       = "bh" + std::to_string(members[0]),
      .position = {0.0, 0.0, 0.0},
      .mass     = 0.0};
    for (int i : members) {
      blackHole.mass += masses[i];
      for (int d = 0; d < 3; d++) {
        blackHole.position[d] += positions[i][d] / members.size();
      }
    }
    if (members.size() > 1) {
      std::vector<std::string> ids;
      for (int i : members) {
        ids.push_back("bh" + std::to_string(i));
      }
      blackHole.id = ahf::MakeCommonHorizonId(ids);
    }
    result.push_back(blackHole);
  }
  return result;
}
