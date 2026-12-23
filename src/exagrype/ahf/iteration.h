#ifndef APPARENT_HORIZON_FINDER_ITERATION_H_
#define APPARENT_HORIZON_FINDER_ITERATION_H_

#include "ahf-data.h"
#include "harmonics.h"
#include "interpolation.h"
#include "spectral-solver.h"

#include <vector>

namespace exahype2::ccz4::ahf {

struct AHGuess;

/**
 * Solve one interpolation-backed apparent-horizon PDE from a spherical
 * initial guess.
 *
 * The interpolation route is selected in the interpolator's options. A shell
 * is fixed for each Jacobian; it can be expanded between evaluations, in which
 * case the current residual and Jacobian are recomputed. If an expansion fails,
 * line search can backtrack. Shells are local to a solve and are never reused
 * across attempts. Grid data must remain unchanged for the duration of a solve;
 * rebuild the interpolator if grid coordinates change between solves.
 * When supplied, shellOutput receives that shell for result reconstruction;
 * it is cleared for the direct route or if shell construction fails.
 */
SpectralNewtonResult SolvePDEforAH(
  const SpectralBasis& basis,
  const CartesianPointInterpolator& interpolator,
  const ReferencePoint& referencePoint,
  double initialRadius,
  const SpectralNewtonOptions& options = {},
  InterpolatedShell* shellOutput = nullptr
);

/** Solve from an explicit star-shaped spectral surface (e.g. a prior result). */
SpectralNewtonResult SolvePDEforAH(
  const SpectralBasis& basis,
  const CartesianPointInterpolator& interpolator,
  const ReferencePoint& referencePoint,
  const std::vector<double>& initialCoefficients,
  const SpectralNewtonOptions& options = {},
  InterpolatedShell* shellOutput = nullptr
);

/**
 * Determine whether a common-horizon search should be triggered for a binary-black-hole setup.
 */
void CheckCommonHorizonOfBBH(const AHGuess& initialAHGuess,
                             const ReferencePoint& referencePoint,
                             const std::vector<double>& masses,
                             bool& enableCommonHorizon,
                             ReferencePoint& commonReferencePoint,
                             double& commonMass,
                             AHGuess& commonAHGuesses);

}  // namespace exahype2::ccz4::ahf

#endif  // APPARENT_HORIZON_FINDER_ITERATION_H_
