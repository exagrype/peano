#ifndef APPARENT_HORIZON_FINDER_SPECTRAL_SOLVER_H_
#define APPARENT_HORIZON_FINDER_SPECTRAL_SOLVER_H_

#include <functional>
#include <span>
#include <string>
#include <vector>

#include "harmonics.h"

namespace exahype2::ccz4::ahf {

/**
 * Residual R(a): the spherical-harmonic coefficients of the expansion Theta for a
 * given coefficient vector a. Injected into the Newton solve so the same solver
 * serves grid-backed residuals (synthesize -> interpolate -> AssembleGlobalMatrix)
 * and analytic residuals used in tests.
 */
using SpectralResidual = std::function<std::vector<double>(const std::vector<double>&)>;

/** Result of preparing the data used by a group of residual evaluations.
 * Changed means residuals computed before the call must be recomputed;
 * Rejected must leave the previous data usable. Preparation is called once
 * for all Jacobian perturbations and separately for line-search trials.
 */
enum class ResidualPreparationStatus { Ready, Changed, Rejected };
struct ResidualPreparationResult {
  ResidualPreparationStatus status = ResidualPreparationStatus::Ready;
  std::string message;
};
using SpectralResidualPreparation = std::function<ResidualPreparationResult(
  std::span<const std::vector<double>>)>;

/**
 * Parameters for the damped Newton solve.
 */
struct ProcedureTiming;

struct SpectralNewtonOptions {
  double tolerance = 1.0e-10;            ///< convergence threshold on ||R||_inf
  double massScale = 1.0;               ///< effective tolerance = tolerance / massScale
  int maxIterations = 40;
  double finiteDifferenceStep = 1.0e-6;  ///< relative step for the Jacobian
  int maxLineSearchSteps = 20;
  double maxRadiusFactor = 6.0;         ///< runaway cap on max(h) as a multiple of the initial mean radius
  bool recordIterationHistory = false;  ///< populate SpectralNewtonResult::iterationHistory
  /**
   * Not used by the Newton iteration: the horizon searches (AHSearch) reject a
   * converged surface whose AHFinderResult::relativeExpansionError exceeds
   * it, and try their next attempt. Newton only zeroes the projection of
   * Theta at the collocation points, so it can also converge to a surface
   * that aliasing makes look like a horizon; between the points such a
   * surface has |Theta| comparable to that of a sphere. On analytic
   * horizons with lMax >= 4 the error stayed below 0.13 on physical surfaces
   * and above 0.55 on aliased ones. Infinity disables the check.
   */
  double maxRelativeExpansionError = 0.3;
  ProcedureTiming* timing = nullptr; ///< Optional caller-owned timing accumulator.
  /** Maximum data-update restarts of a single Newton step. */
  std::size_t maxPreparationRestarts = 64;
};

/**
 * One state of the Newton solver, recorded only when
 * SpectralNewtonOptions::recordIterationHistory is set.
 * Introduced for plotting, but stays since it might be useful for other
 * purposes.
 *
 * Entry 0 is the initial guess; entry k is the iterate accepted by the line
 * search in iteration k. An iterate is recorded before the star-shaped guard
 * runs, so a run that diverges still carries the offending surface.
 */
struct SpectralNewtonIterate {
  int    iteration            = 0; ///< 0 for the initial guess
  double residualNormInfinity = 0.0;
  double residualNormTwo      = 0.0;
  double damping = 1.0; ///< line-search lambda; 1.0 for the initial guess
  std::vector<double> coefficients;
  std::vector<double> h; ///< synthesised radius at the basis collocation points
};

/**
 * Why the Newton solver stopped, for callers that react to the cause. message
 * says the same in words.
 */
enum class SpectralNewtonStop {
  Converged,
  /** SolvePDEforAH: a collocation point of the initial surface lies outside
   *  the sampled domain, so Newton did not start */
  InitialGuessOutsideData,
  /** The residual of the initial surface is not finite, or, on the shell
   *  route, the shell around it could not be built */
  InitialGuessNotEvaluable,
  /** The linear solve of a Newton step failed */
  LinearSolveFailed,
  /** No surface of a Newton step could be evaluated, e.g. because the step
   *  took it, with the interpolation support, out of the data, or because the
   *  shell could not be extended to it */
  NoEvaluableTrialSurface,
  /** The trial surfaces could be evaluated, but none reduced the residual */
  NoDescent,
  /** h left the star-shaped range, see SpectralNewtonOptions::maxRadiusFactor */
  LeftValidRange,
  /** Newton restarted a step more than maxPreparationRestarts times, because
   *  the data it was computed from kept changing */
  DataChangedTooOften,
  MaxIterations
};

/**
 * Outcome of the Newton solver.
 */
struct SpectralNewtonResult {
  std::vector<double> coefficients;
  bool converged = false;
  int iterations = 0;
  std::vector<double> residualHistory;  ///< ||R||_inf per iteration
  std::string message;
  SpectralNewtonStop stop = SpectralNewtonStop::MaxIterations;
  /// Per-iteration record; empty unless
  /// SpectralNewtonOptions::recordIterationHistory.
  std::vector<SpectralNewtonIterate> iterationHistory;
  std::size_t shellRebuilds = 0;
  std::size_t shellRejectedUpdates = 0;
  std::string lastShellUpdateFailure;
};

/**
 * Damped Newton-Raphson solve of the spectral apparent-horizon equations R(a) = 0.
 *
 * Each step builds a dense Jacobian J_pq = dR_p/da_q by central finite differences
 * over the coefficients, solves J delta a = -R by LU, and applies a backtracking
 * line search on ||R||_2. A physical guard rejects any step whose synthesised h
 * leaves the valid star-shaped range (h > 0 everywhere, max h below a cap set from
 * the initial guess), which catches the spurious large-radius root where Theta -> 0
 * as the surface grows without bound.
 *
 * @param basis    the spectral basis (used by the guard to synthesise h).
 * @param residual R(a); must return a vector of length initialCoefficients.size().
 * @param initialCoefficients the starting coefficient vector (e.g. a coordinate sphere).
 */
SpectralNewtonResult SolveSpectralNewton(const SpectralBasis& basis,
                                         const SpectralResidual& residual,
                                         const std::vector<double>& initialCoefficients,
                                         const SpectralNewtonOptions& options = {},
                                         const SpectralResidualPreparation& prepare = {});

}  // namespace exahype2::ccz4::ahf

#endif  // APPARENT_HORIZON_FINDER_SPECTRAL_SOLVER_H_
