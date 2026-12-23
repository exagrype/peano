#include "iteration.h"

#include "initial-guess.h"
#include "interpolated-surface-residual.h"
#include "procedure-timing.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace exahype2::ccz4::ahf {
namespace {

// Owned by one solve. A replacement is constructed off to the side and
// installed only after every radial/angular sample has been reconstructed.
class ShellPreparation {
public:
  ShellPreparation(const SpectralBasis& basis,
                   const CartesianPointInterpolator& interpolator,
                   ReferencePoint referencePoint,
                   InterpolatedShell& shell)
    : _basis(basis), _interpolator(interpolator), _referencePoint(referencePoint),
      _shell(shell), _options(interpolator.options().shell) {}

  ResidualPreparationResult prepare(std::span<const std::vector<double>> coefficients) {
    double minimum = std::numeric_limits<double>::infinity();
    double maximum = 0.0;
    for (const auto& values : coefficients) {
      const auto field = Synthesize(_basis, values);
      for (double radius : field.h) {
        if (!std::isfinite(radius) || radius <= 0.0) {
          return reject("trial surface has a non-finite or non-positive radius");
        }
        minimum = std::min(minimum, radius);
        maximum = std::max(maximum, radius);
      }
    }
    if (minimum >= _shell.innerRadius && maximum <= _shell.outerRadius) {
      return {};
    }
    if (_rebuilds >= _options.maxRebuilds) {
      return reject("shell rebuild limit reached");
    }

    const double requiredInner = std::min(minimum, _shell.innerRadius);
    const double requiredOuter = std::max(maximum, _shell.outerRadius);
    // A little extra space avoids repeatedly rebuilding for adjacent trials.
    const double margin = std::max(0.02, std::min(0.1, _options.relativeMargin));
    const double paddedInner = minimum < _shell.innerRadius
      ? minimum * (1.0 - margin) : _shell.innerRadius;
    const double paddedOuter = maximum > _shell.outerRadius
      ? maximum * (1.0 + margin) : _shell.outerRadius;

    std::string failure;
    if (rebuild(paddedInner, paddedOuter, minimum, maximum, failure)
        || ((paddedInner != requiredInner || paddedOuter != requiredOuter)
            && rebuild(requiredInner, requiredOuter, minimum, maximum, failure))) {
      ++_rebuilds;
      return {ResidualPreparationStatus::Changed, {}};
    }
    return reject("shell expansion failed: " + failure);
  }

  std::size_t rebuilds() const { return _rebuilds; }
  std::size_t rejectedUpdates() const { return _rejectedUpdates; }
  const std::string& lastFailure() const { return _lastFailure; }

private:
  ResidualPreparationResult reject(std::string message) {
    ++_rejectedUpdates;
    _lastFailure = std::move(message);
    return {ResidualPreparationStatus::Rejected, _lastFailure};
  }

  bool rebuild(double inner, double outer, double minimum, double maximum,
               std::string& failure) {
    const double intervals = std::ceil((outer - inner) / _shell.radialSpacing);
    if (!std::isfinite(intervals) || intervals < 3.0
        || intervals > static_cast<double>(_options.maxRadialPointCount - 1)
        || intervals >= static_cast<double>(std::numeric_limits<std::size_t>::max() / 2)) {
      failure = "maximum radial point count exceeded";
      return false;
    }
    ShellGridOptions settings = _options;
    settings.innerRadius = inner;
    settings.outerRadius = outer;
    settings.radialPointCount = static_cast<std::size_t>(intervals) + 1;
    const auto angle = _shell.angularSamples.front();
    const AHGuess extent{.points = {{minimum, angle.rho, angle.sigma},
                                    {maximum, angle.rho, angle.sigma}}};
    try {
      InterpolatedShell replacement;
      InterpolateFromCartesianToShell(_interpolator, extent, _referencePoint,
                                      replacement, _shell.angularSamples, settings);
      _shell = std::move(replacement);
      return true;
    } catch (const std::exception& error) {
      failure = error.what();
      return false;
    }
  }

  const SpectralBasis& _basis;
  const CartesianPointInterpolator& _interpolator;
  ReferencePoint _referencePoint;
  InterpolatedShell& _shell;
  ShellGridOptions _options;
  std::size_t _rebuilds = 0;
  std::size_t _rejectedUpdates = 0;
  std::string _lastFailure;
};

}  // namespace

SpectralNewtonResult SolvePDEforAH(
  const SpectralBasis& basis,
  const CartesianPointInterpolator& interpolator,
  const ReferencePoint& referencePoint,
  double initialRadius,
  const SpectralNewtonOptions& options,
  InterpolatedShell* shellOutput
) {
  if (!std::isfinite(initialRadius) || initialRadius <= 0.0) {
    throw std::invalid_argument(
      "SolvePDEforAH: initialRadius must be finite and strictly positive"
    );
  }

  const std::vector<double> initialCoefficients =
    MakeSphericalInitialCoefficients(basis, initialRadius);

  return SolvePDEforAH(
    basis, interpolator, referencePoint, initialCoefficients, options, shellOutput);
}

SpectralNewtonResult SolvePDEforAH(
  const SpectralBasis& basis,
  const CartesianPointInterpolator& interpolator,
  const ReferencePoint& referencePoint,
  const std::vector<double>& initialCoefficients,
  const SpectralNewtonOptions& options,
  InterpolatedShell* shellOutput
) {
  detail::ScopedSeconds solveTimer(options.timing ? &options.timing->solvePDESeconds : nullptr);
  if (shellOutput) *shellOutput = {};
  if (initialCoefficients.size() != basis.nModes) {
    throw std::invalid_argument(
      "SolvePDEforAH: initial coefficient count must equal basis.nModes");
  }
  const SynthesizedField field = Synthesize(basis, initialCoefficients);
  for (std::size_t p = 0; p < basis.nPoints; ++p) {
    if (!std::isfinite(field.h[p]) || field.h[p] <= 0.0) {
      throw std::invalid_argument(
        "SolvePDEforAH: synthesized initial radius at point " +
        std::to_string(p) + " must be finite and strictly positive");
    }
  }

  if (interpolator.options().route == SurfaceInterpolationRoute::Shell
      && !interpolator.hasCurrentGridCoordinates()) {
    SpectralNewtonResult rejected;
    rejected.coefficients = initialCoefficients;
    rejected.message = "SolvePDEforAH: grid coordinates changed; rebuild the Cartesian interpolator";
    rejected.stop = SpectralNewtonStop::InitialGuessNotEvaluable;
    return rejected;
  }

  // Reject an initial surface the data cannot cover before spending a Newton
  // solve on it. Without this the interpolator fails at every collocation
  // point, the residual is non-finite from the first evaluation, and the
  // failure surfaces far from its cause.
  {
    for (std::size_t p = 0; p < basis.nPoints; ++p) {
      const AHGuessPoint   guessPoint{field.h[p], basis.rho[p], basis.sigma[p]};
      const GridCoordinate target = SurfacePointToCartesian(
        guessPoint,
        referencePoint
      );
      if (!interpolator.coversTarget(target)) {
        const GridCoordinate low  = interpolator.domainMinimum();
        const GridCoordinate high = interpolator.domainMaximum();
        std::ostringstream   message;
        message
          << "SolvePDEforAH: the initial guess leaves the sampled domain. "
          << "Reference point (" << referencePoint.x << ", " << referencePoint.y
          << ", " << referencePoint.z
          << ") with its initial spectral surface puts collocation point "
          << p << " at (" << target.x << ", "
          << target.y << ", " << target.z << "), outside the sampled bounds ["
          << low.x << ", " << high.x << "] x [" << low.y << ", " << high.y
          << "] x [" << low.z << ", " << high.z
          << "]. Move the reference point towards the data or reduce the "
             "initial surface.";
        // Reported, not thrown: an unreachable initial guess is a statement
        // about the data and the guess, not a bug, and callers that search over
        // candidate reference points must be able to try the next one without
        // unwinding. Contrast initialRadius above, which is a precondition
        // violation and does throw.
        SpectralNewtonResult rejected;
        rejected.coefficients = initialCoefficients;
        rejected.converged    = false;
        rejected.iterations   = 0;
        rejected.message      = message.str();
        rejected.stop         = SpectralNewtonStop::InitialGuessOutsideData;
        return rejected;
      }
    }
  }
  if (interpolator.options().route == SurfaceInterpolationRoute::Direct) {
    const SpectralResidual residual = detail::MakeInterpolatedSurfaceResidual(
      basis, interpolator, referencePoint);
    return SolveSpectralNewton(basis, residual, initialCoefficients, options);
  }

  AHGuess initialGuess;
  initialGuess.points.reserve(basis.nPoints);
  for (std::size_t p = 0; p < basis.nPoints; ++p) {
    initialGuess.points.push_back({field.h[p], basis.rho[p], basis.sigma[p]});
  }
  InterpolatedShell shell;
  try {
    InterpolateFromCartesianToShell(interpolator, initialGuess, referencePoint,
                                    shell, {}, interpolator.options().shell);
  } catch (const std::exception& error) {
    SpectralNewtonResult rejected;
    rejected.coefficients = initialCoefficients;
    rejected.message = std::string("SolvePDEforAH: shell construction failed: ") + error.what();
    rejected.stop = SpectralNewtonStop::InitialGuessNotEvaluable;
    return rejected;
  }
  const SpectralResidual residual = detail::MakeInterpolatedSurfaceResidual(
    basis, shell, referencePoint, interpolator.options().timing);
  ShellPreparation preparation(basis, interpolator, referencePoint, shell);
  SpectralNewtonResult result = SolveSpectralNewton(
    basis, residual, initialCoefficients, options,
    [&preparation](auto batch) { return preparation.prepare(batch); });
  result.shellRebuilds = preparation.rebuilds();
  result.shellRejectedUpdates = preparation.rejectedUpdates();
  result.lastShellUpdateFailure = preparation.lastFailure();
  if (shellOutput) *shellOutput = std::move(shell);
  return result;
}

void CheckCommonHorizonOfBBH(const AHGuess& initialAHGuess,
                             const ReferencePoint& referencePoint,
                             const std::vector<double>& masses,
                             bool& enableCommonHorizon,
                             ReferencePoint& commonReferencePoint,
                             double& commonMass,
                             AHGuess& commonAHGuesses) {
  (void)initialAHGuess;
  (void)referencePoint;
  (void)masses;
  (void)enableCommonHorizon;
  (void)commonReferencePoint;
  (void)commonMass;
  (void)commonAHGuesses;
  //used in SolvePDEforAH() for pre-conditioning for binary black hole scenarios. It calculates
  //     the coordinate distance between the two reference points and compares it to the sum of
  //     the apparent horizon sizes ($h_{1,2}^{(0)}$) in the corresponding direction. If the latter
  //     is larger, we tell SolvePDEforAH() to solve AH first using the weight center of the two
  //     black holes as a reference point, and provide it with associated mass and new initial
  //     guess functions.
  // – Input: Initial AH Guess functions ($ \{h_{1,2}^{(0)}(\rho _I, \sigma _I)\}$), Reference
  //      points($\{s_1,s_2\}$), The black hole mass associated with corresponding reference
  //      points($\{M_1, M_2\}$).
  // – Output: Flag to enable common horizon search, new reference point($s_{com}$), mass
  //      scale($M_{com}$), and Initial AH Guess functions ($ \{h_{com}^{(0)}(\rho _I, \sigma _I)\}$)
}

}  // namespace exahype2::ccz4::ahf
