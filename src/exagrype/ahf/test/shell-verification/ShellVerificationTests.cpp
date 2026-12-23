#include "../require-asserts.h"
#include "../brill-lindquist-grid.h"
#include "../../apparent-horizon-finder.h"
#include "../../interpolated-surface-residual.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace exahype2::ccz4::ahf::tests::shell_verification {
namespace {

constexpr std::array<double, NumberOfCompactFields> Base{
  3.0, 0.15, 0.08, 3.5, 0.12, 4.0,
  0.2, 0.01, 0.02, 0.25, 0.03, 0.3,
  0.4, 1.5
};
constexpr std::array<Vector3, NumberOfCompactFields> Gradient{{
  {{0.07, 0.04, -0.02}}, {{0.01, -0.02, 0.01}}, {{-0.01, 0.01, 0.02}},
  {{0.03, -0.06, 0.02}}, {{0.01, 0.02, -0.01}}, {{0.02, 0.01, 0.04}},
  {{0.02, 0.01, -0.01}}, {{0.01, -0.01, 0.0}}, {{0.0, 0.01, 0.01}},
  {{-0.02, 0.0, 0.01}}, {{0.01, 0.01, 0.0}}, {{0.0, 0.01, -0.02}},
  {{0.03, -0.01, 0.02}}, {{0.11, -0.08, 0.06}}
}};
constexpr std::array<std::array<std::size_t, 3>, 3> Component{{
  {{0, 1, 2}}, {{1, 3, 4}}, {{2, 4, 5}}
}};

std::array<double, NumberOfCompactFields> CompactValues(const GridCoordinate& x, bool constant) {
  auto value = Base;
  if (!constant) {
    for (std::size_t i = 0; i < value.size(); ++i) {
      value[i] += Gradient[i][0]*x.x + Gradient[i][1]*x.y + Gradient[i][2]*x.z;
    }
  }
  return value;
}

GridData MakeManufacturedGrid(bool constant) {
  GridData grid;
  for (double x : {-4.0, 4.0}) for (double y : {-4.0, 4.0}) for (double z : {-4.0, 4.0}) {
    grid.coordinates.push_back({x, y, z});
    const auto value = CompactValues({x, y, z}, constant);
    grid.values.insert(grid.values.end(), value.begin(), value.end());
  }
  return grid;
}

// Analytic conversion of affine compact variables, including all Cartesian
// metric derivatives. This oracle does not use the production conversion.
InterpolatedGeometryData AnalyticGeometry(const GridCoordinate& x, bool constant) {
  const auto q = CompactValues(x, constant);
  const double phi = q[13];
  InterpolatedGeometryData result;
  result.traceK = q[12];
  result.spatialMetricDerivativeAvailable = true;
  for (std::size_t i = 0; i < 3; ++i) for (std::size_t j = 0; j < 3; ++j) {
    const auto c = Component[i][j];
    result.spatialMetric[i][j] = q[c] / (phi * phi);
    result.extrinsicCurvature[i][j] = (q[c+6] + q[12]*q[c]/3.0) / (phi*phi);
    for (std::size_t k = 0; k < 3; ++k) {
      if (!constant) result.spatialMetricDerivative[k][i][j] =
        Gradient[c][k] / (phi*phi) - 2.0*q[c]*Gradient[13][k] / (phi*phi*phi);
    }
  }
  return result;
}

struct Errors { double metric = 0.0, curvature = 0.0, gradient = 0.0, trace = 0.0; };

void Accumulate(Errors& error, const InterpolatedGeometryData& a,
                const InterpolatedGeometryData& b) {
  assert(a.spatialMetricDerivativeAvailable && b.spatialMetricDerivativeAvailable);
  error.trace = std::max(error.trace, std::abs(a.traceK - b.traceK));
  for (std::size_t i = 0; i < 3; ++i) for (std::size_t j = 0; j < 3; ++j) {
    error.metric = std::max(error.metric, std::abs(a.spatialMetric[i][j] - b.spatialMetric[i][j]));
    error.curvature = std::max(error.curvature,
      std::abs(a.extrinsicCurvature[i][j] - b.extrinsicCurvature[i][j]));
    for (std::size_t k = 0; k < 3; ++k) error.gradient = std::max(error.gradient,
      std::abs(a.spatialMetricDerivative[k][i][j] - b.spatialMetricDerivative[k][i][j]));
  }
}

double MaxError(const Errors& e) { return std::max({e.metric, e.curvature, e.gradient, e.trace}); }

void TestConstantAndAnalyticRadialRefinement() {
  const ReferencePoint reference{0.2, -0.15, 0.1};
  const AHGuess guess{.points = {{1.0, 0.2, 0.1}, {1.0, 1.4, -0.4}, {1.0, 3.1, 0.3}}};
  const CartesianToSurfaceOptions options{
    .method = CartesianToSurfaceMethod::UnweightedPolynomial,
    .numberOfNeighbours = 8, .polynomialDegree = 1
  };
  for (bool constant : {true, false}) {
    const GridData grid = MakeManufacturedGrid(constant);
    const CartesianPointInterpolator interpolator(grid, options);
    std::vector<AHGuess> targets;
    std::vector<InterpolatedSurface> direct;
    Errors directError;
    for (int i = 0; i <= 128; ++i) {
      AHGuess target = guess;
      const double r = 0.5 + static_cast<double>(i) / 128.0;
      for (auto& p : target.points) p.r = r;
      InterpolatedSurface surface;
      InterpolateCartesianToSurface(interpolator, target, reference, surface);
      for (std::size_t p = 0; p < target.points.size(); ++p) {
        const auto x = SurfacePointToCartesian(target.points[p], reference);
        Accumulate(directError, surface.points[p].geometry, AnalyticGeometry(x, constant));
      }
      targets.push_back(std::move(target));
      direct.push_back(std::move(surface));
    }
    assert(MaxError(directError) < 2.0e-12);
    std::array<Errors, 4> analyticErrors{}, directDifferences{};
    const std::array<std::size_t, 4> counts{5, 9, 17, 33};
    for (std::size_t level = 0; level < counts.size(); ++level) {
      InterpolatedShell shell;
      InterpolateFromCartesianToShell(interpolator, guess, reference, shell, {},
        {.radialPointCount = counts[level], .innerRadius = 0.5, .outerRadius = 1.5});
      for (std::size_t i = 0; i < targets.size(); ++i) {
        InterpolatedSurface surface;
        InterpolateFromShellToSurface(shell, targets[i], reference, surface);
        for (std::size_t p = 0; p < guess.points.size(); ++p) {
          const auto x = SurfacePointToCartesian(targets[i].points[p], reference);
          Accumulate(analyticErrors[level], surface.points[p].geometry, AnalyticGeometry(x, constant));
          Accumulate(directDifferences[level], surface.points[p].geometry, direct[i].points[p].geometry);
        }
      }
      const auto& e = analyticErrors[level];
      std::cout << (constant ? "constant" : "analytic") << " shell n=" << counts[level]
                << " metric=" << e.metric << " curvature=" << e.curvature
                << " gradient=" << e.gradient << " direct-difference=" << MaxError(directDifferences[level])
                << '\n';
      if (constant) assert(MaxError(e) < 2.0e-12);
    }
    if (!constant) {
      for (std::size_t level = 1; level < counts.size(); ++level) {
        // Cubic interpolation of smooth fields should give fourth-order value
        // errors as the radial spacing halves, until roundoff dominates.
        assert(analyticErrors[level-1].metric / analyticErrors[level].metric > 8.0);
        assert(analyticErrors[level-1].curvature / analyticErrors[level].curvature > 8.0);
        assert(analyticErrors[level-1].gradient / analyticErrors[level].gradient > 8.0);
        assert(MaxError(directDifferences[level]) < MaxError(directDifferences[level-1]));
      }
      assert(MaxError(directDifferences.back()) < 1.0e-7);
    }
  }
}

void TestConstantGeometryHorizon() {
  GridData grid;
  for (int x = -2; x <= 2; ++x) for (int y = -2; y <= 2; ++y)
    for (int z = -2; z <= 2; ++z) {
      grid.coordinates.push_back({double(x), double(y), double(z)});
      // Flat metric, A-tilde = 0, K = 3: K_ij = delta_ij and
      // Theta = 2/r - 2, so the analytic horizon has r = 1.
      const std::array<double, NumberOfCompactFields> row{
        1.0, 0.0, 0.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        3.0, 1.0
      };
      grid.values.insert(grid.values.end(), row.begin(), row.end());
    }
  AHSearchOptions options;
  options.lMax = 0;
  options.attempts = {{{0.0, 0.0, 0.0}, 1.3}};
  options.interpolation = {.method = CartesianToSurfaceMethod::UnweightedPolynomial,
                           .numberOfNeighbours = 64, .polynomialDegree = 1,
                           .route = SurfaceInterpolationRoute::Direct};
  const auto direct = FindApparentHorizon(grid, options);
  options.interpolation.route = SurfaceInterpolationRoute::Shell;
  options.interpolation.shell = {.radialPointCount = 5,
                                  .innerRadius = 0.7, .outerRadius = 1.6};
  const auto shell = FindApparentHorizon(grid, options);
  assert(direct.converged && direct.horizon && shell.converged && shell.horizon);
  for (const auto* horizon : {&*direct.horizon, &*shell.horizon}) {
    assert(std::abs(horizon->meanRadius - 1.0) < 1.0e-8);
    assert(std::abs(horizon->arealRadius - 1.0) < 1.0e-8);
    assert(horizon->spectralResidualInfinityNorm < 1.0e-9);
    assert(horizon->maxAbsExpansionOverResolved < 1.0e-8);
  }
  std::cout << "constant-geometry horizon direct=" << direct.horizon->meanRadius
            << " shell=" << shell.horizon->meanRadius << '\n';
}

void TestHorizonRadialRefinement() {
  const GridData grid = MakeBrillLindquistGrid(BrillLindquist::single(1.0), 1.0, 20);
  AHSearchOptions options;
  options.lMax = 0;
  options.attempts = {{{0.0, 0.0, 0.0}, 0.65}};
  options.interpolation = {.method = CartesianToSurfaceMethod::RadiusWeightedPolynomial,
                           .polynomialDegree = 3, .supportRadius = 0.3,
                           .route = SurfaceInterpolationRoute::Direct};
  options.solver.tolerance = 1.0e-10;
  const auto direct = FindApparentHorizon(grid, options);
  assert(direct.converged && direct.horizon);
  const auto& baseline = *direct.horizon;
  // An isolated unit-mass puncture has coordinate radius 0.5 and areal
  // radius 2.0. A fixed Cartesian grid introduces its own reconstruction
  // error, independent of radial shell resolution.
  assert(std::abs(baseline.meanRadius - 0.5) < 0.002);
  assert(std::abs(baseline.arealRadius - 2.0) < 0.005);
  const SpectralBasis basis = BuildSpectralBasis(options.lMax);
  const CartesianPointInterpolator directInterpolator(grid, options.interpolation);
  const SpectralResidual directResidual = detail::MakeInterpolatedSurfaceResidual(
    basis, directInterpolator, {0.0, 0.0, 0.0});
  const std::array<std::size_t, 4> counts{5, 9, 17, 33};
  std::cout << "direct horizon r=" << baseline.meanRadius << " areal=" << baseline.arealRadius
            << " maxThetaFine=" << baseline.maxAbsExpansionOverResolved << '\n';
  double previousRadiusError = std::numeric_limits<double>::infinity();
  double previousArealError = std::numeric_limits<double>::infinity();
  double previousDirectResidual = std::numeric_limits<double>::infinity();
  double previousFineExpansionError = std::numeric_limits<double>::infinity();
  for (std::size_t count : counts) {
    options.interpolation.route = SurfaceInterpolationRoute::Shell;
    options.interpolation.shell = {.radialPointCount = count,
                                    .innerRadius = 0.39, .outerRadius = 0.91,
                                    .maxRebuilds = 0};
    const auto found = FindApparentHorizon(grid, options);
    assert(found.converged && found.horizon);
    const auto& horizon = *found.horizon;
    const auto residual = directResidual(horizon.solver.coefficients);
    assert(residual.size() == 1 && std::isfinite(residual[0]));
    const double radiusError = std::abs(horizon.meanRadius - baseline.meanRadius);
    const double arealError = std::abs(horizon.arealRadius - baseline.arealRadius);
    const double residualError = std::abs(residual[0]);
    const double fineExpansionError = std::abs(horizon.maxAbsExpansionOverResolved
                                             - baseline.maxAbsExpansionOverResolved);
    assert(horizon.solver.shellRebuilds == 0); // Compare the configured grids.
    assert(horizon.spectralResidualInfinityNorm < 2.0e-10);
    assert(radiusError < previousRadiusError);
    assert(arealError < previousArealError);
    assert(residualError < previousDirectResidual);
    assert(fineExpansionError < previousFineExpansionError);
    previousRadiusError = radiusError;
    previousArealError = arealError;
    previousDirectResidual = residualError;
    previousFineExpansionError = fineExpansionError;
    std::cout << "shell horizon n=" << count << " r=" << horizon.meanRadius
              << " rdiff=" << radiusError
              << " arealdiff=" << arealError
              << " directResidual=" << residualError
              << " shellResidual=" << horizon.spectralResidualInfinityNorm
              << " maxThetaFine=" << horizon.maxAbsExpansionOverResolved << '\n';
  }
  assert(previousRadiusError < 3.0e-5);
  assert(previousArealError < 1.0e-5);
  assert(previousDirectResidual < 1.0e-4);
  assert(previousFineExpansionError < 2.0e-5);

  // A distorted surface exercises all spectral residual components, not only
  // the spherical mode. Both routes are evaluated on identical coefficients.
  const SpectralBasis distortedBasis = BuildSpectralBasis(2);
  auto distorted = SphereCoefficients(distortedBasis, 0.61);
  distorted[1] = 0.035;
  distorted[4] = -0.03;
  const auto field = Synthesize(distortedBasis, distorted);
  AHGuess distortedGuess;
  for (std::size_t p = 0; p < distortedBasis.nPoints; ++p) {
    distortedGuess.points.push_back({field.h[p], distortedBasis.rho[p], distortedBasis.sigma[p]});
  }
  const auto referenceResidual = detail::MakeInterpolatedSurfaceResidual(
    distortedBasis, directInterpolator, {0.0, 0.0, 0.0})(distorted);
  for (double value : referenceResidual) assert(std::isfinite(value));
  double previousError = std::numeric_limits<double>::infinity();
  for (std::size_t count : counts) {
    InterpolatedShell shell;
    InterpolateFromCartesianToShell(directInterpolator, distortedGuess, {0.0, 0.0, 0.0}, shell, {},
      {.radialPointCount = count, .innerRadius = 0.39, .outerRadius = 0.91});
    const auto residual = detail::MakeInterpolatedSurfaceResidual(
      distortedBasis, shell, {0.0, 0.0, 0.0})(distorted);
    assert(residual.size() == referenceResidual.size());
    double error = 0.0;
    for (std::size_t mode = 0; mode < residual.size(); ++mode) {
      assert(std::isfinite(residual[mode]));
      error = std::max(error, std::abs(residual[mode] - referenceResidual[mode]));
    }
    std::cout << "distorted residual n=" << count << " direct-difference=" << error << '\n';
    assert(error < previousError);
    previousError = error;
  }
  assert(previousError < 1.0e-4);
}

} // namespace
} // namespace exahype2::ccz4::ahf::tests::shell_verification

int main() {
  using namespace exahype2::ccz4::ahf::tests::shell_verification;
  std::cout << std::setprecision(12);
  TestConstantAndAnalyticRadialRefinement();
  TestConstantGeometryHorizon();
  TestHorizonRadialRefinement();
}
