#include "../require-asserts.h"

#include "../../initial-guess.h"
#include "../../interpolated-surface-residual.h"
#include "../../iteration.h"
#include "../../ah-finder-result.h"
#include "../../procedure-timing.h"

#include <array>
#include <cassert>
#include <iostream>
#include <type_traits>
#include <utility>
#include <vector>

namespace exahype2::ccz4::ahf::tests::solve_pde_for_ah {
namespace {

static_assert(std::is_same_v<
  decltype(SolvePDEforAH(
    std::declval<const SpectralBasis&>(),
    std::declval<const CartesianPointInterpolator&>(),
    std::declval<const ReferencePoint&>(),
    std::declval<double>(),
    std::declval<const SpectralNewtonOptions&>()
  )),
  SpectralNewtonResult
>);

GridData MakeConstantHorizonGrid(double curvature = 1.0) {
  GridData grid;
  for (int ix = -2; ix <= 2; ++ix) {
    for (int iy = -2; iy <= 2; ++iy) {
      for (int iz = -2; iz <= 2; ++iz) {
        grid.coordinates.push_back({
          static_cast<double>(ix),
          static_cast<double>(iy),
          static_cast<double>(iz)
        });
        // gamma_ij = delta_ij and K_ij = curvature delta_ij. Therefore a
        // coordinate sphere has Theta = 2/r - 2 curvature.
        const std::array<double, NumberOfCompactFields> row{
          1.0, 0.0, 0.0, 1.0, 0.0, 1.0,
          curvature, 0.0, 0.0, curvature, 0.0, curvature,
          3.0 * curvature, 1.0
        };
        grid.values.insert(grid.values.end(), row.begin(), row.end());
      }
    }
  }
  return grid;
}

CartesianToSurfaceOptions InterpolationOptions() {
  return {
    .method = CartesianToSurfaceMethod::UnweightedPolynomial,
    .numberOfNeighbours = 64,
    .polynomialDegree = 1,
    .allowOrderReduction = false,
    .route = SurfaceInterpolationRoute::Direct
  };
}

SpectralNewtonResult SolveDirectly(
  const SpectralBasis& basis,
  const CartesianPointInterpolator& interpolator,
  double initialRadius,
  const SpectralNewtonOptions& options
) {
  const std::vector<double> initial =
    MakeSphericalInitialCoefficients(basis, initialRadius);
  assert(initial.size() == basis.nModes);
  const SpectralResidual residual = detail::MakeInterpolatedSurfaceResidual(
    basis, interpolator, {0.0, 0.0, 0.0}
  );
  return SolveSpectralNewton(basis, residual, initial, options);
}

void AssertSameResult(
  const SpectralNewtonResult& actual,
  const SpectralNewtonResult& expected
) {
  assert(actual.coefficients == expected.coefficients);
  assert(actual.converged == expected.converged);
  assert(actual.iterations == expected.iterations);
  assert(actual.residualHistory == expected.residualHistory);
  assert(actual.message == expected.message);
}

void TestSuccessfulOrchestrationAndResultPropagation() {
  const GridData grid = MakeConstantHorizonGrid();
  const CartesianPointInterpolator interpolator(grid, InterpolationOptions());
  const SpectralBasis basis = BuildSpectralBasis(0);
  constexpr double initialRadius = 1.3;

  const SpectralNewtonResult expected = SolveDirectly(
    basis, interpolator, initialRadius, {}
  );
  const SpectralNewtonResult actual = SolvePDEforAH(
    basis, interpolator, {0.0, 0.0, 0.0}, initialRadius
  );

  AssertSameResult(actual, expected);
  assert(actual.converged);
  assert(actual.coefficients.size() == basis.nModes);
  assert(actual.iterations > 0);
  assert(actual.residualHistory.size()
         == static_cast<std::size_t>(actual.iterations + 1));
}

void TestFailureResultPropagation() {
  const GridData grid = MakeConstantHorizonGrid();
  const CartesianPointInterpolator interpolator(grid, InterpolationOptions());
  const SpectralBasis basis = BuildSpectralBasis(0);
  constexpr double initialRadius = 1.3;
  const SpectralNewtonOptions options{.maxIterations = 0};

  const SpectralNewtonResult expected = SolveDirectly(
    basis, interpolator, initialRadius, options
  );
  const SpectralNewtonResult actual = SolvePDEforAH(
    basis, interpolator, {0.0, 0.0, 0.0}, initialRadius, options
  );

  AssertSameResult(actual, expected);
  assert(!actual.converged);
  assert(actual.message == "max_iter reached");
}

void TestExplicitSpectralInitialSurface() {
  const GridData grid = MakeConstantHorizonGrid();
  const CartesianPointInterpolator interpolator(grid, InterpolationOptions());
  const SpectralBasis basis = BuildSpectralBasis(0);
  const std::vector<double> initial =
    MakeSphericalInitialCoefficients(basis, 1.3);
  const SpectralNewtonResult expected = SolveDirectly(
    basis, interpolator, 1.3, {});
  const SpectralNewtonResult actual = SolvePDEforAH(
    basis, interpolator, {0.0, 0.0, 0.0}, initial);
  AssertSameResult(actual, expected);

  bool rejected = false;
  try {
    (void)SolvePDEforAH(
      basis, interpolator, {0.0, 0.0, 0.0}, std::vector<double>{});
  } catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
}

void TestInvalidLineSearchTrialDoesNotEscape() {
  // The analytic root is r=10, beyond this grid. Starting at r=1 causes a
  // later full Newton trial to leave the interpolation domain. The residual
  // adapter must translate that trial to NaNs so the existing line search can
  // shorten it or return its controlled failure result.
  const GridData grid = MakeConstantHorizonGrid(0.1);
  const CartesianPointInterpolator interpolator(grid, InterpolationOptions());
  const SpectralBasis basis = BuildSpectralBasis(0);

  SpectralNewtonResult result;
  bool exceptionEscaped = false;
  try {
    result = SolvePDEforAH(
      basis, interpolator, {0.0, 0.0, 0.0}, 1.0
    );
  } catch (const std::exception&) {
    exceptionEscaped = true;
  }

  assert(!exceptionEscaped);
  assert(result.coefficients.size() == basis.nModes);
  assert(!result.message.empty());
}

void TestShellSolverAndFixedShellReuse() {
  const GridData grid = MakeConstantHorizonGrid();
  const SpectralBasis basis = BuildSpectralBasis(0);
  const ReferencePoint origin{0.0, 0.0, 0.0};
  const CartesianPointInterpolator direct(grid, InterpolationOptions());
  const auto directResult = SolvePDEforAH(basis, direct, origin, 1.2);
  assert(directResult.converged);

  ProcedureTiming timing;
  auto shellOptions = InterpolationOptions();
  shellOptions.timing = &timing;
  shellOptions.route = SurfaceInterpolationRoute::Shell;
  shellOptions.shell = {.radialPointCount = 9, .innerRadius = 0.7, .outerRadius = 2.2};
  const CartesianPointInterpolator shellInterpolator(grid, shellOptions);
  InterpolatedShell shell;
  SpectralNewtonOptions timedSolver;
  timedSolver.timing = &timing;
  const auto result = SolvePDEforAH(basis, shellInterpolator, origin, 1.2, timedSolver, &shell);
  assert(result.converged && result.iterations > 0);
  assert(shell.hasRadialGrid());
  assert(timing.interpolationCalls == 1); // Newton reused the same shell.
  assert(timing.shellBuildCalls == 1 && timing.shellBuildSuccesses == 1);
  assert(timing.residualEvaluations > 0);
  assert(timing.shellInterpolationCalls == timing.residualEvaluations);
  assert(timing.cartesianTargetPoints == shell.numberOfPoints());
  assert(timing.shellInterpolationPoints == timing.shellInterpolationCalls * basis.nPoints);
  assert(timing.solvePDESeconds >= timing.solverSeconds);
  assert(timing.shellBuildSeconds >= timing.interpolationSeconds);
  assert(timing.residualEvaluationSeconds >= timing.shellInterpolationSeconds);
  assert(std::abs(result.coefficients[0] - directResult.coefficients[0]) < 1.0e-8);
  const auto surface = BuildInterpolatedSurface(basis, result.coefficients, shell, origin);
  assert(surface.points.size() == basis.nPoints);
  assert(surface.points[0].geometry.spatialMetricDerivativeAvailable);
  assert(!surface.points[0].interpolationDiagnosticsAvailable);
  const auto noShell = BuildAHFinderResult(basis, shellInterpolator, origin, result);
  assert(!noShell.surfaceAvailable); // No implicit direct fallback.
  const auto horizon = BuildAHFinderResult(basis, shellInterpolator, origin, result, &shell);
  assert(horizon.surfaceAvailable);
  assert(std::abs(horizon.meanRadius - 2.0) < 1.0e-8);
  assert(timing.interpolationCalls == 2); // Independent finer-grid validation.
  assert(timing.shellInterpolationCalls == timing.residualEvaluations + 1);

  const auto residual = detail::MakeInterpolatedSurfaceResidual(basis, shell, origin);
  const auto outside = residual(MakeSphericalInitialCoefficients(basis, 2.3));
  assert(outside.size() == basis.nModes && !std::isfinite(outside[0]));

  // Explicit spectral initial surfaces use the same shell-backed solver.
  const auto initial = MakeSphericalInitialCoefficients(basis, 1.2);
  InterpolatedShell spectralShell;
  const auto spectralResult = SolvePDEforAH(
    basis, shellInterpolator, origin, initial, {}, &spectralShell);
  assert(spectralResult.converged && spectralShell.hasRadialGrid());

  // The negative Jacobian perturbation lies beyond an initial inner boundary.
  auto edgeOptions = shellOptions;
  edgeOptions.shell.innerRadius = Synthesize(basis, initial).h[0];
  const CartesianPointInterpolator edgeInterpolator(grid, edgeOptions);
  InterpolatedShell edgeShell;
  const auto edgeResult = SolvePDEforAH(basis, edgeInterpolator, origin, initial, {}, &edgeShell);
  assert(edgeResult.converged && edgeResult.shellRebuilds > 0);
  assert(edgeShell.innerRadius < *edgeOptions.shell.innerRadius);

  // The root lies outside the initial shell. The shell grows and Newton uses
  // the same geometry for its residual, Jacobian, and final reconstruction.
  shellOptions.shell.outerRadius = 1.6;
  const CartesianPointInterpolator narrowInterpolator(grid, shellOptions);
  InterpolatedShell narrowShell;
  const std::size_t buildsBefore = timing.shellBuildCalls;
  const std::size_t successesBefore = timing.shellBuildSuccesses;
  const auto narrowResult = SolvePDEforAH(
    basis, narrowInterpolator, origin, 1.2, {}, &narrowShell);
  assert(narrowShell.hasRadialGrid());
  assert(narrowResult.converged && narrowResult.shellRebuilds > 0);
  assert(timing.shellBuildSuccesses - successesBefore == narrowResult.shellRebuilds + 1);
  assert(timing.shellBuildCalls - buildsBefore >= timing.shellBuildSuccesses - successesBefore);
  assert(narrowShell.outerRadius >= 2.0);
  assert(narrowShell.radialSpacing <= (1.6 - 0.7) / 8.0 + 1.0e-14);
  assert(std::abs(narrowResult.coefficients[0] - directResult.coefficients[0]) < 1.0e-8);

  shellOptions.shell.maxRebuilds = 0;
  const CartesianPointInterpolator fixedInterpolator(grid, shellOptions);
  InterpolatedShell fixedShell;
  const auto fixed = SolvePDEforAH(basis, fixedInterpolator, origin, 1.2, {}, &fixedShell);
  assert(!fixed.converged && fixed.shellRejectedUpdates > 0);
  assert(fixed.lastShellUpdateFailure.find("rebuild limit") != std::string::npos);
  assert(fixedShell.outerRadius == 1.6);

  shellOptions.shell.maxRebuilds = 32;
  shellOptions.shell.maxRadialPointCount = 9;
  const CartesianPointInterpolator limitedInterpolator(grid, shellOptions);
  InterpolatedShell limitedShell;
  const auto limited = SolvePDEforAH(basis, limitedInterpolator, origin, 1.2, {}, &limitedShell);
  assert(!limited.converged && limited.shellRejectedUpdates > 0);
  assert(limited.lastShellUpdateFailure.find("maximum radial point count") != std::string::npos);
  assert(limitedShell.radialPointCount == 9 && limitedShell.outerRadius == 1.6);
}

void TestShellCacheInvalidation() {
  GridData grid = MakeConstantHorizonGrid();
  auto options = InterpolationOptions();
  options.route = SurfaceInterpolationRoute::Shell;
  options.shell = {.radialPointCount = 7, .innerRadius = 0.6, .outerRadius = 2.2};
  const CartesianPointInterpolator interpolator(grid, options);
  const auto basis = BuildSpectralBasis(0);
  InterpolatedShell first, second;
  const auto firstSolve = SolvePDEforAH(basis, interpolator, {0.0, 0.0, 0.0}, 1.2, {}, &first);
  assert(firstSolve.converged);

  // Reusing the spatial index after value changes creates a fresh shell.
  for (std::size_t i = 0; i < grid.numberOfPoints(); ++i) {
    grid.values[i * NumberOfCompactFields + 12] = 4.0;
  }
  const auto secondSolve = SolvePDEforAH(basis, interpolator, {0.1, 0.0, 0.0}, 1.2, {}, &second);
  assert(second.hasRadialGrid() && second.referencePoint->x == 0.1);
  assert(std::abs(first.points.front().geometry.traceK - 3.0) < 1.0e-12);
  assert(std::abs(second.points.front().geometry.traceK - 4.0) < 1.0e-12);
  assert(secondSolve.shellRebuilds <= options.shell.maxRebuilds);

  const auto finerBasis = BuildSpectralBasis(1);
  InterpolatedShell finerShell;
  (void)SolvePDEforAH(finerBasis, interpolator, {0.1, 0.0, 0.0}, 1.2,
                     {.maxIterations = 0}, &finerShell);
  assert(finerShell.hasRadialGrid());
  assert(finerShell.angularSamples.size() == finerBasis.nPoints);
  assert(finerShell.angularSamples.size() != second.angularSamples.size());

  auto changedOptions = options;
  changedOptions.shell.radialPointCount = 11;
  const CartesianPointInterpolator changedInterpolator(grid, changedOptions);
  InterpolatedShell changedShell;
  (void)SolvePDEforAH(basis, changedInterpolator, {0.1, 0.0, 0.0}, 1.2,
                     {.maxIterations = 0}, &changedShell);
  assert(changedShell.radialPointCount == 11);

  // A changed point location invalidates the spatial index too. Fail clearly,
  // rather than build a shell with stale nearest-neighbour coordinates.
  grid.coordinates[0].x -= 0.1;
  InterpolatedShell stale;
  const auto rejected = SolvePDEforAH(basis, interpolator, {0.0, 0.0, 0.0}, 1.2, {}, &stale);
  assert(!rejected.converged && !stale.hasRadialGrid());
  assert(rejected.message.find("grid coordinates changed") != std::string::npos);
  const CartesianPointInterpolator refreshed(grid, options);
  InterpolatedShell refreshedShell;
  (void)SolvePDEforAH(basis, refreshed, {0.0, 0.0, 0.0}, 1.2, {}, &refreshedShell);
  assert(refreshedShell.hasRadialGrid());
}

void TestFailedShellExpansionIsTransactional() {
  const GridData grid = MakeConstantHorizonGrid(0.1); // Root far outside the grid.
  auto options = InterpolationOptions();
  options.route = SurfaceInterpolationRoute::Shell;
  options.shell = {.radialPointCount = 7, .innerRadius = 0.7, .outerRadius = 1.4};
  const CartesianPointInterpolator interpolator(grid, options);
  const auto basis = BuildSpectralBasis(0);
  InterpolatedShell shell;
  const auto result = SolvePDEforAH(basis, interpolator, {0.0, 0.0, 0.0}, 1.0,
                                   {.maxIterations = 12}, &shell);
  assert(!result.converged && result.shellRejectedUpdates > 0);
  assert(!result.lastShellUpdateFailure.empty());
  assert(shell.hasRadialGrid());
  const auto surface = BuildInterpolatedSurface(basis, result.coefficients, shell,
                                                 {0.0, 0.0, 0.0});
  assert(surface.points.size() == basis.nPoints);
}

}  // namespace
}  // namespace exahype2::ccz4::ahf::tests::solve_pde_for_ah

int main() {
  using namespace exahype2::ccz4::ahf::tests::solve_pde_for_ah;
  TestSuccessfulOrchestrationAndResultPropagation();
  TestFailureResultPropagation();
  TestExplicitSpectralInitialSurface();
  TestInvalidLineSearchTrialDoesNotEscape();
  TestShellSolverAndFixedShellReuse();
  TestShellCacheInvalidation();
  TestFailedShellExpansionIsTransactional();
  std::cout << "All SolvePDEforAH tests completed.\n";
}
