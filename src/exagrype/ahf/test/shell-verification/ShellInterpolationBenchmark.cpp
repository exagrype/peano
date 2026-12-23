#include "../../apparent-horizon-finder.h"
#include "../../interpolated-surface-residual.h"
#include "../../procedure-timing.h"
#include "../brill-lindquist-grid.h"
#ifdef AHF_BENCHMARK_VTK
#include "../../file-input.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace exahype2::ccz4::ahf;
namespace {
using Clock = std::chrono::steady_clock;

struct Config {
  std::string input;
  std::string mapping = "legacy";
  int gridSize = 20;
  int lmax = 2;
  int repeats = 3;
  std::size_t radialPoints = 33;
  double initialRadius = 0.65;
  double innerRadius = 0.39;
  double outerRadius = 0.91;
  double supportRadius = 0.3;
  double maxRadiusDifference = 5.0e-5;
  double maxArealDifference = 1.0e-4;
  double maxDirectResidual = 1.0e-4;
  double maxExpansionDifference = 1.0e-4;
};

void Usage(const char* executable) {
  std::cout << "Usage: " << executable << " [options]\n"
    "  --input FILE             use a VTU/PVTU snapshot instead of synthetic data\n"
    "  --mapping legacy|exagrype|names  snapshot field mapping (default legacy)\n"
    "  --grid-size N            synthetic cells per axis (default 20)\n"
    "  --lmax N --repeats N    spectral degree and repetitions (defaults 2, 3)\n"
    "  --initial-radius R --support-radius R   (defaults 0.65, 0.3)\n"
    "  --shell-inner-radius R --shell-outer-radius R --shell-radial-points N\n"
    "                           (defaults 0.39, 0.91, 33)\n"
    "  --max-radius-difference X --max-areal-difference X\n"
    "  --max-direct-residual X --max-expansion-difference X\n"
    "                           accuracy gates (defaults 5e-5, 1e-4, 1e-4, 1e-4)\n";
}

double Number(const std::string& option, const std::string& text) {
  std::size_t used = 0;
  double value;
  try { value = std::stod(text, &used); }
  catch (const std::exception&) { throw std::invalid_argument(option + " expects a number"); }
  if (used != text.size() || !std::isfinite(value)) throw std::invalid_argument(option + " expects a finite number");
  return value;
}
int Integer(const std::string& option, const std::string& text) {
  std::size_t used = 0;
  int value;
  try { value = std::stoi(text, &used); }
  catch (const std::exception&) { throw std::invalid_argument(option + " expects an integer"); }
  if (used != text.size()) throw std::invalid_argument(option + " expects an integer");
  return value;
}
Config Parse(int argc, char** argv) {
  Config c;
  for (int i = 1; i < argc; ++i) {
    const std::string option = argv[i];
    if (option == "--help") { Usage(argv[0]); std::exit(0); }
    if (++i >= argc) throw std::invalid_argument(option + " needs a value");
    const std::string value = argv[i];
    if (option == "--input") c.input = value;
    else if (option == "--mapping") c.mapping = value;
    else if (option == "--grid-size") c.gridSize = Integer(option, value);
    else if (option == "--lmax") c.lmax = Integer(option, value);
    else if (option == "--repeats") c.repeats = Integer(option, value);
    else if (option == "--shell-radial-points") {
      const int n = Integer(option, value);
      if (n < 4) throw std::invalid_argument(option + " must be at least 4");
      c.radialPoints = static_cast<std::size_t>(n);
    }
    else if (option == "--initial-radius") c.initialRadius = Number(option, value);
    else if (option == "--support-radius") c.supportRadius = Number(option, value);
    else if (option == "--shell-inner-radius") c.innerRadius = Number(option, value);
    else if (option == "--shell-outer-radius") c.outerRadius = Number(option, value);
    else if (option == "--max-radius-difference") c.maxRadiusDifference = Number(option, value);
    else if (option == "--max-areal-difference") c.maxArealDifference = Number(option, value);
    else if (option == "--max-direct-residual") c.maxDirectResidual = Number(option, value);
    else if (option == "--max-expansion-difference") c.maxExpansionDifference = Number(option, value);
    else throw std::invalid_argument("unknown option " + option);
  }
  if (c.gridSize < 4 || c.gridSize % 2 != 0 || c.lmax < 0 || c.repeats < 1
      || c.initialRadius <= 0.0 || c.innerRadius <= 0.0 || c.outerRadius <= c.innerRadius
      || c.initialRadius < c.innerRadius || c.initialRadius > c.outerRadius || c.supportRadius <= 0.0
      || c.maxRadiusDifference <= 0.0 || c.maxArealDifference <= 0.0
      || c.maxDirectResidual <= 0.0 || c.maxExpansionDifference <= 0.0
      || (c.mapping != "legacy" && c.mapping != "exagrype" && c.mapping != "names")) {
    throw std::invalid_argument("invalid benchmark configuration; use --help");
  }
  return c;
}

GridData LoadGrid(const Config& c) {
  if (c.input.empty()) {
    return exahype2::ccz4::ahf::tests::MakeBrillLindquistGrid(
      BrillLindquist::single(1.0), 1.0, c.gridSize);
  }
#ifdef AHF_BENCHMARK_VTK
  GridData grid;
  if (c.mapping == "legacy") ReadGridFromFile(c.input, grid, LegacyCCZ4SourceMapping());
  else if (c.mapping == "exagrype") ReadGridFromFile(c.input, grid, ExaGRyPESourceMapping());
  else ReadGridFromFile(c.input, grid);
  return grid;
#else
  throw std::runtime_error("snapshot input requires building with VTK available");
#endif
}

struct Sample {
  ProcedureTiming timing;
  double searchSeconds = 0.0;
  AHFinderResult horizon;
};

Sample Run(const GridData& grid, const Config& c, SurfaceInterpolationRoute route) {
  Sample sample;
  AHSearchOptions options;
  options.attempts = {{{0.0, 0.0, 0.0}, c.initialRadius}};
  options.lMax = c.lmax;
  options.interpolation = {.method = CartesianToSurfaceMethod::RadiusWeightedPolynomial,
                           .polynomialDegree = 3, .supportRadius = c.supportRadius,
                           .timing = &sample.timing, .route = route};
  options.interpolation.shell = {.radialPointCount = c.radialPoints,
                                  .innerRadius = c.innerRadius, .outerRadius = c.outerRadius};
  options.solver.tolerance = 1.0e-8;
  options.solver.timing = &sample.timing;
  const auto begin = Clock::now();
  const auto result = FindApparentHorizon(grid, options);
  sample.searchSeconds = std::chrono::duration<double>(Clock::now() - begin).count();
  if (!result.converged || !result.horizon) {
    const std::string reason = result.attempts.empty() ? "no attempts" : result.attempts[0].result.solver.message;
    throw std::runtime_error(std::string(route == SurfaceInterpolationRoute::Direct ? "direct" : "shell")
                             + " solve failed: " + reason);
  }
  sample.horizon = *result.horizon;
  return sample;
}

void PrintSample(const char* label, int run, const Sample& sample) {
  const auto& t = sample.timing;
  std::cout << label << " run=" << run << " search_s=" << sample.searchSeconds
            << " solve_pde_s=" << t.solvePDESeconds << " newton_s=" << t.solverSeconds
            << " index_s=" << t.spatialIndexConstructionSeconds
            << " shell_build_s=" << t.shellBuildSeconds
            << " shell_build_calls=" << t.shellBuildCalls
            << " shell_build_successes=" << t.shellBuildSuccesses
            << " shell_rebuilds=" << sample.horizon.solver.shellRebuilds
            << " shell_rejected_updates=" << sample.horizon.solver.shellRejectedUpdates
            << " cartesian_interp_s=" << t.interpolationSeconds
            << " cartesian_calls=" << t.interpolationCalls
            << " cartesian_points=" << t.cartesianTargetPoints
            << " shell_interp_s=" << t.shellInterpolationSeconds
            << " shell_interp_calls=" << t.shellInterpolationCalls
            << " shell_interp_points=" << t.shellInterpolationPoints
            << " residual_s=" << t.residualEvaluationSeconds
            << " residual_evaluations=" << t.residualEvaluations
            << " iterations=" << sample.horizon.solver.iterations << '\n';
}

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2;
  return values.size() % 2 ? values[middle] : 0.5 * (values[middle - 1] + values[middle]);
}

double ResidualNorm(const SpectralResidual& residual, const std::vector<double>& a) {
  const auto values = residual(a);
  if (values.empty()) throw std::runtime_error("empty verification residual");
  double norm = 0.0;
  for (double v : values) {
    if (!std::isfinite(v)) throw std::runtime_error("non-finite verification residual");
    norm = std::max(norm, std::abs(v));
  }
  return norm;
}

int Benchmark(const Config& c) {
  const auto loadStart = Clock::now();
  const GridData grid = LoadGrid(c);
  const double loadSeconds = std::chrono::duration<double>(Clock::now() - loadStart).count();
  std::cout << std::setprecision(9)
            << "dataset=" << (c.input.empty() ? "synthetic-Brill-Lindquist" : c.input)
            << " cells=" << grid.numberOfPoints() << " grid_load_s=" << loadSeconds
            << " lmax=" << c.lmax << " repeats=" << c.repeats
            << " shell_radial_points=" << c.radialPoints
            << " shell_bounds=[" << c.innerRadius << ',' << c.outerRadius << "]"
            << " support_radius=" << c.supportRadius << '\n' << std::flush;
  std::vector<Sample> direct, shell;
  for (int i = 0; i < c.repeats; ++i) {
    if (i % 2 == 0) {
      direct.push_back(Run(grid, c, SurfaceInterpolationRoute::Direct));
      shell.push_back(Run(grid, c, SurfaceInterpolationRoute::Shell));
    } else {
      shell.push_back(Run(grid, c, SurfaceInterpolationRoute::Shell));
      direct.push_back(Run(grid, c, SurfaceInterpolationRoute::Direct));
    }
    PrintSample("direct", i + 1, direct.back());
    PrintSample("shell", i + 1, shell.back());
    std::cout << std::flush;
  }
  const auto basis = BuildSpectralBasis(c.lmax);
  const auto dense = BuildSpectralBasis(c.lmax, 2 * basis.nSigma, 2 * basis.nRho);
  const CartesianPointInterpolator checkInterpolator(grid,
    {.method = CartesianToSurfaceMethod::RadiusWeightedPolynomial,
     .polynomialDegree = 3, .supportRadius = c.supportRadius});
  const auto checkResidual = detail::MakeInterpolatedSurfaceResidual(
    basis, checkInterpolator, {0.0, 0.0, 0.0});
  bool matched = true;
  std::vector<double> directTimes, shellTimes, directSolve, shellSolve,
    directCartesian, shellCartesian, shellBuild, shellInterpolation, directResidual, shellResidual;
  for (int i = 0; i < c.repeats; ++i) {
    const auto& d = direct[i].horizon;
    const auto& s = shell[i].horizon;
    const auto dshape = Synthesize(dense, d.solver.coefficients);
    const auto sshape = Synthesize(dense, s.solver.coefficients);
    double shapeDifference = 0.0;
    for (std::size_t p = 0; p < dense.nPoints; ++p)
      shapeDifference = std::max(shapeDifference, std::abs(dshape.h[p] - sshape.h[p]));
    const double meanDifference = std::abs(d.meanRadius - s.meanRadius);
    const double arealDifference = std::abs(d.arealRadius - s.arealRadius);
    const double expansionDifference = std::abs(d.maxAbsExpansionOverResolved - s.maxAbsExpansionOverResolved);
    const double directNorm = ResidualNorm(checkResidual, d.solver.coefficients);
    const double shellNorm = ResidualNorm(checkResidual, s.solver.coefficients);
    const bool pass = shapeDifference <= c.maxRadiusDifference && meanDifference <= c.maxRadiusDifference
      && arealDifference <= c.maxArealDifference && shellNorm <= directNorm + c.maxDirectResidual
      && expansionDifference <= c.maxExpansionDifference;
    matched = matched && pass;
    std::cout << "accuracy run=" << i + 1 << " matched=" << (pass ? "yes" : "no")
              << " direct_mean_radius=" << d.meanRadius << " shell_mean_radius=" << s.meanRadius
              << " max_shape_difference=" << shapeDifference << " areal_difference=" << arealDifference
              << " direct_residual=" << directNorm << " shell_direct_residual=" << shellNorm
              << " direct_fine_expansion=" << d.maxAbsExpansionOverResolved
              << " shell_fine_expansion=" << s.maxAbsExpansionOverResolved << '\n';
    directTimes.push_back(direct[i].searchSeconds);
    shellTimes.push_back(shell[i].searchSeconds);
    directSolve.push_back(direct[i].timing.solvePDESeconds);
    shellSolve.push_back(shell[i].timing.solvePDESeconds);
    directCartesian.push_back(direct[i].timing.interpolationSeconds);
    shellCartesian.push_back(shell[i].timing.interpolationSeconds);
    shellBuild.push_back(shell[i].timing.shellBuildSeconds);
    shellInterpolation.push_back(shell[i].timing.shellInterpolationSeconds);
    directResidual.push_back(direct[i].timing.residualEvaluationSeconds);
    shellResidual.push_back(shell[i].timing.residualEvaluationSeconds);
  }
  std::cout << "accuracy_gates max_shape_and_mean_radius=" << c.maxRadiusDifference
            << " max_areal=" << c.maxArealDifference
            << " max_direct_residual_increase=" << c.maxDirectResidual
            << " max_fine_expansion_difference=" << c.maxExpansionDifference << '\n';
  const double directMedian = Median(directTimes);
  const double shellMedian = Median(shellTimes);
  std::cout << "median direct_search_s=" << directMedian << " shell_search_s=" << shellMedian;
  if (matched) std::cout << " matched_accuracy_speed_ratio_direct_over_shell=" << directMedian / shellMedian << '\n';
  else std::cout << " accuracy gates failed; no speed ratio reported\n";
  std::cout << "median direct_solve_pde_s=" << Median(directSolve)
            << " shell_solve_pde_s=" << Median(shellSolve)
            << " direct_cartesian_interp_s=" << Median(directCartesian)
            << " shell_cartesian_interp_s=" << Median(shellCartesian)
            << " shell_build_s=" << Median(shellBuild)
            << " shell_interp_s=" << Median(shellInterpolation)
            << " direct_residual_s=" << Median(directResidual)
            << " shell_residual_s=" << Median(shellResidual) << '\n';
  std::cout << "\nMedian total search time (excluding input loading and independent validation):\n"
            << "  Direct approach: " << directMedian << " s\n"
            << "  Shell approach:  " << shellMedian << " s\n";
  if (matched) {
    const double saved = directMedian - shellMedian;
    std::cout << "  Time saved by shell (direct - shell): " << saved << " s ("
              << 100.0 * saved / directMedian << "% of direct time)\n"
              << "  Speedup (direct / shell): " << directMedian / shellMedian << "x\n";
    if (saved < 0.0) std::cout << "  The shell approach was slower in this comparison.\n";
  } else {
    std::cout << "  Speed comparison unavailable: accuracy gates failed.\n";
  }
  return matched ? 0 : 1;
}
} // namespace

int main(int argc, char** argv) {
  try { return Benchmark(Parse(argc, argv)); }
  catch (const std::exception& error) {
    std::cerr << "benchmark error: " << error.what() << '\n';
    return 2;
  }
}
