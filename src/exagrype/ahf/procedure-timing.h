#ifndef APPARENT_HORIZON_FINDER_PROCEDURE_TIMING_H_
#define APPARENT_HORIZON_FINDER_PROCEDURE_TIMING_H_

#include <chrono>
#include <cstddef>
#include <vector>

namespace exahype2::ccz4::ahf {

// Optional wall-clock instrumentation. The caller owns this object and must
// keep it alive throughout the search. Use separate objects for concurrent searches.
struct ProcedureTiming {
  double spatialIndexConstructionSeconds = 0.0;
  std::size_t spatialIndexConstructions = 0;
  double interpolationSeconds = 0.0;
  std::size_t interpolationCalls = 0;
  std::size_t cartesianTargetPoints = 0;
  // Inclusive wall time: shell construction contains Cartesian interpolation.
  double shellBuildSeconds = 0.0;
  std::size_t shellBuildCalls = 0;
  std::size_t shellBuildSuccesses = 0;
  double shellInterpolationSeconds = 0.0;
  std::size_t shellInterpolationCalls = 0;
  std::size_t shellInterpolationPoints = 0;
  double residualEvaluationSeconds = 0.0;
  std::size_t residualEvaluations = 0;
  // Includes initial shell construction and the Newton solver, but not final
  // result reconstruction or spatial index construction.
  double solvePDESeconds = 0.0;
  double solverSeconds = 0.0;
  std::vector<double> iterationSeconds;
};

namespace detail {
class ScopedSeconds {
public:
  explicit ScopedSeconds(double* destination)
    : destination_(destination), start_(destination ? std::chrono::steady_clock::now()
                                                     : std::chrono::steady_clock::time_point{}) {}
  ~ScopedSeconds() {
    if (destination_)
      *destination_ += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start_).count();
  }
private:
  double* destination_;
  std::chrono::steady_clock::time_point start_;
};
}
}
#endif
