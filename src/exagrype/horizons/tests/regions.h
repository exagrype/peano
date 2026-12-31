// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "exagrype/horizons/Punctures.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>


/**
 * Regions for the tests of src/exagrype/horizons, as
 * exagrype.api.CollectRegion collects them: cubic patches of volumes, each
 * with the fourteen fields of the finder
 */
namespace exagrype::horizons::tests {
  constexpr int Fields = ::exahype2::ccz4::ahf::NumberOfCompactFields;

  using Field = std::function<std::array<double, Fields>(const Point&)>;

  /** Patch [offset, offset + size]^3 with the fields of field at the volume
   * centres */
  inline Patch makePatch(
    const Point& offset,
    double       size,
    int          volumesPerAxis,
    const Field& field
  ) {
    Patch
      patch{.offset = offset, .size = size, .volumesPerAxis = volumesPerAxis};
    const double h = patch.volumeSize();
    for (int k = 0; k < volumesPerAxis; k++) {
      for (int j = 0; j < volumesPerAxis; j++) {
        for (int i = 0; i < volumesPerAxis; i++) {
          const std::array<double, Fields> values = field(
            {offset[0] + (i + 0.5) * h,
             offset[1] + (j + 0.5) * h,
             offset[2] + (k + 0.5) * h}
          );
          patch.values.insert(patch.values.end(), values.begin(), values.end());
        }
      }
    }
    return patch;
  }

  /** The box around centre with halfWidth as patches x patches x patches
   * patches of volumesPerAxis volumes per axis */
  inline Region makeRegion(
    const Field& field,
    const Point& centre,
    double       halfWidth,
    int          patches,
    int          volumesPerAxis
  ) {
    Region       region;
    const double size = 2.0 * halfWidth / patches;
    for (int c = 0; c < patches * patches * patches; c++) {
      region.patches.push_back(makePatch(
        {centre[0] - halfWidth + (c % patches) * size,
         centre[1] - halfWidth + (c / patches % patches) * size,
         centre[2] - halfWidth + (c / (patches * patches)) * size},
        size,
        volumesPerAxis,
        field
      ));
    }
    return region;
  }

  /** All fields phi(x): enough for the puncture tracking, which reads phi
   * only */
  inline Field phiOnly(const std::function<double(const Point&)>& phi) {
    return [phi](const Point& x) {
      std::array<double, Fields> values;
      values.fill(phi(x));
      return values;
    };
  }

  struct Puncture {
    Point  position;
    double mass;
  };

  /**
   * Brill-Lindquist data: time symmetric, conformally flat, gammaTilde =
   * delta, ATilde = 0, trace K = 0 and phi = psi^-2 with psi = 1 + sum of
   * m/(2r). One puncture is Schwarzschild in isotropic coordinates.
   */
  inline Field brillLindquist(const std::vector<Puncture>& punctures) {
    return [punctures](const Point& x) {
      double psi = 1.0;
      for (const Puncture& p : punctures) {
        const double r = std::sqrt(
          (x[0] - p.position[0]) * (x[0] - p.position[0])
          + (x[1] - p.position[1]) * (x[1] - p.position[1])
          + (x[2] - p.position[2]) * (x[2] - p.position[2])
        );
        psi += p.mass / (2.0 * r);
      }
      std::array<double, Fields> values{};
      values[0] = values[3] = values[5] = 1.0;
      values[Fields - 1]                = 1.0 / (psi * psi);
      return values;
    };
  }

  /**
   * Time symmetric, conformally flat and spherically symmetric data, whose
   * areal radius r psi^2 = r + 1 + 1/(4r) + 0.5 exp(-((r - 0.45)/0.12)^2)
   * is Schwarzschild of mass 1 plus a bump. With K = 0 every sphere where
   * the areal radius has an extremum is marginally trapped: the horizon at
   * r = 0.676 (M_irr = 1.030), a maximal sphere at r = 0.446 (1.253) and a
   * minimal one at r = 0.292 (1.118). Both inner spheres have a larger area
   * than the horizon, as the inner common surface after a merger.
   */
  inline Field nestedSpheres() {
    return [](const Point& x) {
      const double r  = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
      const double q  = (r - 0.45) / 0.12;
      const double rr = r + 1.0 + 0.25 / r + 0.5 * std::exp(-q * q);
      std::array<double, Fields> values{};
      values[0] = values[3] = values[5] = 1.0;
      values[Fields - 1]                = r / rr;
      return values;
    };
  }

  /**
   * As nestedSpheres(), with areal radius r + 1 + 1/(4r) - exp(-((r -
   * 0.2)/0.07)^2): the horizon at r = 0.5 (M_irr = 1), a maximal sphere at
   * r = 0.337 (1.029) and a minimal one at r = 0.212 (0.710), which has half
   * the area of the horizon.
   */
  inline Field innerSphere() {
    return [](const Point& x) {
      const double r  = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
      const double q  = (r - 0.2) / 0.07;
      const double rr = r + 1.0 + 0.25 / r - std::exp(-q * q);
      std::array<double, Fields> values{};
      values[0] = values[3] = values[5] = 1.0;
      values[Fields - 1]                = r / rr;
      return values;
    };
  }

  /**
   * As nestedSpheres(), with areal radius r + 1 + 1/(4r) + 0.8 exp(-((r -
   * 0.3)/0.15)^2): the horizon at r = 0.608 (M_irr = 1.015), a maximal
   * sphere at r = 0.258 (1.483) and a minimal one at r = 0.216 (1.479). The
   * finder converges to the maximal sphere from spheres up to 1.5 times its
   * radius and to the horizon from 2 times.
   */
  inline Field wideInnerSphere() {
    return [](const Point& x) {
      const double r  = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
      const double q  = (r - 0.3) / 0.15;
      const double rr = r + 1.0 + 0.25 / r + 0.8 * std::exp(-q * q);
      std::array<double, Fields> values{};
      values[0] = values[3] = values[5] = 1.0;
      values[Fields - 1]                = r / rr;
      return values;
    };
  }

  /** Index of phi in the values of a patch */
  inline std::size_t phiIndex(const Patch& patch, int i, int j, int k) {
    const int n = patch.volumesPerAxis;
    return static_cast<std::size_t>(((k * n + j) * n + i) * Fields + Fields - 1);
  }

  /** Iterations of the randomised tests: HORIZONS_TEST_ITERATIONS times
   * fallback, so a long run can ask for more */
  inline int iterations(int fallback) {
    const char* factor = std::getenv("HORIZONS_TEST_ITERATIONS");
    return factor == nullptr ? fallback : fallback * std::max(1, std::atoi(factor));
  }

  inline double distance(const Point& a, const Point& b) {
    return std::sqrt(
      (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1])
      + (a[2] - b[2]) * (a[2] - b[2])
    );
  }

  inline bool isFinite(const Point& p) {
    return std::isfinite(p[0]) and std::isfinite(p[1]) and std::isfinite(p[2]);
  }
} // namespace exagrype::horizons::tests
