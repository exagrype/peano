#include "../require-asserts.h"

#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../../ah-search.h"
#include "../../peano-input.h"
#include "../../spacetimes.h"

namespace exahype2::ccz4::ahf::tests::peano_input {

/**
 * A patch of Brill-Lindquist data with lower corner offset: gammaTilde =
 * delta, ATilde = 0, trace K = 0 and phi = psi^-2 at the volume centres.
 */
PeanoPatch MakePatch(const BrillLindquist& spacetime,
                     const std::array<double, 3>& offset, double size,
                     int volumesPerAxis) {
  PeanoPatch patch{.offset = offset,
                   .size = size,
                   .volumesPerAxis = volumesPerAxis};
  const double h = patch.volumeSize();
  for (int k = 0; k < volumesPerAxis; ++k) {
    for (int j = 0; j < volumesPerAxis; ++j) {
      for (int i = 0; i < volumesPerAxis; ++i) {
        const FieldVector<double> x{offset[0] + (i + 0.5) * h,
                                    offset[1] + (j + 0.5) * h,
                                    offset[2] + (k + 0.5) * h};
        const double psi = spacetime.psi(x);
        const std::array<double, NumberOfCompactFields> fields{
          1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0,
          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / (psi * psi)};
        patch.values.insert(patch.values.end(), fields.begin(), fields.end());
      }
    }
  }
  return patch;
}

/**
 * [-1, 1]^3 as 3 x 3 x 3 patches, with the centre patch refined once more
 * into 3 x 3 x 3 patches, as a Peano mesh with one level of refinement
 * around the puncture at the origin.
 */
PeanoGridData MakeAdaptiveMesh(const BrillLindquist& spacetime,
                               int volumesPerAxis) {
  PeanoGridData mesh;
  const double coarse = 2.0 / 3.0;
  const double fine = coarse / 3.0;
  for (int k = 0; k < 3; ++k) {
    for (int j = 0; j < 3; ++j) {
      for (int i = 0; i < 3; ++i) {
        const std::array<double, 3> offset{
          -1.0 + i * coarse, -1.0 + j * coarse, -1.0 + k * coarse};
        if (i != 1 || j != 1 || k != 1) {
          mesh.patches.push_back(
            MakePatch(spacetime, offset, coarse, volumesPerAxis));
          continue;
        }
        for (int c = 0; c < 27; ++c) {
          const std::array<double, 3> fineOffset{offset[0] + (c % 3) * fine,
                                                 offset[1] + (c / 3 % 3) * fine,
                                                 offset[2] + (c / 9) * fine};
          mesh.patches.push_back(
            MakePatch(spacetime, fineOffset, fine, volumesPerAxis));
        }
      }
    }
  }
  return mesh;
}

void TestVolumeCentresAndFields() {
  const BrillLindquist spacetime = BrillLindquist::single(1.0);
  PeanoGridData mesh;
  mesh.patches.push_back(MakePatch(spacetime, {0.5, -1.0, 2.0}, 0.5, 2));

  GridData grid;
  grid.coordinates.push_back({9.0, 9.0, 9.0});
  const std::size_t skipped = ReadGridFromPeano(mesh, grid);

  assert(skipped == 0);
  assert(grid.isConsistent());
  assert(grid.numberOfPoints() == 8);
  // x runs fastest: volume 1 is (i,j,k) = (1,0,0), volume 2 is (0,1,0).
  assert(grid.coordinates[0].x == 0.625 && grid.coordinates[0].y == -0.875 &&
         grid.coordinates[0].z == 2.125);
  assert(grid.coordinates[1].x == 0.875 && grid.coordinates[1].y == -0.875);
  assert(grid.coordinates[2].x == 0.625 && grid.coordinates[2].y == -0.625);
  assert(grid.coordinates[7].z == 2.375);
  for (std::size_t field = 0; field < NumberOfCompactFields; ++field) {
    assert(grid.values[3 * NumberOfCompactFields + field] ==
           mesh.patches[0].values[3 * NumberOfCompactFields + field]);
  }

  std::cout << "ReadGridFromPeano puts one point at every volume centre, x "
               "fastest, and copies the fourteen fields unchanged"
            << std::endl;
}

void TestUnusableVolumesAreSkipped() {
  const BrillLindquist spacetime = BrillLindquist::single(1.0);
  PeanoGridData mesh;
  mesh.patches.push_back(MakePatch(spacetime, {1.0, 1.0, 1.0}, 1.0, 2));
  const std::size_t phi = static_cast<std::size_t>(CompactField::Phi);
  const std::size_t traceK = static_cast<std::size_t>(CompactField::TraceK);
  mesh.patches[0].values[0 * NumberOfCompactFields + phi] =
    0.5 * MinimumPhysicalPhi;
  mesh.patches[0].values[5 * NumberOfCompactFields + traceK] =
    std::numeric_limits<double>::quiet_NaN();

  GridData grid;
  const std::size_t skipped = ReadGridFromPeano(mesh, grid);

  assert(skipped == 2);
  assert(grid.numberOfPoints() == 6);
  assert(grid.isConsistent());
  for (const GridCoordinate& point : grid.coordinates) {
    assert(!(point.x == 1.25 && point.y == 1.25 && point.z == 1.25));
    assert(!(point.x == 1.75 && point.y == 1.25 && point.z == 1.75));
  }

  std::cout << "ReadGridFromPeano leaves out volumes with phi below the safe "
               "threshold or a non-finite field"
            << std::endl;
}

void TestMalformedPatchesThrow() {
  PeanoGridData empty;
  empty.patches.push_back(PeanoPatch{.size = 1.0, .volumesPerAxis = 0});
  PeanoGridData truncated;
  truncated.patches.push_back(
    PeanoPatch{.size = 1.0, .volumesPerAxis = 2, .values = {1.0, 2.0}});

  for (const PeanoGridData* mesh : {&empty, &truncated}) {
    GridData grid;
    bool threw = false;
    try {
      (void)ReadGridFromPeano(*mesh, grid);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    assert(threw);
  }

  std::cout << "ReadGridFromPeano rejects patches without volumes or with "
               "the wrong number of values"
            << std::endl;
}

// Schwarzschild in isotropic coordinates has its horizon at r = M/2 with
// irreducible mass M. The finder has to find it on the data of a mesh with
// two levels, i.e. across patches of different resolution.
void TestFinderFindsHorizonOnAdaptiveMesh() {
  const double mass = 1.0;
  const BrillLindquist spacetime = BrillLindquist::single(mass);
  GridData grid;
  const std::size_t skipped =
    ReadGridFromPeano(MakeAdaptiveMesh(spacetime, 8), grid);
  // phi = psi^-2 is below the safe threshold within r = 1/18 of the
  // puncture: 8 + 24 volumes of the finest patches
  assert(skipped == 32);
  assert(grid.numberOfPoints() + skipped == (2 * 27 - 1) * 8 * 8 * 8);

  AHSearchOptions options;
  options.lMax = 2;
  options.interpolation = {
    .method = CartesianToSurfaceMethod::RadiusWeightedPolynomial,
    .polynomialDegree = 3,
    .supportRadius = 0.25};
  options.solver.massScale = mass;
  // Not a braced list with 0.4 * mass: GCC 13 crashes on it
  AHSearchAttempt attempt;
  attempt.initialRadius = 0.4 * mass;
  options.attempts.push_back(attempt);
  const AHSearchResult result = FindApparentHorizon(grid, options);

  assert(result.converged && result.horizon.has_value());
  assert(std::abs(result.horizon->meanRadius - 0.5 * mass) < 1e-2);
  assert(std::abs(result.horizon->irreducibleMass - mass) < 1e-2);

  std::cout << "The finder finds the Schwarzschild horizon on patches of a "
               "two-level mesh: r = "
            << result.horizon->meanRadius
            << ", M_irr = " << result.horizon->irreducibleMass << std::endl;
}

}  // namespace exahype2::ccz4::ahf::tests::peano_input

int main() {
  using namespace exahype2::ccz4::ahf::tests::peano_input;

  TestVolumeCentresAndFields();
  TestUnusableVolumesAreSkipped();
  TestMalformedPatchesThrow();
  TestFinderFindsHorizonOnAdaptiveMesh();

  std::cout << "All Peano input tests passed" << std::endl;
  return 0;
}
