#ifndef APPARENT_HORIZON_FINDER_PEANO_INPUT_H_
#define APPARENT_HORIZON_FINDER_PEANO_INPUT_H_

#include "ahf-data.h"

#include <array>
#include <cstddef>
#include <vector>

namespace exahype2::ccz4::ahf {

/**
 * One cubic patch of finite volumes, copied out of a running Peano mesh.
 *
 * offset is the lower corner of the patch, size its edge length and
 * volumesPerAxis the number of volumes along each axis. values holds the
 * fourteen AHF fields of every volume in CompactField order. Volume (i,j,k)
 * starts at ((k * volumesPerAxis + j) * volumesPerAxis + i) *
 * NumberOfCompactFields, i.e. x runs fastest, as in Peano's patches.
 */
struct PeanoPatch {
  std::array<double, 3> offset{0.0, 0.0, 0.0};
  double size = 0.0;
  int volumesPerAxis = 0;
  std::vector<double> values;

  /** Edge length of one volume. */
  double volumeSize() const { return size / volumesPerAxis; }

  std::size_t numberOfVolumes() const {
    const std::size_t n = static_cast<std::size_t>(volumesPerAxis);
    return n * n * n;
  }
};

/**
 * The patches of a region of the Peano mesh, as a collector hands them over.
 *
 * The patches may stem from different levels of an adaptive mesh. They must
 * not overlap: each patch is a leaf of the mesh.
 */
struct PeanoGridData {
  std::vector<PeanoPatch> patches;
};

/**
 * Load a grid dataset from patches of a running Peano simulation.
 *
 * This is the in-memory counterpart of ReadGridFromFile(): the collector of
 * the running code copies the patches that overlap a region of interest,
 * and this routine turns them into the finder's input. Every volume becomes
 * one point of the grid dataset at the centre of the volume, with the
 * fourteen compact fields as they are.
 *
 * Volumes with a non-finite field or with phi below MinimumPhysicalPhi are
 * left out. phi vanishes at a puncture, so these are the volumes at or right
 * next to it, which a horizon never touches.
 *
 * @param peanoGridData   the collected patches.
 * @param gridData        output; any previous content is overwritten.
 * @return the number of volumes left out.
 * @throws std::invalid_argument if a patch holds no volume or its values do
 *         not match its number of volumes.
 */
std::size_t ReadGridFromPeano(const PeanoGridData& peanoGridData,
                              GridData& gridData);

}  // namespace exahype2::ccz4::ahf

#endif  // APPARENT_HORIZON_FINDER_PEANO_INPUT_H_
