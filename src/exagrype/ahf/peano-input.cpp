#include "peano-input.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace exahype2::ccz4::ahf {

std::size_t ReadGridFromPeano(const PeanoGridData& peanoGridData,
                              GridData& gridData) {
  std::size_t volumes = 0;
  for (const PeanoPatch& patch : peanoGridData.patches) {
    if (patch.volumesPerAxis <= 0 || !(patch.size > 0.0)) {
      throw std::invalid_argument(
        "ReadGridFromPeano: a patch holds no volume");
    }
    const std::size_t expected =
      patch.numberOfVolumes() * NumberOfCompactFields;
    if (patch.values.size() != expected) {
      throw std::invalid_argument(
        "ReadGridFromPeano: a patch of " +
        std::to_string(patch.numberOfVolumes()) + " volumes holds " +
        std::to_string(patch.values.size()) + " values");
    }
    volumes += patch.numberOfVolumes();
  }

  gridData.coordinates.clear();
  gridData.values.clear();
  gridData.coordinates.reserve(volumes);
  gridData.values.reserve(volumes * NumberOfCompactFields);

  const std::size_t phi = static_cast<std::size_t>(CompactField::Phi);
  std::size_t skipped = 0;
  for (const PeanoPatch& patch : peanoGridData.patches) {
    const int n = patch.volumesPerAxis;
    const double h = patch.volumeSize();
    for (int k = 0; k < n; ++k) {
      for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
          const std::size_t volume =
            (static_cast<std::size_t>(k) * n + j) * n + i;
          const double* fields =
            patch.values.data() + volume * NumberOfCompactFields;
          bool usable = fields[phi] >= MinimumPhysicalPhi;
          for (std::size_t field = 0; usable && field < NumberOfCompactFields;
               ++field) {
            usable = std::isfinite(fields[field]);
          }
          if (!usable) {
            ++skipped;
            continue;
          }
          gridData.coordinates.push_back({patch.offset[0] + (i + 0.5) * h,
                                          patch.offset[1] + (j + 0.5) * h,
                                          patch.offset[2] + (k + 0.5) * h});
          gridData.values.insert(gridData.values.end(), fields,
                                 fields + NumberOfCompactFields);
        }
      }
    }
  }
  return skipped;
}

}  // namespace exahype2::ccz4::ahf
