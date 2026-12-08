// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "Punctures.h"

#include <algorithm>
#include <cmath>


namespace {
  using ::exagrype::horizons::Patch;
  using ::exagrype::horizons::Point;
  using ::exagrype::horizons::Region;

  constexpr int Phi = static_cast<int>(::exahype2::ccz4::ahf::CompactField::Phi
  );
  constexpr int Fields = static_cast<int>(
    ::exahype2::ccz4::ahf::NumberOfCompactFields
  );

  /** Patch which contains p, or nullptr */
  const Patch* findPatch(const Region& region, const Point& p) {
    for (const Patch& patch : region.patches) {
      bool inside = true;
      for (int d = 0; d < 3; d++) {
        inside = inside and p[d] >= patch.offset[d]
                 and p[d] < patch.offset[d] + patch.size;
      }
      if (inside) {
        return &patch;
      }
    }
    return nullptr;
  }

  /** phi of the volume which contains p, if any */
  std::optional<double> phiOfVolume(const Region& region, const Point& p) {
    const Patch* patch = findPatch(region, p);
    if (patch == nullptr) {
      return std::nullopt;
    }
    const int n = patch->volumesPerAxis;
    int       i[3];
    for (int d = 0; d < 3; d++) {
      i[d] = std::clamp(
        static_cast<int>(
          std::floor((p[d] - patch->offset[d]) / patch->volumeSize())
        ),
        0,
        n - 1
      );
    }
    return patch->values[((i[2] * n + i[1]) * n + i[0]) * Fields + Phi];
  }

  double distance(const Point& a, const Point& b) {
    return std::sqrt(
      (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1])
      + (a[2] - b[2]) * (a[2] - b[2])
    );
  }
} // namespace


double exagrype::horizons::smallestVolume(const Region& region) {
  double result = std::numeric_limits<double>::infinity();
  for (const Patch& patch : region.patches) {
    result = std::min(result, patch.volumeSize());
  }
  return result;
}


bool exagrype::horizons::boxOverlaps(
  const Point& centre,
  double       halfWidth,
  const Point& x,
  const Point& h
) {
  if (not std::isfinite(halfWidth) or halfWidth <= 0.0) {
    return false;
  }
  for (int d = 0; d < 3; d++) {
    if (not std::isfinite(centre[d])) {
      return false;
    }
    const bool below = x[d] + 0.5 * h[d] < centre[d] - halfWidth;
    const bool above = x[d] - 0.5 * h[d] > centre[d] + halfWidth;
    if (below or above) {
      return false;
    }
  }
  return true;
}


std::optional<exagrype::horizons::Point> exagrype::horizons::
  locatePuncture(const Region& region, const Point& near, double window) {
  double minPhi    = std::numeric_limits<double>::infinity();
  double minVolume = 0.0;
  Point  argmin    = {0.0, 0.0, 0.0};
  for (const Patch& patch : region.patches) {
    const int    n = patch.volumesPerAxis;
    const double h = patch.volumeSize();
    for (int k = 0; k < n; k++) {
      for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) {
          const Point x = {
            patch.offset[0] + (i + 0.5) * h,
            patch.offset[1] + (j + 0.5) * h,
            patch.offset[2] + (k + 0.5) * h};
          if (std::isfinite(window) and distance(x, near) > window) {
            continue;
          }
          const double phi = patch.values[((k * n + j) * n + i) * Fields + Phi];
          if (std::isfinite(phi) and phi < minPhi) {
            minPhi    = phi;
            minVolume = h;
            argmin    = x;
          }
        }
      }
    }
  }
  if (not std::isfinite(minPhi)) {
    return std::nullopt;
  }

  Point position = argmin;
  for (int d = 0; d < 3; d++) {
    Point below = argmin, above = argmin;
    below[d] -= minVolume;
    above[d] += minVolume;
    const std::optional<double> phiBelow = phiOfVolume(region, below);
    const std::optional<double> phiAbove = phiOfVolume(region, above);
    // A non-finite neighbour (ReadGridFromPeano() skips such volumes, but
    // they are in the region) would make the position NaN: keep the
    // position of the volume along this axis
    if (not phiBelow.has_value() or not phiAbove.has_value()
        or not std::isfinite(*phiBelow) or not std::isfinite(*phiAbove)) {
      continue;
    }
    const double curvature = *phiBelow - 2.0 * minPhi + *phiAbove;
    if (not std::isfinite(curvature) or curvature <= 0.0) {
      continue;
    }
    const double shift = 0.5 * (*phiBelow - *phiAbove) / curvature;
    position[d] += std::clamp(shift, -1.0, 1.0) * minVolume;
  }
  return position;
}


exagrype::horizons::Point exagrype::horizons::PunctureTrack::predict(double t
) const {
  Point result;
  for (int d = 0; d < 3; d++) {
    result[d] = position[d] + velocity[d] * (t - time);
  }
  return result;
}


exagrype::horizons::PunctureTrack exagrype::horizons::advance(
  const PunctureTrack& track,
  const Point&         position,
  double               t,
  bool                 updateVelocity
) {
  PunctureTrack result = track;
  if (updateVelocity and track.measured and t > track.time) {
    for (int d = 0; d < 3; d++) {
      result.velocity[d] = (position[d] - track.position[d]) / (t - track.time);
    }
  }
  result.measured = true;
  result.time     = t;
  result.position = position;
  return result;
}


std::string exagrype::horizons::toString(PunctureStatus status) {
  switch (status) {
  case PunctureStatus::Accepted:
    return "accepted";
  case PunctureStatus::NearPrediction:
    return "near-prediction";
  case PunctureStatus::Rejected:
    return "rejected";
  case PunctureStatus::NotFound:
    return "not-found";
  }
  return "unknown";
}


exagrype::horizons::PunctureMeasurement exagrype::horizons::measurePuncture(
  const Region&        region,
  const PunctureTrack& track,
  double               t,
  double               maxSpeed
) {
  PunctureMeasurement        result;
  const std::optional<Point> minimum = locatePuncture(region);
  if (not minimum.has_value()) {
    return result;
  }
  result.status       = PunctureStatus::Accepted;
  result.position     = *minimum;
  result.minimumOfPhi = *minimum;
  if (maxSpeed <= 0.0 or not track.measured or t <= track.time) {
    return result;
  }

  result.predicted = track.predict(t);
  result.window    = maxSpeed * (t - track.time) + 2.0 * smallestVolume(region);
  if (distance(*minimum, result.predicted) <= result.window) {
    return result;
  }
  const std::optional<Point>
    nearPrediction = locatePuncture(region, result.predicted, result.window);
  if (nearPrediction.has_value()) {
    result.status   = PunctureStatus::NearPrediction;
    result.position = *nearPrediction;
  } else {
    result.status = PunctureStatus::Rejected;
  }
  return result;
}
