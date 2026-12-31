// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "Punctures.h"

#include <algorithm>
#include <cmath>
#include <vector>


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

  struct Volume {
    Point  centre;
    double size;
    double phi;
  };

  /** The volume which contains p, if any */
  std::optional<Volume> volumeAt(const Region& region, const Point& p) {
    const Patch* patch = findPatch(region, p);
    if (patch == nullptr) {
      return std::nullopt;
    }
    const int    n = patch->volumesPerAxis;
    const double h = patch->volumeSize();
    int          i[3];
    Volume       result{.centre = {0.0, 0.0, 0.0}, .size = h, .phi = 0.0};
    for (int d = 0; d < 3; d++) {
      i[d] = std::clamp(
        static_cast<int>(std::floor((p[d] - patch->offset[d]) / h)), 0, n - 1
      );
      result.centre[d] = patch->offset[d] + (i[d] + 0.5) * h;
    }
    result.phi = patch->values[((i[2] * n + i[1]) * n + i[0]) * Fields + Phi];
    return result;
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

  /**
   * Descend from a volume along its neighbours to a minimum of phi: each
   * step lowers phi, so the descent ends. Non-finite volumes do not take
   * part.
   */
  Volume descend(const Region& region, Volume volume) {
    bool moved = true;
    while (moved) {
      moved       = false;
      Volume best = volume;
      for (int d = 0; d < 3; d++) {
        for (const double sign : {-1.0, 1.0}) {
          Point next = volume.centre;
          next[d] += sign * volume.size;
          const std::optional<Volume> neighbour = volumeAt(region, next);
          if (neighbour.has_value() and std::isfinite(neighbour->phi)
              and neighbour->phi < best.phi) {
            best = *neighbour;
          }
        }
      }
      if (best.phi < volume.phi) {
        volume = best;
        moved  = true;
      }
    }
    return volume;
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

  // The minimum within the window need not be one of the region: the
  // puncture may have just left the window, or the window holds the slope
  // of the well of another puncture only. Descend along the neighbours to a
  // minimum of the region, once from the minimum within the window and once
  // from the volume at near. The latter finds a shallow well at near, e.g.
  // of a light black hole, whose window also reaches the steep slope of a
  // heavy one. A minimum counts if it lies within the window plus two
  // volumes, and the lower one wins; if neither does, the window holds no
  // puncture.
  if (std::isfinite(window)) {
    std::optional<Volume> found;
    std::vector<Volume>   starts = {
      {.centre = argmin, .size = minVolume, .phi = minPhi}};
    const std::optional<Volume> atNear = volumeAt(region, near);
    if (atNear.has_value() and std::isfinite(atNear->phi)) {
      starts.push_back(*atNear);
    }
    for (const Volume& start : starts) {
      const Volume minimum = descend(region, start);
      if (distance(minimum.centre, near) <= window + 2.0 * minimum.size
          and (not found.has_value() or minimum.phi < found->phi)) {
        found = minimum;
      }
    }
    if (not found.has_value()) {
      return std::nullopt;
    }
    argmin    = found->centre;
    minVolume = found->size;
    minPhi    = found->phi;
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


std::vector<exagrype::horizons::MinimumOfPhi> exagrype::horizons::
  minimaOfPhi(const Region& region) {
  std::vector<MinimumOfPhi> candidates;
  std::vector<double>       sizes;
  for (const Patch& patch : region.patches) {
    const int    n     = patch.volumesPerAxis;
    const double h     = patch.volumeSize();
    const auto   phiOf = [&](int i, int j, int k) {
      return patch.values[((k * n + j) * n + i) * Fields + Phi];
    };
    for (int k = 0; k < n; k++) {
      for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) {
          const double phi = phiOf(i, j, k);
          if (not std::isfinite(phi)) {
            continue;
          }
          const Point centre = {
            patch.offset[0] + (i + 0.5) * h,
            patch.offset[1] + (j + 0.5) * h,
            patch.offset[2] + (k + 0.5) * h};
          // Neighbours within the patch first, as they are cheap
          bool               minimum = true;
          std::vector<Point> outside;
          for (int d = 0; d < 3 and minimum; d++) {
            for (const int step : {-1, 1}) {
              int index[3] = {i, j, k};
              index[d] += step;
              if (index[d] >= 0 and index[d] < n) {
                const double other = phiOf(index[0], index[1], index[2]);
                minimum = minimum and std::isfinite(other) and other >= phi;
              } else {
                Point next = centre;
                next[d] += step * h;
                outside.push_back(next);
              }
            }
          }
          for (const Point& next : outside) {
            const std::optional<Volume> neighbour = minimum
                                                      ? volumeAt(region, next)
                                                      : std::nullopt;
            minimum = minimum and neighbour.has_value()
                      and std::isfinite(neighbour->phi)
                      and neighbour->phi >= phi;
          }
          if (minimum) {
            const std::optional<Point>
              position = locatePuncture(region, centre, h);
            candidates.push_back(
              {.position = position.value_or(centre), .phi = phi}
            );
            sizes.push_back(h);
          }
        }
      }
    }
  }

  // Volumes of equal phi, e.g. on both sides of a puncture on a face, are
  // one minimum: the lower one stays
  std::vector<std::size_t> order(candidates.size());
  for (std::size_t m = 0; m < order.size(); m++) {
    order[m] = m;
  }
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return candidates[a].phi < candidates[b].phi;
  });
  std::vector<MinimumOfPhi> result;
  std::vector<double>       kept;
  for (const std::size_t m : order) {
    bool distinct = true;
    for (std::size_t r = 0; r < result.size(); r++) {
      distinct = distinct
                 and distance(candidates[m].position, result[r].position)
                       > 2.0 * std::max(sizes[m], kept[r]);
    }
    if (distinct) {
      result.push_back(candidates[m]);
      kept.push_back(sizes[m]);
    }
  }
  return result;
}


std::optional<double> exagrype::horizons::
  phiAt(const Region& region, const Point& x) {
  return phiOfVolume(region, x);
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
