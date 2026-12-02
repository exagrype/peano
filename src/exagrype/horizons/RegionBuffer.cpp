// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "RegionBuffer.h"

#include "tarch/mpi/Rank.h"
#include "tarch/multicore/Lock.h"

#include <algorithm>


namespace {
#ifdef Parallel
  /**
   * Own copy of Peano's communicator, so the collectives of the collection
   * never mix with Peano's messages. All ranks create it in their first
   * collection, which they all run in the same sweep.
   */
  MPI_Comm communicator() {
    static MPI_Comm result = [] {
      MPI_Comm copy;
      MPI_Comm_dup(tarch::mpi::Rank::getInstance().getCommunicator(), &copy);
      return copy;
    }();
    return result;
  }
#endif
} // namespace


exagrype::horizons::RegionBuffer& exagrype::horizons::RegionBuffer::getInstance(
) {
  static RegionBuffer result;
  return result;
}


void exagrype::horizons::RegionBuffer::initialiseBox(
  const Point& centre,
  double       halfWidth
) {
  tarch::multicore::Lock lock(_semaphore);
  if (not _boxSet) {
    _centre    = centre;
    _halfWidth = halfWidth;
    _boxSet    = true;
  }
}


void exagrype::horizons::RegionBuffer::setBox(
  const Point& centre,
  double       halfWidth
) {
  tarch::multicore::Lock lock(_semaphore);
  _centre    = centre;
  _halfWidth = halfWidth;
  _boxSet    = true;
}


void exagrype::horizons::RegionBuffer::setCentre(const Point& centre) {
  tarch::multicore::Lock lock(_semaphore);
  _centre = centre;
  _boxSet = true;
}


exagrype::horizons::Point exagrype::horizons::RegionBuffer::centre() const {
  tarch::multicore::Lock lock(_semaphore);
  return _centre;
}


double exagrype::horizons::RegionBuffer::halfWidth() const {
  tarch::multicore::Lock lock(_semaphore);
  return _halfWidth;
}


void exagrype::horizons::RegionBuffer::requestHalfWidth(double halfWidth) {
  tarch::multicore::Lock lock(_semaphore);
  _pendingHalfWidth = halfWidth;
}


void exagrype::horizons::RegionBuffer::applyPendingHalfWidth() {
  tarch::multicore::Lock lock(_semaphore);
  if (_pendingHalfWidth > 0.0) {
    _halfWidth        = _pendingHalfWidth;
    _pendingHalfWidth = 0.0;
  }
}


bool exagrype::horizons::RegionBuffer::overlaps(
  const tarch::la::Vector<Dimensions, double>& x,
  const tarch::la::Vector<Dimensions, double>& h
) const {
  for (int d = 0; d < 3; d++) {
    const bool below = x[d] + 0.5 * h[d] < _centre[d] - _halfWidth;
    const bool above = x[d] - 0.5 * h[d] > _centre[d] + _halfWidth;
    if (below or above) {
      return false;
    }
  }
  return true;
}


void exagrype::horizons::RegionBuffer::add(Patch&& patch) {
  tarch::multicore::Lock lock(_semaphore);
  _bytes += patch.values.size() * sizeof(double);
  _patches.push_back(std::move(patch));
}


std::optional<exagrype::horizons::Region> exagrype::horizons::RegionBuffer::
  gather(std::size_t& bytes) {
  Region region;
  {
    tarch::multicore::Lock lock(_semaphore);
    region.patches.swap(_patches);
    bytes  = _bytes;
    _bytes = 0;
  }
#ifdef Parallel
  const int root  = tarch::mpi::Rank::getGlobalMasterRank();
  const int ranks = tarch::mpi::Rank::getInstance().getNumberOfRanks();
  if (ranks == 1) {
    return region;
  }

  // Each patch becomes volumes per axis, size, offset and values
  std::vector<double> send;
  for (const Patch& patch : region.patches) {
    send.push_back(patch.volumesPerAxis);
    send.push_back(patch.size);
    send.insert(send.end(), patch.offset.begin(), patch.offset.end());
    send.insert(send.end(), patch.values.begin(), patch.values.end());
  }
  int              count = static_cast<int>(send.size());
  std::vector<int> counts(ranks, 0), displacements(ranks, 0);
  MPI_Gather(
    &count,
    1,
    MPI_INT,
    counts.data(),
    1,
    MPI_INT,
    root,
    communicator()
  );
  const bool          isRoot = tarch::mpi::Rank::getInstance().isGlobalMaster();
  std::vector<double> received;
  if (isRoot) {
    for (int r = 1; r < ranks; r++) {
      displacements[r] = displacements[r - 1] + counts[r - 1];
    }
    received.resize(
      static_cast<std::size_t>(displacements[ranks - 1]) + counts[ranks - 1]
    );
  }
  MPI_Gatherv(
    send.data(),
    count,
    MPI_DOUBLE,
    received.data(),
    counts.data(),
    displacements.data(),
    MPI_DOUBLE,
    root,
    communicator()
  );
  if (not isRoot) {
    return std::nullopt;
  }

  region.patches.clear();
  bytes = 0;
  for (std::size_t i = 0; i < received.size();) {
    Patch patch;
    patch.volumesPerAxis = static_cast<int>(received[i]);
    patch.size           = received[i + 1];
    patch.offset         = {received[i + 2], received[i + 3], received[i + 4]};
    const std::size_t values = patch.numberOfVolumes()
                               * ::exahype2::ccz4::ahf::NumberOfCompactFields;
    const auto first = received.begin() + static_cast<std::ptrdiff_t>(i + 5);
    patch.values.assign(first, first + static_cast<std::ptrdiff_t>(values));
    bytes += values * sizeof(double);
    i += 5 + values;
    region.patches.push_back(std::move(patch));
  }
#endif
  return region;
}


void exagrype::horizons::RegionBuffer::synchronise() {
#ifdef Parallel
  if (tarch::mpi::Rank::getInstance().getNumberOfRanks() == 1) {
    return;
  }
  State s = state();
  MPI_Bcast(
    s.data(),
    StateSize,
    MPI_DOUBLE,
    tarch::mpi::Rank::getGlobalMasterRank(),
    communicator()
  );
  setState(s);
#endif
}


exagrype::horizons::PunctureTrack exagrype::horizons::RegionBuffer::puncture(
) const {
  tarch::multicore::Lock lock(_semaphore);
  return _puncture;
}


void exagrype::horizons::RegionBuffer::
  updatePuncture(const Point& position, double t, bool updateVelocity) {
  tarch::multicore::Lock lock(_semaphore);
  _puncture = advance(_puncture, position, t, updateVelocity);
  storeRefinementPoints(&position, 1);
}


void exagrype::horizons::RegionBuffer::setRefinementPoints(
  const std::vector<Point>& points
) {
  tarch::multicore::Lock lock(_semaphore);
  storeRefinementPoints(points.data(), static_cast<int>(points.size()));
}


int exagrype::horizons::RegionBuffer::numberOfRefinementPoints() const {
  return _numberOfRefinementPoints.load(std::memory_order_relaxed);
}


exagrype::horizons::Point exagrype::horizons::RegionBuffer::refinementPoint(
  int i
) const {
  return {
    _refinementPoints[i][0].load(std::memory_order_relaxed),
    _refinementPoints[i][1].load(std::memory_order_relaxed),
    _refinementPoints[i][2].load(std::memory_order_relaxed)};
}


void exagrype::horizons::RegionBuffer::requestRetry(bool retry) {
  _retry.store(retry, std::memory_order_relaxed);
}


bool exagrype::horizons::RegionBuffer::retryRequested() const {
  return _retry.load(std::memory_order_relaxed);
}


exagrype::horizons::RegionBuffer::State exagrype::horizons::RegionBuffer::state(
) const {
  tarch::multicore::Lock lock(_semaphore);
  State                  s = {
    _centre[0],
    _centre[1],
    _centre[2],
    _halfWidth,
    _boxSet ? 1.0 : 0.0,
    _puncture.position[0],
    _puncture.position[1],
    _puncture.position[2],
    _puncture.velocity[0],
    _puncture.velocity[1],
    _puncture.velocity[2],
    _puncture.time,
    _puncture.measured ? 1.0 : 0.0,
    retryRequested() ? 1.0 : 0.0,
    0.0,
    static_cast<double>(numberOfRefinementPoints())};
  for (int i = 0; i < MaxRefinementPoints; i++) {
    const Point p = refinementPoint(i);
    for (int d = 0; d < 3; d++) {
      s[16 + 3 * i + d] = p[d];
    }
  }
  return s;
}


void exagrype::horizons::RegionBuffer::setState(const State& s) {
  tarch::multicore::Lock lock(_semaphore);
  _centre            = {s[0], s[1], s[2]};
  _halfWidth         = s[3];
  _boxSet            = s[4] != 0.0;
  _puncture.position = {s[5], s[6], s[7]};
  _puncture.velocity = {s[8], s[9], s[10]};
  _puncture.time     = s[11];
  _puncture.measured = s[12] != 0.0;
  requestRetry(s[13] != 0.0);
  std::array<Point, MaxRefinementPoints> points;
  for (int i = 0; i < MaxRefinementPoints; i++) {
    points[i] = {s[16 + 3 * i], s[17 + 3 * i], s[18 + 3 * i]};
  }
  storeRefinementPoints(points.data(), static_cast<int>(s[15]));
}


void exagrype::horizons::RegionBuffer::storeRefinementPoints(
  const Point* points,
  int          numberOfPoints
) {
  numberOfPoints = std::clamp(numberOfPoints, 0, MaxRefinementPoints);
  for (int i = 0; i < numberOfPoints; i++) {
    for (int d = 0; d < 3; d++) {
      _refinementPoints[i][d].store(points[i][d], std::memory_order_relaxed);
    }
  }
  _numberOfRefinementPoints.store(numberOfPoints, std::memory_order_relaxed);
}
