// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "peano4/utils/Globals.h"
#include "Punctures.h"
#include "tarch/la/Vector.h"
#include "tarch/multicore/BooleanSemaphore.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <optional>
#include <vector>


namespace exagrype {
  namespace horizons {
    class RegionBuffer;
  } // namespace horizons
} // namespace exagrype


/**
 * The region of the mesh which the horizon finder needs, plus the patches
 * collected from it
 *
 * The region is an axis-aligned box. The collector (exagrype.api.CollectRegion)
 * asks overlaps() for each cell in its guard, i.e. the box is read at runtime
 * and not baked into the generated code. Hence, the horizon tracker can move
 * and resize it while the code runs, see HorizonTracker.
 *
 * The buffer also holds what all ranks have to agree on: the box, the track of
 * the puncture, the points around which the mesh refinement may follow the
 * black holes and whether the next time step collects the region once more.
 * The global master decides, synchronise() hands it on to the other ranks.
 *
 * Several spacetrees (threads) add patches concurrently, and an asynchronous
 * search may request a new half width at any time, so all members are
 * protected by a semaphore. The box itself only changes between two grid
 * sweeps, so overlaps() reads it without a lock.
 *
 * There is one buffer per program, i.e. one collected region.
 */
class exagrype::horizons::RegionBuffer {
public:
  static constexpr int MaxRefinementPoints = 4;

  static RegionBuffer& getInstance();

  /** Set the box unless somebody has set it already */
  void initialiseBox(const Point& centre, double halfWidth);

  void setBox(const Point& centre, double halfWidth);

  /** Move the box, keep its size */
  void setCentre(const Point& centre);

  Point  centre() const;
  double halfWidth() const;

  /**
   * Ask for a new half width
   *
   * It only takes effect in applyPendingHalfWidth(), which the global master
   * calls between two sweeps right before synchronise(), so all ranks switch
   * at the same sweep. An asynchronous search may call this at any time.
   */
  void requestHalfWidth(double halfWidth);
  void applyPendingHalfWidth();

  /** Does the cell with centre x and edge lengths h overlap the box? */
  bool overlaps(
    const tarch::la::Vector<Dimensions, double>& x,
    const tarch::la::Vector<Dimensions, double>& h
  ) const;

  void add(Patch&& patch);

  /**
   * Hand out the region and reset the buffer
   *
   * Collective: with MPI, every rank holds only the patches of its part of
   * the mesh. They all go to the global master.
   *
   * @param bytes Size of the patches of the whole region.
   * @return The patches of all ranks on the global master, nothing on the
   *   other ranks.
   */
  std::optional<Region> gather(std::size_t& bytes);

  /** Collective: the other ranks take over the state of the global master */
  void synchronise();

  /** Track of the puncture of a single black hole */
  PunctureTrack puncture() const;

  /**
   * Store a new puncture measurement, see advance(). The puncture also becomes
   * the only refinement point.
   */
  void updatePuncture(const Point& position, double t, bool updateVelocity);

  /** Several black holes: refine around all of these points (at most
   * MaxRefinementPoints) */
  void setRefinementPoints(const std::vector<Point>& points);

  /**
   * Points around which the mesh refinement may follow the black holes:
   * the punctures of the last collection
   *
   * There are none before the first collection. The refinement criterion
   * reads them per volume from all threads, so they are lock-free copies.
   */
  int   numberOfRefinementPoints() const;
  Point refinementPoint(int i) const;

  /**
   * Ask for one more collection right after the next time step, with the box
   * which is set now. The collector then does not move on to its next output
   * time, so the plot phase runs again after one time step.
   */
  void requestRetry(bool retry);
  bool retryRequested() const;

  static constexpr int StateSize = 16 + 3 * MaxRefinementPoints;
  using State                    = std::array<double, StateSize>;

  /**
   * Box, puncture, retry flag and refinement points as plain numbers, see
   * synchronise() and HorizonTracker::restore()
   */
  State state() const;
  void  setState(const State& state);

private:
  RegionBuffer() = default;

  /** Caller holds the semaphore */
  void storeRefinementPoints(const Point* points, int numberOfPoints);

  mutable tarch::multicore::BooleanSemaphore _semaphore;

  std::vector<Patch> _patches;
  std::size_t        _bytes = 0;

  bool   _boxSet           = false;
  Point  _centre           = {0.0, 0.0, 0.0};
  double _halfWidth        = 0.0;
  double _pendingHalfWidth = 0.0;

  PunctureTrack _puncture;

  std::atomic<double> _refinementPoints[MaxRefinementPoints][3] = {};
  std::atomic<int>    _numberOfRefinementPoints                 = 0;
  std::atomic<bool>   _retry                                    = false;
};
