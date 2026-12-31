// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "HorizonSearch.h"
#include "RegionBuffer.h"
#include "tarch/logging/Log.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <functional>
#include <limits>
#include <string>
#include <thread>
#include <vector>


namespace exagrype {
  namespace horizons {
    class HorizonTracker;
  } // namespace horizons
} // namespace exagrype


/**
 * Runs the apparent-horizon finder on the region collected in memory
 *
 * exagrype.api.CollectRegion copies the patches overlapping the box of the
 * RegionBuffer in its plot sweep and calls collect() at the end of the sweep.
 * collect() gathers the region on the global master, tracks the punctures,
 * moves and resizes the box for the next collection and runs the finder.
 * Each collection appends one line per horizon to <prefix>.csv and one line
 * to <prefix>-timing.csv, which records how long the collection blocked the
 * simulation, and its state to <prefix>-state.txt, from which a simulation
 * restarted from a checkpoint continues (restore()).
 *
 * The finder only runs on the global master: blocking or, with
 * Configuration::async, in a background thread, while the simulation goes
 * on. A search works on its own copy of the region, so the mesh may change
 * meanwhile. At most one search runs at a time: a new search first waits for
 * the previous one, so each starts from the surfaces of the previous one, as
 * the blocking searches do. The searches never call MPI. See
 * src/exagrype/horizons/adrs/0002-the-search-runs-in-a-thread-of-its-own.md.
 *
 * There is one tracker per program, as there is one RegionBuffer.
 */
class exagrype::horizons::HorizonTracker {
public:
  /** What CollectRegion's arguments ask for, see exagrype.api.CollectRegion */
  struct Configuration {
    /** x, y, z and mass of each black hole at the start */
    std::vector<std::array<double, 4>> blackHoles;
    /** Time between two collections */
    double        interval = 1.0;
    SearchOptions search;
    /** Move the box to where the black holes will be at the next collection */
    bool follow = false;
    /** Single black hole: reject jumps of the puncture, see measurePuncture();
     * 0: off */
    double maxPunctureSpeed = 0.0;
    /** Several black holes: look for a common horizon at every collection */
    bool tryCommonAlways = false;
    /** Resize the box after each search to what the horizons need */
    bool   autoSize           = false;
    double maxHalfWidth       = 4.0;
    double minMarginInVolumes = 0.0;
    /** Single black hole, blocking search: collect again with a larger box if
     * the data do not suffice */
    bool retry      = false;
    int  maxRetries = 3;
    /** Run the finder in a background thread */
    bool async = false;
    /** Path and file name prefix of the output files */
    std::string outputFilePrefix = "horizons";
  };

  static HorizonTracker& getInstance();

  /**
   * One collection at time t, at the end of the collector's plot sweep
   *
   * Collective: all ranks call it in the same sweep.
   */
  void collect(double t, const Configuration& configuration);

  /**
   * Continue from a checkpoint at time t
   *
   * The global master takes the state of the last collection up to t from
   * <prefix>-state.txt: the punctures with their groups and velocities, the
   * surfaces the next search starts from, the box and whether that
   * collection asked for a retry. It drops the lines
   * after t from the output files, which a run beyond the checkpoint has
   * written, and the following collections append to them. The other ranks
   * take over the box. Without such a state, the tracker starts afresh as
   * at the first collection and says so.
   *
   * The state is not part of the checkpoint's meta data: every rank writes
   * them into its own file, the checkpoint reader takes them from whichever
   * file comes first, and only the global master knows the punctures and
   * surfaces.
   *
   * Collective: the solver calls it on all ranks once it has restored its
   * time stamps from a checkpoint
   * (exahype2.api.Solver.Solver.Plotter.create_restore_from_checkpoint()).
   */
  void restore(double t, const std::string& outputFilePrefix);

  /** Wait for the running search, if any. Returns the seconds waited. */
  double wait();

  /** Waits for the last search */
  ~HorizonTracker();

private:
  static tarch::logging::Log _log;

  HorizonTracker() = default;

  /**
   * Single black hole
   *
   * Track the puncture, move the box to where the black hole will be at the
   * next collection (follow) and run the finder.
   *
   * With autoSize, the box becomes 1.3 times the largest radius of the
   * horizon plus the interpolation support plus the distance the black hole
   * moves until the next collection plus minMarginInVolumes volumes, at most
   * maxHalfWidth. Without a horizon, it grows by 25%. A blocking search
   * applies the new size to the next collection, an asynchronous one to the
   * collection after the next one.
   *
   * With retry, a blocking search which needs data beyond the region does
   * not wait for the next output time: the box grows right away (to the
   * auto size if the horizon was found, else by 50%, at most maxHalfWidth)
   * and the region is collected once more right after the next time step,
   * at most maxRetries times in a row. See
   * src/exagrype/horizons/adrs/0003-a-retry-keeps-the-collector-active.md.
   */
  void collectOneBlackHole(double t, const Configuration& configuration);

  /**
   * Several black holes
   *
   * Track every puncture (trackPunctures()) and run the finder's N-hole
   * workflow, i.e. individual plus common horizons. Punctures closer than
   * two volumes have merged: from then on, they are one black hole with the
   * id of their common horizon.
   *
   * With follow, the box moves to the centre of the positions predicted for
   * the next collection. With autoSize, every horizon found has to fit in,
   * seen from that centre. If a black hole has no horizon, the box grows by
   * 25% instead.
   */
  void collectSeveralBlackHoles(double t, const Configuration& configuration);

  /** Run search now or in the background. Returns the seconds waited for the
   * previous search. */
  double run(std::function<void()>&& search, bool async);

  /** What restore() takes over from a collection, besides the surfaces */
  struct State {
    double                        t          = 0.0;
    int                           collection = 0;
    int                           retries    = 0;
    double                        lastTime   = 0.0;
    std::vector<Point>            positions;
    std::vector<Point>            velocities;
    std::vector<std::vector<int>> groups;
    RegionBuffer::State           buffer{};
    /** What a blocking search asked for with autoSize, else not finite */
    double nextHalfWidth = std::numeric_limits<double>::quiet_NaN();
    /** What an asynchronous search asked for with autoSize, which the
     * collection after the next one applies, else not finite */
    double pendingHalfWidth = std::numeric_limits<double>::quiet_NaN();
  };

  /** The state right after the collection of index collection at t */
  State state(double t, int collection) const;

  /**
   * Append state and the previous surfaces to <prefix>-state.txt as one
   * line of numbers and ids, see restore(). The search calls it once it has
   * updated the surfaces.
   */
  void writeState(const std::string& prefix, const State& state) const;

  /** Take over a line of writeState(). False if it is broken. */
  bool readState(const std::string& line);

  struct Row;
  void writeHorizons(
    int                     index,
    const std::string&      prefix,
    const std::vector<Row>& rows
  ) const;
  void writeTiming(
    int                                   index,
    const std::string&                    prefix,
    double                                t,
    bool                                  async,
    std::chrono::steady_clock::time_point entered,
    double                                waited,
    double                                halfWidth,
    std::size_t                           patches,
    std::size_t                           bytes
  ) const;

  std::thread _search;

  /** Collections so far, the index of the next one */
  int _collections = 0;

  /** Single black hole: retries in a row */
  int _retries = 0;

  /** Only the running search reads and writes them */
  PreviousSurfaces _previousSurfaces;

  /** Several black holes: tracked punctures, see collectSeveralBlackHoles() */
  std::vector<Point>            _positions;
  std::vector<Point>            _velocities;
  std::vector<std::vector<int>> _groups;
  double                        _lastTime = 0.0;
};
