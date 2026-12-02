// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "HorizonTracker.h"

#include "exagrype/ahf/common-horizon-search.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>


tarch::logging::Log exagrype::horizons::HorizonTracker::_log(
  "exagrype::horizons::HorizonTracker"
);


namespace {
  using ::exagrype::horizons::Point;

  /** Reference of the wall clock column of the timing file: start of the
   * program */
  const std::chrono::steady_clock::time_point programStart = std::chrono::
    steady_clock::now();

  constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

  double secondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::
      duration<double>(std::chrono::steady_clock::now() - start)
        .count();
  }

  double norm(const Point& p) {
    return std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
  }

  double distance(const Point& a, const Point& b) {
    return norm({a[0] - b[0], a[1] - b[1], a[2] - b[2]});
  }

  std::string format(const Point& p) {
    std::ostringstream out;
    out << "(" << p[0] << "," << p[1] << "," << p[2] << ")";
    return out.str();
  }

  /** CSV field without separators */
  std::string field(std::string text) {
    std::replace(text.begin(), text.end(), ',', ';');
    std::replace(text.begin(), text.end(), '\n', ';');
    return text.empty() ? "-" : text;
  }
} // namespace


/** One line of <prefix>.csv: one horizon of one collection */
struct exagrype::horizons::HorizonTracker::Row {
  double      t;
  int         retry;
  Horizon     horizon;
  Point       puncture       = {NaN, NaN, NaN};
  Point       velocity       = {NaN, NaN, NaN};
  std::string punctureStatus = "-";
  Point       box;
  double      halfWidth;
  double      margin = NaN;
  std::size_t patches;
  std::size_t bytes;
  std::size_t points;
  std::size_t skipped;
  double      seconds;
  std::string message;
};


exagrype::horizons::HorizonTracker& exagrype::horizons::HorizonTracker::
  getInstance() {
  static HorizonTracker result;
  return result;
}


exagrype::horizons::HorizonTracker::~HorizonTracker() { wait(); }


double exagrype::horizons::HorizonTracker::wait() {
  if (not _search.joinable()) {
    return 0.0;
  }
  const auto start = std::chrono::steady_clock::now();
  _search.join();
  return secondsSince(start);
}


double exagrype::horizons::HorizonTracker::run(
  std::function<void()>&& search,
  bool                    async
) {
  const double waited = wait();
  if (async) {
    _search = std::thread(std::move(search));
  } else {
    search();
  }
  return waited;
}


void exagrype::horizons::HorizonTracker::collect(
  double               t,
  const Configuration& configuration
) {
  if (configuration.blackHoles.size() == 1) {
    collectOneBlackHole(t, configuration);
  } else {
    collectSeveralBlackHoles(t, configuration);
  }
}


void exagrype::horizons::HorizonTracker::collectOneBlackHole(
  double               t,
  const Configuration& configuration
) {
  const auto    entered = std::chrono::steady_clock::now();
  RegionBuffer& buffer  = RegionBuffer::getInstance();
  const bool    isRetry = buffer.retryRequested();
  buffer.requestRetry(false);
  // A blocking search can change the box (auto size, retry) for the very
  // next collection: the global master then sends the box once more after
  // the search
  const bool syncAfterSearch = not configuration.async;

  std::size_t           bytes    = 0;
  std::optional<Region> gathered = buffer.gather(bytes);
  if (not gathered.has_value()) {
    buffer.synchronise();
    if (syncAfterSearch) {
      buffer.synchronise();
    }
    return;
  }
  if (not isRetry) {
    _retries = 0;
  }
  const int    retry     = _retries;
  const Point  box       = buffer.centre();
  const double halfWidth = buffer.halfWidth();

  const PunctureMeasurement measurement = measurePuncture(
    *gathered,
    buffer.puncture(),
    t,
    configuration.maxPunctureSpeed
  );
  const PunctureStatus status = measurement.status;
  const bool           jumped = status == PunctureStatus::NearPrediction
                      or status == PunctureStatus::Rejected;
  if (jumped) {
    logInfo(
      "collectOneBlackHole(...)",
      "t="
        << t << ": the minimum of phi at " << format(measurement.minimumOfPhi)
        << " is " << distance(measurement.minimumOfPhi, measurement.predicted)
        << " away from the predicted puncture " << format(measurement.predicted)
        << ", more than " << measurement.window << ": "
        << (measurement.status == PunctureStatus::Rejected
              ? "keep the last position"
              : "take the minimum near the prediction")
    );
  }
  const bool measured = status == PunctureStatus::Accepted
                        or status == PunctureStatus::NearPrediction;
  if (measured) {
    buffer.updatePuncture(measurement.position, t, not isRetry);
  }
  const PunctureTrack puncture = buffer.puncture();
  const Point         position = puncture.measured ? puncture.position : box;
  if (configuration.follow and puncture.measured) {
    buffer.setCentre(puncture.predict(t + configuration.interval));
  }
  buffer.applyPendingHalfWidth();
  buffer.synchronise();

  const int index = _collections++;

  // What a blocking search tells the code after it, see retry
  struct Outcome {
    bool   needsMoreData   = false;
    bool   found           = false;
    double wantedHalfWidth = 0.0;
  };
  auto outcome = std::make_shared<Outcome>();

  const std::size_t patches = gathered->patches.size();

  auto search = [=, this, region = std::move(*gathered)]() {
    const BlackHole blackHole{
      .id       = "bh0",
      .position = position,
      .mass     = configuration.blackHoles[0][3]};
    const SearchResult result = findHorizon(
      region,
      blackHole,
      configuration.search,
      _previousSurfaces
    );
    const Horizon& horizon   = result.horizons.at(0);
    const double   volume    = smallestVolume(region);
    const double   support   = configuration.search.supportInVolumes * volume;
    const double   minMargin = configuration.minMarginInVolumes * volume;
    const double   margin
      = horizon.found
          ? dataMargin(region, position, horizon.maxRadius, support)
          : NaN;

    const double motion = norm(puncture.velocity) * configuration.interval;
    const double wanted
      = horizon.found
          ? halfWidthFor(horizon, horizon.centre, support, motion, minMargin)
          : 1.25 * halfWidth;
    if (configuration.autoSize) {
      RegionBuffer::getInstance().requestHalfWidth(
        std::min(wanted, configuration.maxHalfWidth)
      );
    }
    outcome->needsMoreData   = needsMoreData(result, margin, minMargin);
    outcome->found           = horizon.found;
    outcome->wantedHalfWidth = wanted;

    Row row{
      .t              = t,
      .retry          = retry,
      .horizon        = horizon,
      .puncture       = position,
      .velocity       = puncture.velocity,
      .punctureStatus = toString(measurement.status),
      .box            = box,
      .halfWidth      = halfWidth,
      .margin         = margin,
      .patches        = region.patches.size(),
      .bytes          = bytes,
      .points         = result.points,
      .skipped        = result.skipped,
      .seconds        = result.seconds,
      .message        = result.message};
    writeHorizons(index, configuration.outputFilePrefix, {row});

    logInfo(
      "collectOneBlackHole(...)",
      "t="
        << t << ": horizon " << (horizon.found ? "found" : "not found")
        << ", M_irr=" << horizon.irreducibleMass << ", r=[" << horizon.minRadius
        << "," << horizon.maxRadius << "], puncture " << format(position)
        << " (" << toString(measurement.status) << "), box " << format(box)
        << " with half width " << halfWidth << ", margin " << margin << ", "
        << result.points << " points, " << result.seconds << " s"
        << (result.message.empty() ? "" : ": ") << result.message
    );
  };
  const double waited = run(std::move(search), configuration.async);

  const bool mayRetry = configuration.retry and not configuration.async
                        and _retries < configuration.maxRetries;
  if (mayRetry and outcome->needsMoreData) {
    const double grown = std::min(
      outcome->found ? outcome->wantedHalfWidth : 1.5 * halfWidth,
      configuration.maxHalfWidth
    );
    if (grown > 1.001 * halfWidth) {
      _retries++;
      buffer.requestHalfWidth(0.0);
      buffer.setBox(position, grown);
      buffer.requestRetry(true);
      logInfo(
        "collectOneBlackHole(...)",
        "t="
          << t
          << ": the finder needs data beyond the region, collect again "
             "after the next time step with half width "
          << grown << " instead of " << halfWidth << " (retry " << _retries
          << " of at most " << configuration.maxRetries << ")"
      );
    }
  }
  if (syncAfterSearch) {
    buffer.applyPendingHalfWidth();
    buffer.synchronise();
  }
  writeTiming(
    index,
    configuration.outputFilePrefix,
    t,
    configuration.async,
    entered,
    waited,
    halfWidth,
    patches,
    bytes
  );
}


void exagrype::horizons::HorizonTracker::collectSeveralBlackHoles(
  double               t,
  const Configuration& configuration
) {
  const auto    entered         = std::chrono::steady_clock::now();
  RegionBuffer& buffer          = RegionBuffer::getInstance();
  const bool    syncAfterSearch = not configuration.async;

  std::size_t           bytes    = 0;
  std::optional<Region> gathered = buffer.gather(bytes);
  if (not gathered.has_value()) {
    buffer.synchronise();
    if (syncAfterSearch) {
      buffer.synchronise();
    }
    return;
  }
  // Box of this collection, for the output
  const Point  box       = buffer.centre();
  const double halfWidth = buffer.halfWidth();

  const bool firstCollection = _positions.empty();
  if (firstCollection) {
    for (const std::array<double, 4>& blackHole : configuration.blackHoles) {
      _positions.push_back({blackHole[0], blackHole[1], blackHole[2]});
      _velocities.push_back({0.0, 0.0, 0.0});
      _groups.push_back({static_cast<int>(_groups.size())});
    }
  }

  const std::vector<Point> previous = _positions;
  const double             volume   = smallestVolume(*gathered);
  for (std::size_t i = 0; i < _positions.size(); i++) {
    double closest = std::numeric_limits<double>::infinity();
    for (std::size_t j = 0; j < _positions.size(); j++) {
      if (j != i) {
        closest = std::min(closest, distance(_positions[i], _positions[j]));
      }
    }
    const std::optional<Point> found = locatePuncture(
      *gathered,
      _positions[i],
      std::max(0.5 * closest, 2.0 * volume)
    );
    if (found.has_value()) {
      _positions[i] = *found;
    }
  }
  if (not firstCollection and t > _lastTime) {
    for (std::size_t i = 0; i < _positions.size(); i++) {
      for (int d = 0; d < 3; d++) {
        _velocities[i][d] = (_positions[i][d] - previous[i][d])
                            / (t - _lastTime);
      }
    }
  }
  _lastTime = t;

  for (bool merged = true; merged;) {
    merged = false;
    for (std::size_t a = 0; a < _groups.size() and not merged; a++) {
      for (std::size_t b = a + 1; b < _groups.size() and not merged; b++) {
        const double gap = distance(
          _positions[_groups[a][0]],
          _positions[_groups[b][0]]
        );
        if (gap < 2.0 * volume) {
          _groups[a]
            .insert(_groups[a].end(), _groups[b].begin(), _groups[b].end());
          _groups.erase(_groups.begin() + static_cast<std::ptrdiff_t>(b));
          merged = true;
          logInfo(
            "collectSeveralBlackHoles(...)",
            "t=" << t << ": punctures closer than " << 2.0 * volume << ", now "
                 << _groups.size() << " black hole(s)"
          );
        }
      }
    }
  }

  // One black hole per group, at the centre of its punctures
  std::vector<BlackHole> blackHoles;
  std::vector<Point>     centres, velocities, predicted;
  double                 maxSpeed = 0.0;
  for (const std::vector<int>& group : _groups) {
    std::vector<int> members = group;
    std::sort(members.begin(), members.end());
    double mass     = 0.0;
    Point  centre   = {0.0, 0.0, 0.0};
    Point  velocity = {0.0, 0.0, 0.0};
    for (int i : members) {
      mass += configuration.blackHoles[i][3];
      for (int d = 0; d < 3; d++) {
        centre[d] += _positions[i][d] / members.size();
        velocity[d] += _velocities[i][d] / members.size();
      }
    }
    std::string id = "bh" + std::to_string(members[0]);
    if (members.size() > 1) {
      // The id of the finder's common horizon, e.g. common[bh0+bh1]
      std::vector<std::string> ids;
      for (int i : members) {
        ids.push_back("bh" + std::to_string(i));
      }
      id = ::exahype2::ccz4::ahf::MakeCommonHorizonId(ids);
    }
    blackHoles.push_back({id, centre, mass});
    centres.push_back(centre);
    velocities.push_back(velocity);
    predicted.push_back(
      {centre[0] + velocity[0] * configuration.interval,
       centre[1] + velocity[1] * configuration.interval,
       centre[2] + velocity[2] * configuration.interval}
    );
    maxSpeed = std::max(maxSpeed, norm(velocity));
  }
  buffer.setRefinementPoints(centres);

  // Centre of the next box: middle of the predicted positions
  Point nextBox = box;
  if (configuration.follow) {
    for (int d = 0; d < 3; d++) {
      double lower = std::numeric_limits<double>::infinity(), upper = -lower;
      for (const Point& p : predicted) {
        lower = std::min(lower, p[d]);
        upper = std::max(upper, p[d]);
      }
      nextBox[d] = 0.5 * (lower + upper);
    }
    buffer.setCentre(nextBox);
  }
  buffer.applyPendingHalfWidth();
  buffer.synchronise();

  const int         index   = _collections++;
  const std::size_t patches = gathered->patches.size();

  auto search =
    [=,
     this,
     blackHoles = std::move(blackHoles),
     region     = std::move(*gathered)]() {
      const SearchResult result = findHorizons(
        region,
        blackHoles,
        configuration.search,
        configuration.tryCommonAlways,
        _previousSurfaces
      );
      const double volume    = smallestVolume(region);
      const double support   = configuration.search.supportInVolumes * volume;
      const double minMargin = configuration.minMarginInVolumes * volume;
      const double motion    = maxSpeed * configuration.interval;

      if (configuration.autoSize) {
        double wanted   = 0.0;
        bool   complete = true;
        for (const BlackHole& blackHole : blackHoles) {
          bool found = false;
          for (const Horizon& horizon : result.horizons) {
            found = found or (horizon.found and horizon.id == blackHole.id);
          }
          complete = complete and found;
        }
        for (const Horizon& horizon : result.horizons) {
          if (horizon.found) {
            wanted = std::max(
              wanted,
              halfWidthFor(horizon, nextBox, support, motion, minMargin)
            );
          }
        }
        if (not complete) {
          wanted = std::max(wanted, 1.25 * halfWidth);
        }
        RegionBuffer::getInstance().requestHalfWidth(
          std::min(wanted, configuration.maxHalfWidth)
        );
      }

      std::vector<Row> rows;
      for (const Horizon& horizon : result.horizons) {
        const double margin
          = horizon.found
              ? dataMargin(region, horizon.centre, horizon.maxRadius, support)
              : NaN;
        Row row{
          .t         = t,
          .retry     = 0,
          .horizon   = horizon,
          .box       = box,
          .halfWidth = halfWidth,
          .margin    = margin,
          .patches   = region.patches.size(),
          .bytes     = bytes,
          .points    = result.points,
          .skipped   = result.skipped,
          .seconds   = result.seconds,
          .message   = result.message};
        for (std::size_t i = 0; i < blackHoles.size(); i++) {
          if (blackHoles[i].id == horizon.id) {
            row.puncture = centres[i];
            row.velocity = velocities[i];
          }
        }
        rows.push_back(row);
        logInfo(
          "collectSeveralBlackHoles(...)",
          "t="
            << t << ": horizon " << horizon.id << " "
            << (horizon.found ? "found" : "not found") << ", M_irr="
            << horizon.irreducibleMass << ", r=[" << horizon.minRadius << ","
            << horizon.maxRadius << "] " << horizon.validation
        );
      }
      if (rows.empty()) {
        rows.push_back(
          {.t         = t,
           .retry     = 0,
           .horizon   = {.id = "none"},
           .box       = box,
           .halfWidth = halfWidth,
           .patches   = region.patches.size(),
           .bytes     = bytes,
           .points    = result.points,
           .skipped   = result.skipped,
           .seconds   = result.seconds,
           .message   = result.message}
        );
      }
      writeHorizons(index, configuration.outputFilePrefix, rows);
      logInfo(
        "collectSeveralBlackHoles(...)",
        "t="
          << t << ": " << result.points << " points, " << result.seconds
          << " s, box " << format(box) << " with half width " << halfWidth
          << (result.message.empty() ? "" : ": ") << result.message
      );
    };
  const double waited = run(std::move(search), configuration.async);
  if (syncAfterSearch) {
    buffer.applyPendingHalfWidth();
    buffer.synchronise();
  }
  writeTiming(
    index,
    configuration.outputFilePrefix,
    t,
    configuration.async,
    entered,
    waited,
    halfWidth,
    patches,
    bytes
  );
}


void exagrype::horizons::HorizonTracker::writeHorizons(
  int                     index,
  const std::string&      prefix,
  const std::vector<Row>& rows
) const {
  std::ofstream
    file(prefix + ".csv", index == 0 ? std::ios::trunc : std::ios::app);
  if (not file) {
    logWarning("writeHorizons(...)", "cannot write " << prefix << ".csv");
    return;
  }
  if (index == 0) {
    file
      << "t,retry,id,common,found,attempt,attempts,iterations,"
         "centre_x,centre_y,centre_z,r_min,r_mean,r_max,area,M_irr,"
         "max_expansion,residual,validation,"
         "puncture_x,puncture_y,puncture_z,puncture_status,"
         "velocity_x,velocity_y,velocity_z,box_x,box_y,box_z,half_width,"
         "data_margin,patches,bytes,points,skipped,finder_seconds,message\n";
  }
  file << std::setprecision(10);
  for (const Row& row : rows) {
    const Horizon& h = row.horizon;
    file
      << row.t << "," << row.retry << "," << h.id << "," << h.common << ","
      << h.found << "," << h.attempt << "," << h.attempts << "," << h.iterations
      << "," << h.centre[0] << "," << h.centre[1] << "," << h.centre[2] << ","
      << h.minRadius << "," << h.meanRadius << "," << h.maxRadius << ","
      << h.area << "," << h.irreducibleMass << "," << h.maxAbsExpansion << ","
      << h.residual << "," << h.validation << "," << row.puncture[0] << ","
      << row.puncture[1] << "," << row.puncture[2] << "," << row.punctureStatus
      << "," << row.velocity[0] << "," << row.velocity[1] << ","
      << row.velocity[2] << "," << row.box[0] << "," << row.box[1] << ","
      << row.box[2] << "," << row.halfWidth << "," << row.margin << ","
      << row.patches << "," << row.bytes << "," << row.points << ","
      << row.skipped << "," << row.seconds << "," << field(row.message) << "\n";
  }
}


void exagrype::horizons::HorizonTracker::writeTiming(
  int                                   index,
  const std::string&                    prefix,
  double                                t,
  bool                                  async,
  std::chrono::steady_clock::time_point entered,
  double                                waited,
  double                                halfWidth,
  std::size_t                           patches,
  std::size_t                           bytes
) const {
  const double blocked = secondsSince(entered);
  std::ofstream
    file(prefix + "-timing.csv", index == 0 ? std::ios::trunc : std::ios::app);
  if (not file) {
    logWarning("writeTiming(...)", "cannot write " << prefix << "-timing.csv");
    return;
  }
  if (index == 0) {
    file << "t,async,wall,blocked_seconds,waited_seconds,half_width,patches,"
            "bytes\n";
  }
  file
    << std::setprecision(10) << t << "," << async << ","
    << std::chrono::duration<double>(entered - programStart).count() << ","
    << blocked << "," << waited << "," << halfWidth << "," << patches << ","
    << bytes << "\n";
}
