// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "HorizonTracker.h"

#include "exagrype/ahf/common-horizon-search.h"
#include "tarch/mpi/Rank.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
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

  bool isFinite(const Point& p) {
    return std::isfinite(p[0]) and std::isfinite(p[1]) and std::isfinite(p[2]);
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

  /** Is the time of a line later than t, up to the digits of the output? */
  bool isAfter(double time, double t) {
    return time > t + 1.0e-9 * std::max(1.0, std::abs(t));
  }

  /** The number a line starts with, if any, e.g. the time of a collection */
  std::optional<double> leadingNumber(const std::string& line) {
    char*        end   = nullptr;
    const double value = std::strtod(line.c_str(), &end);
    return end == line.c_str() ? std::nullopt : std::optional<double>(value);
  }

  /**
   * Drop the lines of a file which start with a time later than t. Lines
   * without a leading number, e.g. a header, stay.
   */
  void dropLinesAfter(const std::string& fileName, double t) {
    std::ifstream in(fileName);
    if (not in) {
      return;
    }
    std::vector<std::string> kept;
    std::string              line;
    while (std::getline(in, line)) {
      const std::optional<double> time = leadingNumber(line);
      if (not time.has_value() or not isAfter(*time, t)) {
        kept.push_back(line);
      }
    }
    in.close();
    std::ofstream out(fileName, std::ios::trunc);
    for (const std::string& k : kept) {
      out << k << "\n";
    }
  }

  /** Numbers and words of a line of the state file, in order */
  class Tokens {
  public:
    explicit Tokens(const std::string& line):
      _stream(line) {}

    std::string word() {
      std::string token;
      if (not(_stream >> token)) {
        _broken = true;
      }
      return token;
    }

    /** Also nan and inf, which operator>> does not read */
    double number() {
      const std::string token = word();
      char*             end   = nullptr;
      const double      value = std::strtod(token.c_str(), &end);
      if (token.empty() or *end != '\0') {
        _broken = true;
      }
      return value;
    }

    /** A count or index below limit */
    int count(int limit = 1000000) {
      const double value = number();
      if (not(value >= 0.0 and value < limit and value == std::floor(value))) {
        _broken = true;
        return 0;
      }
      return static_cast<int>(value);
    }

    Point point() {
      const double x = number();
      const double y = number();
      const double z = number();
      return {x, y, z};
    }

    bool broken() const { return _broken; }

  private:
    std::istringstream _stream;
    bool               _broken = false;
  };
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


void exagrype::horizons::HorizonTracker::restore(
  double             t,
  const std::string& outputFilePrefix
) {
  wait();
  RegionBuffer& buffer = RegionBuffer::getInstance();
  if (tarch::mpi::Rank::getInstance().isGlobalMaster()) {
    const std::string stateFile = outputFilePrefix + "-state.txt";
    std::ifstream     file(stateFile);
    std::string       line, last;
    while (std::getline(file, line)) {
      const std::optional<double> time = leadingNumber(line);
      if (time.has_value() and not isAfter(*time, t)) {
        last = line;
      }
    }
    file.close();
    if (last.empty() or not readState(last)) {
      _collections = 0;
      _retries     = 0;
      _lastTime    = 0.0;
      _positions.clear();
      _velocities.clear();
      _groups.clear();
      _previousSurfaces.clear();
      logWarning(
        "restore(...)",
        "no state of a collection up to t="
          << t << " in " << stateFile
          << ", the horizon tracker starts afresh and overwrites its output"
      );
    } else {
      logInfo(
        "restore(...)",
        "t=" << t << ": continue after collection " << _collections - 1
             << " from " << stateFile
      );
    }
    for (const char* suffix : {".csv", "-timing.csv", "-state.txt"}) {
      dropLinesAfter(outputFilePrefix + suffix, t);
    }
  }
  buffer.synchronise();
}


exagrype::horizons::HorizonTracker::State exagrype::horizons::HorizonTracker::
  state(double t, int collection) const {
  return {
    .t          = t,
    .collection = collection,
    .retries    = _retries,
    .lastTime   = _lastTime,
    .positions  = _positions,
    .velocities = _velocities,
    .groups     = _groups,
    .buffer     = RegionBuffer::getInstance().state()};
}


void exagrype::horizons::HorizonTracker::writeState(
  const std::string& prefix,
  const State&       state
) const {
  std::ofstream file(
    prefix + "-state.txt",
    state.collection == 0 ? std::ios::trunc : std::ios::app
  );
  if (not file) {
    logWarning("writeState(...)", "cannot write " << prefix << "-state.txt");
    return;
  }
  file << std::setprecision(17) << state.t << " " << state.collection << " "
       << state.retries << " " << state.lastTime << " "
       << state.positions.size();
  for (const std::vector<Point>* points : {&state.positions, &state.velocities}
  ) {
    for (const Point& p : *points) {
      file << " " << p[0] << " " << p[1] << " " << p[2];
    }
  }
  file << " " << state.groups.size();
  for (const std::vector<int>& group : state.groups) {
    file << " " << group.size();
    for (const int i : group) {
      file << " " << i;
    }
  }
  file << " " << state.buffer.size();
  for (const double value : state.buffer) {
    file << " " << value;
  }
  file << " " << state.nextHalfWidth << " " << state.pendingHalfWidth << " "
       << _previousSurfaces.size();
  for (const auto& [id, surface] : _previousSurfaces) {
    const auto& centre = surface.referencePoint;
    file << " " << id << " " << surface.lMax << " " << centre.x << " "
         << centre.y << " " << centre.z << " " << surface.minRadius << " "
         << surface.meanRadius << " " << surface.maxRadius << " "
         << surface.meanCoordinateRadius << " " << surface.area << " "
         << surface.arealRadius << " " << surface.irreducibleMass << " "
         << surface.surfaceAvailable << " " << surface.solver.converged << " "
         << surface.solver.coefficients.size();
    for (const double c : surface.solver.coefficients) {
      file << " " << c;
    }
  }
  file << "\n";
}


bool exagrype::horizons::HorizonTracker::readState(const std::string& line) {
  Tokens tokens(line);
  State  state;
  state.t                    = tokens.number();
  state.collection           = tokens.count();
  state.retries              = tokens.count();
  state.lastTime             = tokens.number();
  const int numberOfPunctures = tokens.count(1000);
  for (std::vector<Point>* points : {&state.positions, &state.velocities}) {
    for (int i = 0; i < numberOfPunctures; i++) {
      points->push_back(tokens.point());
    }
  }
  const int numberOfGroups = tokens.count(numberOfPunctures + 1);
  for (int g = 0; g < numberOfGroups; g++) {
    std::vector<int> group(tokens.count(numberOfPunctures + 1));
    for (int& i : group) {
      i = tokens.count(numberOfPunctures);
    }
    state.groups.push_back(group);
  }
  if (tokens.count() != RegionBuffer::StateSize) {
    return false;
  }
  for (double& value : state.buffer) {
    value = tokens.number();
  }
  state.nextHalfWidth    = tokens.number();
  state.pendingHalfWidth = tokens.number();
  PreviousSurfaces surfaces;
  const int        numberOfSurfaces = tokens.count(1000);
  for (int s = 0; s < numberOfSurfaces; s++) {
    const std::string   id = tokens.word();
    ::exahype2::ccz4::ahf::AHFinderResult surface;
    surface.lMax                 = tokens.count();
    const Point centre           = tokens.point();
    surface.referencePoint       = {centre[0], centre[1], centre[2]};
    surface.minRadius            = tokens.number();
    surface.meanRadius           = tokens.number();
    surface.maxRadius            = tokens.number();
    surface.meanCoordinateRadius = tokens.number();
    surface.area                 = tokens.number();
    surface.arealRadius          = tokens.number();
    surface.irreducibleMass      = tokens.number();
    surface.surfaceAvailable     = tokens.number() != 0.0;
    surface.solver.converged     = tokens.number() != 0.0;
    surface.solver.coefficients.resize(tokens.count());
    for (double& c : surface.solver.coefficients) {
      c = tokens.number();
    }
    surfaces[id] = std::move(surface);
  }
  if (tokens.broken() or not tokens.word().empty()) {
    return false;
  }

  _collections      = state.collection + 1;
  _retries          = state.retries;
  _lastTime         = state.lastTime;
  _positions        = std::move(state.positions);
  _velocities       = std::move(state.velocities);
  _groups           = std::move(state.groups);
  _previousSurfaces = std::move(surfaces);
  RegionBuffer& buffer = RegionBuffer::getInstance();
  buffer.setState(state.buffer);
  if (std::isfinite(state.nextHalfWidth)) {
    buffer.setBox(buffer.centre(), state.nextHalfWidth);
  }
  // What the next collection applies, and nothing a search before the
  // restart has asked for. The buffer's state holds whether the collection
  // asked for a retry.
  buffer.requestHalfWidth(
    std::isfinite(state.pendingHalfWidth) ? state.pendingHalfWidth : 0.0
  );
  return true;
}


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
    const Point predicted = puncture.predict(t + configuration.interval);
    if (isFinite(predicted)) {
      buffer.setCentre(predicted);
    }
  }
  // Centre of the next collection, which the auto size measures from
  const Point nextBox = buffer.centre();
  // The size the previous search asked for, however long it took
  const double waitedBefore = wait();
  buffer.applyPendingHalfWidth();
  buffer.synchronise();

  const int   index     = _collections++;
  const State collected = state(t, index);

  // What a blocking search tells the code after it, see retry
  struct Outcome {
    bool   needsMoreData   = false;
    bool   found           = false;
    double wantedHalfWidth = 0.0;
    State  record;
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
    const double   margin    = horizonDataMargin(region, horizon, support);

    const double motion = norm(puncture.velocity) * configuration.interval;
    const double wanted = requestedHalfWidth(
      result.horizons,
      {blackHole},
      nextBox,
      halfWidth,
      support,
      motion,
      minMargin
    );
    State record = collected;
    if (configuration.autoSize) {
      const double next = std::min(wanted, configuration.maxHalfWidth);
      // An asynchronous search's size takes effect one collection later
      if (configuration.async) {
        record.pendingHalfWidth = next;
      } else {
        record.nextHalfWidth = next;
      }
      RegionBuffer::getInstance().requestHalfWidth(next);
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
    // A blocking search writes the state once it has decided on a retry
    if (configuration.async) {
      writeState(configuration.outputFilePrefix, record);
    } else {
      outcome->record = record;
    }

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
  const double waited = waitedBefore
                        + run(std::move(search), configuration.async);

  const bool mayRetry = configuration.retry and not configuration.async
                        and _retries < configuration.maxRetries;
  bool retried = false;
  if (mayRetry and outcome->needsMoreData) {
    const double grown = std::min(
      outcome->found ? outcome->wantedHalfWidth : 1.5 * halfWidth,
      configuration.maxHalfWidth
    );
    if (grown > 1.001 * halfWidth) {
      retried = true;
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
  if (not configuration.async) {
    // With a retry, the box and the retry instead of the auto size, so that
    // a restart from a checkpoint of this time step collects again as well
    State& record = outcome->record;
    if (retried) {
      record.retries       = _retries;
      record.buffer        = buffer.state();
      record.nextHalfWidth = NaN;
    }
    writeState(configuration.outputFilePrefix, record);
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

  // A box which missed the mesh: no puncture to track, and with an infinite
  // volume every pair of punctures would look merged
  if (not usableRegion(*gathered)) {
    logWarning(
      "collectSeveralBlackHoles(...)",
      "t=" << t << ": the box " << format(box) << " with half width "
           << halfWidth << " holds no data, skip this collection"
    );
    buffer.synchronise();
    if (syncAfterSearch) {
      buffer.synchronise();
    }
    return;
  }

  // Also after a restart with other black holes than the state
  const bool firstCollection = _positions.size()
                               != configuration.blackHoles.size();
  if (firstCollection) {
    _positions.clear();
    _velocities.clear();
    _groups.clear();
    for (const std::array<double, 4>& blackHole : configuration.blackHoles) {
      _positions.push_back({blackHole[0], blackHole[1], blackHole[2]});
      _velocities.push_back({0.0, 0.0, 0.0});
      _groups.push_back({static_cast<int>(_groups.size())});
    }
  }

  const std::vector<Point> previous = _positions;
  const double             volume   = smallestVolume(*gathered);
  _positions                        = trackPunctures(*gathered, _positions);
  if (not firstCollection and t > _lastTime) {
    for (std::size_t i = 0; i < _positions.size(); i++) {
      for (int d = 0; d < 3; d++) {
        _velocities[i][d] = (_positions[i][d] - previous[i][d])
                            / (t - _lastTime);
      }
    }
  }
  _lastTime = t;

  if (mergeCloseGroups(_groups, _positions, volume)) {
    logInfo(
      "collectSeveralBlackHoles(...)",
      "t=" << t << ": punctures closer than " << 2.0 * volume << ", now "
           << _groups.size() << " black hole(s)"
    );
  }

  // One black hole per group, at the centre of its punctures, moving with
  // their mean velocity
  std::vector<double> masses;
  for (const std::array<double, 4>& blackHole : configuration.blackHoles) {
    masses.push_back(blackHole[3]);
  }
  std::vector<BlackHole> blackHoles = blackHolesOfGroups(
    _groups,
    _positions,
    masses
  );
  std::vector<Point> centres, velocities, predicted;
  double             maxSpeed = 0.0;
  for (std::size_t g = 0; g < _groups.size(); g++) {
    Point velocity = {0.0, 0.0, 0.0};
    for (int i : _groups[g]) {
      for (int d = 0; d < 3; d++) {
        velocity[d] += _velocities[i][d] / _groups[g].size();
      }
    }
    const Point& centre = blackHoles[g].position;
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
    if (isFinite(nextBox)) {
      buffer.setCentre(nextBox);
    } else {
      nextBox = box;
    }
  }
  // The size the previous search asked for, however long it took
  const double waitedBefore = wait();
  buffer.applyPendingHalfWidth();
  buffer.synchronise();

  const int         index     = _collections++;
  const State       collected = state(t, index);
  const std::size_t patches   = gathered->patches.size();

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

      State record = collected;
      if (configuration.autoSize) {
        const double wanted = requestedHalfWidth(
          result.horizons,
          blackHoles,
          nextBox,
          halfWidth,
          support,
          motion,
          minMargin
        );
        const double next = std::min(wanted, configuration.maxHalfWidth);
        // An asynchronous search's size takes effect one collection later
        if (configuration.async) {
          record.pendingHalfWidth = next;
        } else {
          record.nextHalfWidth = next;
        }
        RegionBuffer::getInstance().requestHalfWidth(next);
      }

      std::vector<Row> rows;
      for (const Horizon& horizon : result.horizons) {
        const double margin = horizonDataMargin(region, horizon, support);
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
      writeState(configuration.outputFilePrefix, record);
      logInfo(
        "collectSeveralBlackHoles(...)",
        "t="
          << t << ": " << result.points << " points, " << result.seconds
          << " s, box " << format(box) << " with half width " << halfWidth
          << (result.message.empty() ? "" : ": ") << result.message
      );
    };
  const double waited = waitedBefore
                        + run(std::move(search), configuration.async);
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
