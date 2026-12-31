// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "HorizonTrackerTest.h"

#include "exagrype/horizons/HorizonTracker.h"
#include "exagrype/horizons/RegionBuffer.h"
#include "regions.h"
#include "tarch/mpi/Rank.h"
#include "tarch/tests/TestMacros.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>


namespace {
  using ::exagrype::horizons::HorizonTracker;
  using ::exagrype::horizons::Patch;
  using ::exagrype::horizons::Region;
  using ::exagrype::horizons::RegionBuffer;
  using ::exagrype::horizons::tests::Puncture;

  /** Output files of a test of its own, without those of an earlier run */
  std::string outputFilePrefix(const std::string& name) {
    const std::string prefix = (std::filesystem::temp_directory_path()
                                / ("exagrype-horizon-tracker-test-" + name))
                                 .string();
    for (const char* suffix : {".csv", "-timing.csv", "-state.txt"}) {
      std::filesystem::remove(prefix + suffix);
    }
    return prefix;
  }

  /**
   * Lines of a file. Without the column of the finder's seconds, which
   * differ from run to run, if the file is the output of the horizons.
   */
  std::vector<std::string> linesOf(const std::string& fileName) {
    std::ifstream            file(fileName);
    std::vector<std::string> result;
    std::string              line;
    int                      seconds = -1;
    while (std::getline(file, line)) {
      std::vector<std::string> fields;
      std::istringstream       stream(line);
      for (std::string field; std::getline(stream, field, ',');) {
        fields.push_back(field);
      }
      for (int i = 0; result.empty() and i < static_cast<int>(fields.size());
           i++) {
        seconds = fields[i] == "finder_seconds" ? i : seconds;
      }
      std::string kept;
      for (int i = 0; i < static_cast<int>(fields.size()); i++) {
        kept += i == seconds ? std::string(",") : fields[i] + ",";
      }
      result.push_back(kept);
    }
    return result;
  }

  /** Equal masses at separation 1.2, 40 degrees of the orbit per unit time */
  std::vector<Puncture> orbit(double t) {
    const double angle = t * 40.0 * std::numbers::pi / 180.0;
    const double c = 0.6 * std::cos(angle), s = 0.6 * std::sin(angle);
    return {
      {{c + 0.013, s + 0.007, 0.0}, 0.5},
      {{-c + 0.013, -s + 0.007, 0.0}, 0.5}};
  }

  HorizonTracker::Configuration configuration(
    const std::string& prefix,
    bool               async = false
  ) {
    return {
      .blackHoles = {{0.613, 0.007, 0.0, 0.5}, {-0.587, 0.007, 0.0, 0.5}},
      .interval         = 1.0,
      .search           = {.lMax = 2},
      .follow           = true,
      .autoSize         = true,
      .maxHalfWidth     = 1.3,
      .async            = async,
      .outputFilePrefix = prefix};
  }

  /** The collection at t of the data of the orbit, as the plot sweep does */
  void collect(double t, const HorizonTracker::Configuration& configuration) {
    Region region = ::exagrype::horizons::tests::makeRegion(
      ::exagrype::horizons::tests::brillLindquist(orbit(t)),
      {0.0, 0.0, 0.0},
      1.3,
      3,
      10
    );
    for (Patch& patch : region.patches) {
      RegionBuffer::getInstance().add(std::move(patch));
    }
    HorizonTracker::getInstance().collect(t, configuration);
  }

  /** One black hole of mass 0.5, with a margin no box gives: a blocking
   * search asks for one retry with the largest box */
  HorizonTracker::Configuration retryConfiguration(const std::string& prefix) {
    return {
      .blackHoles         = {{0.013, 0.007, 0.0, 0.5}},
      .interval           = 1.0,
      .search             = {.lMax = 2},
      .maxHalfWidth       = 1.3,
      .minMarginInVolumes = 100.0,
      .retry              = true,
      .maxRetries         = 1,
      .outputFilePrefix   = prefix};
  }

  /** The collection at t of the black hole of retryConfiguration() */
  void collectOne(double t, const HorizonTracker::Configuration& configuration) {
    Region region = ::exagrype::horizons::tests::makeRegion(
      ::exagrype::horizons::tests::brillLindquist({{{0.013, 0.007, 0.0}, 0.5}}),
      {0.0, 0.0, 0.0},
      1.3,
      3,
      10
    );
    for (Patch& patch : region.patches) {
      RegionBuffer::getInstance().add(std::move(patch));
    }
    HorizonTracker::getInstance().collect(t, configuration);
  }

  struct Output {
    std::vector<std::string> horizons;
    std::vector<std::string> state;
  };

  /** Collect at the times, then the lines of the output and the state */
  Output collectAll(
    const std::vector<double>&           times,
    const HorizonTracker::Configuration& configuration
  ) {
    for (const double t : times) {
      collect(t, configuration);
    }
    HorizonTracker::getInstance().wait();
    const std::string& prefix = configuration.outputFilePrefix;
    return {linesOf(prefix + ".csv"), linesOf(prefix + "-state.txt")};
  }
} // namespace


exagrype::horizons::tests::HorizonTrackerTest::HorizonTrackerTest():
  TestCase("exagrype::horizons::tests::HorizonTrackerTest") {}


void exagrype::horizons::tests::HorizonTrackerTest::run() {
  // Every rank would add the whole region
  if (tarch::mpi::Rank::getInstance().getNumberOfRanks() > 1) {
    return;
  }
  testMethod(testRestartWithoutState);
  testMethod(testRestartRepeatsTheCollections);
  testMethod(testRestartRepeatsTheAsynchronousCollections);
  testMethod(testRestartRepeatsTheRetry);
}


void exagrype::horizons::tests::HorizonTrackerTest::testRestartWithoutState() {
  const std::string prefix = outputFilePrefix("without-state");
  HorizonTracker&   tracker = HorizonTracker::getInstance();
  RegionBuffer::getInstance().setBox({0.0, 0.0, 0.0}, 1.3);
  tracker.restore(3.0, prefix);
  collect(3.0, configuration(prefix));
  tracker.wait();
  // A file of its own, which starts with the header
  const std::vector<std::string> lines = linesOf(prefix + ".csv");
  validate(lines.size() >= 3);
  validate(lines[0].rfind("t,retry,id,", 0) == 0);
  validate(linesOf(prefix + "-state.txt").size() == 1);
}


void exagrype::horizons::tests::HorizonTrackerTest::
  testRestartRepeatsTheCollections() {
  checkRestart(false);
}


void exagrype::horizons::tests::HorizonTrackerTest::
  testRestartRepeatsTheAsynchronousCollections() {
  checkRestart(true);
}


void exagrype::horizons::tests::HorizonTrackerTest::checkRestart(bool async) {
  const std::string prefix = outputFilePrefix(
    async ? "restart-async" : "restart"
  );
  const HorizonTracker::Configuration c = configuration(prefix, async);
  HorizonTracker&                     tracker = HorizonTracker::getInstance();
  RegionBuffer::getInstance().setBox({0.0, 0.0, 0.0}, 1.3);
  tracker.restore(0.0, prefix);
  const Output output = collectAll({0.0, 1.0, 2.0, 3.0}, c);
  validate(output.state.size() == 4);

  // A checkpoint at 1.5 holds the first two collections. The box is the
  // one the second collection has left behind, and an asynchronous search
  // still has the size of the second one to apply.
  RegionBuffer::getInstance().setBox({0.0, 0.0, 0.0}, 0.1);
  tracker.restore(1.5, prefix);
  validate(linesOf(prefix + "-state.txt").size() == 2);
  validate(linesOf(prefix + "-timing.csv").size() == 3);
  validate(RegionBuffer::getInstance().halfWidth() > 0.1);
  const Output restarted = collectAll({2.0, 3.0}, c);
  validate(restarted.horizons.size() == output.horizons.size());
  for (std::size_t i = 0; i < output.horizons.size(); i++) {
    validateEqualsWithParams1(restarted.horizons[i], output.horizons[i], i);
  }
  validate(restarted.state == output.state);
}


void exagrype::horizons::tests::HorizonTrackerTest::
  testRestartRepeatsTheRetry() {
  const std::string prefix = outputFilePrefix("restart-retry");
  const HorizonTracker::Configuration c = retryConfiguration(prefix);
  HorizonTracker&                     tracker = HorizonTracker::getInstance();
  RegionBuffer&                       buffer  = RegionBuffer::getInstance();
  buffer.setBox({0.0, 0.0, 0.0}, 0.6);
  tracker.restore(0.0, prefix);
  // The collection at 0 asks for a retry, which comes at 0.1
  for (const double t : {0.0, 0.1, 1.0}) {
    collectOne(t, c);
  }
  const std::vector<std::string> horizons = linesOf(prefix + ".csv");
  const std::vector<std::string> state    = linesOf(prefix + "-state.txt");
  validate(horizons.size() == 4);
  validate(horizons[2].rfind("0.1,1,", 0) == 0);
  validate(not buffer.retryRequested());

  // A checkpoint between the collection and its retry: the retry follows
  // with the larger box
  buffer.setBox({0.0, 0.0, 0.0}, 0.1);
  tracker.restore(0.05, prefix);
  validate(buffer.retryRequested());
  validateNumericalEquals(buffer.halfWidth(), 1.3);
  for (const double t : {0.1, 1.0}) {
    collectOne(t, c);
  }
  const std::vector<std::string> restarted = linesOf(prefix + ".csv");
  validate(restarted.size() == horizons.size());
  for (std::size_t i = 0; i < horizons.size(); i++) {
    validateEqualsWithParams1(restarted[i], horizons[i], i);
  }
  validate(linesOf(prefix + "-state.txt") == state);
}
