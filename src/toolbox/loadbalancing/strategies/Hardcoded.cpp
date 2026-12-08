#include "toolbox/loadbalancing/strategies/Hardcoded.h"

#include "peano4/grid/grid.h"
#include "peano4/parallel/Node.h"
#include "peano4/parallel/SpacetreeSet.h"
#include "tarch/Assertions.h"
#include "tarch/mpi/Rank.h"
#include "tarch/multicore/Core.h"
#include "toolbox/loadbalancing/loadbalancing.h"

#include <map>


tarch::logging::Log toolbox::loadbalancing::strategies::Hardcoded::_log(
  "toolbox::loadbalancing::strategies::Hardcoded"
);


toolbox::loadbalancing::strategies::Hardcoded::Hardcoded(
  std::initializer_list<int>                            splittingTrees,
  std::initializer_list<int>                            numberOfCells,
  std::initializer_list<int>                            destinationRanks,
  std::initializer_list<peano4::SplitInstruction::Mode> modes,
  std::initializer_list<double>                         maxMeshWidths
):
  AbstractLoadBalancing(nullptr, nullptr),
  _hasKeptAndValidatedLocalSplits(false) {
  assertionEquals3(
    splittingTrees.size(),
    numberOfCells.size(),
    splittingTrees.size(),
    numberOfCells.size(),
    destinationRanks.size()
  );
  assertionEquals3(
    destinationRanks.size(),
    numberOfCells.size(),
    splittingTrees.size(),
    numberOfCells.size(),
    destinationRanks.size()
  );
  assertionEquals3(
    modes.size(),
    numberOfCells.size(),
    splittingTrees.size(),
    numberOfCells.size(),
    destinationRanks.size()
  );

  auto splittingTree   = splittingTrees.begin();
  auto cells           = numberOfCells.begin();
  auto destinationRank = destinationRanks.begin();
  auto mode            = modes.begin();
  auto width           = maxMeshWidths.begin();
  assertion2(
    maxMeshWidths.size() == 0 or maxMeshWidths.size() == splittingTrees.size(),
    maxMeshWidths.size(),
    splittingTrees.size()
  );

  while (splittingTree != splittingTrees.end()) {
    _splits.push_back(Split(
      *splittingTree,
      *cells,
      *destinationRank,
      *mode,
      maxMeshWidths.size() == 0 ? OnceMeshSetupFinishes : *width
    ));
    splittingTree++;
    cells++;
    destinationRank++;
    mode++;
    if (maxMeshWidths.size() > 0) {
      width++;
    }
  }
}


toolbox::loadbalancing::strategies::Hardcoded::Hardcoded(
  std::initializer_list<int>     splittingTrees,
  std::initializer_list<int>     numberOfCells,
  std::initializer_list<int>     destinationRanks,
  peano4::SplitInstruction::Mode mode,
  std::initializer_list<double>  maxMeshWidths
):
  AbstractLoadBalancing(nullptr, nullptr),
  _hasKeptAndValidatedLocalSplits(false) {
  assertionEquals3(
    splittingTrees.size(),
    numberOfCells.size(),
    splittingTrees.size(),
    numberOfCells.size(),
    destinationRanks.size()
  );
  assertionEquals3(
    destinationRanks.size(),
    numberOfCells.size(),
    splittingTrees.size(),
    numberOfCells.size(),
    destinationRanks.size()
  );

  auto splittingTree   = splittingTrees.begin();
  auto cells           = numberOfCells.begin();
  auto destinationRank = destinationRanks.begin();
  auto width           = maxMeshWidths.begin();
  assertion2(
    maxMeshWidths.size() == 0 or maxMeshWidths.size() == splittingTrees.size(),
    maxMeshWidths.size(),
    splittingTrees.size()
  );

  while (splittingTree != splittingTrees.end()) {
    _splits.push_back(Split(
      *splittingTree,
      *cells,
      *destinationRank,
      mode,
      maxMeshWidths.size() == 0 ? OnceMeshSetupFinishes : *width
    ));
    splittingTree++;
    cells++;
    destinationRank++;
    if (maxMeshWidths.size() > 0) {
      width++;
    }
  }
}


void toolbox::loadbalancing::strategies::Hardcoded::Split::validateAndAmend() {
  const int MaxRanks = tarch::mpi::Rank::getInstance().getNumberOfRanks();

  if (destinationRank >= MaxRanks) {
    int oldRank     = destinationRank;
    destinationRank = oldRank % MaxRanks;
    logWarning(
      "validateAndAmend()",
      "split instruction tried to assign trees to rank "
        << oldRank << " even though there are only " << MaxRanks
        << " ranks. Altered entry into " << toString()
    );
  }
}


toolbox::loadbalancing::strategies::Hardcoded::Split::Split(
  int                            splittingTree_,
  int                            numberOfCells_,
  int                            destinationRank_,
  peano4::SplitInstruction::Mode mode_,
  double                         maxMeshWidth_
):
  splittingTree(splittingTree_),
  numberOfCells(numberOfCells_),
  destinationRank(destinationRank_),
  mode(mode_),
  maxMeshWidth(maxMeshWidth_) {}


bool toolbox::loadbalancing::strategies::Hardcoded::Split::isMeshReady() const {
  const peano4::grid::GridStatistics globalStatistics
    = peano4::parallel::SpacetreeSet::getInstance().getGridStatistics();
  if (maxMeshWidth == OnceMeshSetupFinishes) {
    return peano4::grid::isGridStationary(globalStatistics);
  }
  if (splittingTree != 0) {
    if (not peano4::parallel::SpacetreeSet::getInstance().isLocalSpacetree(
          splittingTree
        )) {
      return false;
    }
    return peano4::parallel::SpacetreeSet::getInstance()
             .getGridStatistics(splittingTree)
             .getMinH(0)
           <= maxMeshWidth * (1.0 + 1e-10);
  }
  return globalStatistics.getMinH(0) <= maxMeshWidth * (1.0 + 1e-10);
}


void toolbox::loadbalancing::strategies::Hardcoded::keepAndValidateLocalSplits(
) {
  const int localRank = tarch::mpi::Rank::getInstance().getRank();

  _splits.remove_if([&](const Split& split) {
    return peano4::parallel::Node::getInstance().getRank(split.splittingTree)
           != localRank;
  });

  for (auto& split : _splits) {
    split.validateAndAmend();
  }

  _hasKeptAndValidatedLocalSplits = true;
}


void toolbox::loadbalancing::strategies::Hardcoded::issueSplits() {
  std::map<int, int>                            cellsHandedOutInThisSweep;
  std::map<int, peano4::SplitInstruction::Mode> modeOfThisSweep;

  while (not _splits.empty()) {
    Split& split = _splits.front();

    if (not split.isMeshReady()) {
      logInfo(
        "issueSplits()",
        "mesh not ready for split "
          << split.toString() << ", so hold back all " << _splits.size()
          << " remaining split(s)"
      );
      break;
    }

    if (not peano4::parallel::SpacetreeSet::getInstance().isLocalSpacetree(
          split.splittingTree
        )) {
      break;
    }

    const int remainingCells = peano4::parallel::SpacetreeSet::getInstance()
                                 .getGridStatistics(split.splittingTree)
                                 .getNumberOfLocalUnrefinedCells()
                               - cellsHandedOutInThisSweep[split.splittingTree];
    logInfo(
      "issueSplits()",
      "next split "
        << split.toString() << ": tree has "
        << peano4::parallel::SpacetreeSet::getInstance()
             .getGridStatistics(split.splittingTree)
             .getNumberOfLocalUnrefinedCells()
        << " unrefined cells, "
        << cellsHandedOutInThisSweep[split.splittingTree]
        << " already handed out in this sweep, i.e. " << remainingCells
        << " remain. statistics="
        << peano4::parallel::SpacetreeSet::getInstance()
             .getGridStatistics(split.splittingTree)
             .toString()
    );
    if (remainingCells <= split.numberOfCells) {
      break;
    }

    if (
      modeOfThisSweep.count(split.splittingTree) > 0
      and
      modeOfThisSweep.at(split.splittingTree) != split.mode
    ) {
      break;
    }

    if (not peano4::parallel::SpacetreeSet::getInstance().split(
          split.splittingTree,
          peano4::SplitInstruction{split.numberOfCells, split.mode},
          split.destinationRank
        )) {
      break;
    }

    logInfo("issueSplits()", "issued split " << split.toString());
    _statistics.incLocalNumberOfSplits();
    cellsHandedOutInThisSweep[split.splittingTree] += split.numberOfCells;
    modeOfThisSweep[split.splittingTree] = split.mode;
    _splits.pop_front();
  }
}


void toolbox::loadbalancing::strategies::Hardcoded::finishStep() {
  if (not _hasKeptAndValidatedLocalSplits) {
    keepAndValidateLocalSplits();
  }

  if (isEnabled(false)) {
    issueSplits();

    if (_splits.empty()) {
      logInfo(
        "finishStep()",
        "all split instructions have been handed out, so shutdown hardcoded load balancing now"
      );
      enable(false);
    }
  }

  _statistics.updateGlobalView();
  _blacklist.update();

  dumpStatistics();
}


void toolbox::loadbalancing::strategies::Hardcoded::finishSimulation() {}


void toolbox::loadbalancing::strategies::Hardcoded::enable(bool value) {
  if (not value and not _splits.empty()) {
    logDebug(
      "enable(bool)",
      "ignore request to switch off as " << _splits.size(
      ) << " split(s) are pending"
    );
    return;
  }
  AbstractLoadBalancing::enable(value);
}


bool toolbox::loadbalancing::strategies::Hardcoded::hasStagnated() const {
  return AbstractLoadBalancing::hasStagnated() or not hasSplitRecently();
}


void toolbox::loadbalancing::strategies::Hardcoded::finishMeshConstruction() {
  if (_splits.empty()) {
    return;
  }

  const Split&       split = _splits.front();
  std::ostringstream msg;
  msg << _splits.size(
  ) << " split instruction(s) of the hardcoded load balancing could not be "
      << "carried out on the mesh the setup has constructed. The first one is "
      << split.toString() << ". ";
  if (peano4::parallel::SpacetreeSet::getInstance()
        .isLocalSpacetree(split.splittingTree)) {
    msg
      << "Tree " << split.splittingTree << " holds only "
      << peano4::parallel::SpacetreeSet::getInstance()
           .getGridStatistics(split.splittingTree)
           .getNumberOfLocalUnrefinedCells()
      << " unrefined cells, but a split needs more than " << split.numberOfCells
      << ". ";
  } else {
    msg << "Tree " << split.splittingTree << " does not exist on this rank. ";
  }
  msg
    << "The decomposition has been computed for another mesh than the one this code builds. "
    << "Check that the mesh file matches domain size, volume size, patch size and AMR levels of the run.";
  logError("finishMeshConstruction()", msg.str());
  tarch::mpi::Rank::abort(-1);
}


std::string toolbox::loadbalancing::strategies::Hardcoded::Split::toString(
) const {
  std::ostringstream msg;
  msg
    << "(splittingTree=" << splittingTree << ",numberOfCells=" << numberOfCells
    << ",destinationRank=" << destinationRank
    << ",mode=" << peano4::SplitInstruction::toString(mode)
    << ",maxMeshWidth=" << maxMeshWidth << ")";
  return msg.str();
}
