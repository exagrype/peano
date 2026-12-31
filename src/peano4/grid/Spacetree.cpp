#include <bitset>

#include "Spacetree.h"

#include "grid.h"
#include "GridTraversalEvent.h"
#include "peano4/datamanagement/CellMarker.h"
#include "peano4/datamanagement/FaceMarker.h"
#include "peano4/datamanagement/VertexMarker.h"
#include "peano4/parallel/Node.h"
#include "peano4/parallel/SpacetreeSet.h"
#include "peano4/utils/Loop.h"
#include "PeanoCurve.h"
#include "tarch/logging/Statistics.h"
#include "tarch/mpi/Rank.h"
#include "tarch/multicore/Lock.h"
#include "TraversalObserver.h"

#include <algorithm>
#include <cmath>

tarch::logging::Log peano4::grid::Spacetree::_log("peano4::grid::Spacetree");

peano4::grid::Spacetree::GridVertexStackMap peano4::grid::Spacetree::_vertexStack;

peano4::grid::Spacetree::Spacetree(
  const tarch::la::Vector<Dimensions, double>& offset,
  const tarch::la::Vector<Dimensions, double>& width,
  const std::bitset<Dimensions>&               periodicBC
):
  _id(0),
  _spacetreeState(SpacetreeState::NewRoot),
  _root(),
  _masterId(-1),
  _periodicBC(periodicBC),
  _gridTraversalEventGenerator(0) {
  _root.setLevel(0);
  _root.setX(offset);
  _root.setH(width);
  _root.setInverted(false);
  _root.setEvenFlags(0);

  for (int i = 0; i < DimensionsTimesTwo; i++) {
    _root.setAccessNumber(i, 0);
  }

  clear(_statistics, _id == 0);

  logDebug("Spacetree(...)", "create spacetree with " << offset << "x" << width << " and periodic BCs=" << _periodicBC);
}

peano4::grid::Spacetree::Spacetree(
  int                                          newId,
  int                                          masterId,
  const tarch::la::Vector<Dimensions, double>& offset,
  const tarch::la::Vector<Dimensions, double>& width,
  bool                                         traversalInverted
):
  _id(newId),
  _spacetreeState(SpacetreeState::EmptyRun),
  _root(),
  _statistics(),
  _masterId(masterId),
  _periodicBC(0),
  _splitTriggered(),
  _splitting(),
  _gridTraversalEventGenerator(newId) {
  _root.setLevel(0);
  _root.setX(offset);
  _root.setH(width);
  _root.setInverted(traversalInverted);
  _root.setEvenFlags(std::bitset<Dimensions>(0));

  for (int i = 0; i < DimensionsTimesTwo; i++) {
    _root.setAccessNumber(i, 0);
  }

  clear(_statistics, _id == 0);

  logInfo("Spacetree(...)", "created spacetree " << _id << " with master tree " << masterId);
}

peano4::grid::Spacetree::~Spacetree() {}

bool peano4::grid::Spacetree::isVertexAdjacentToLocalSpacetree(
  GridVertex vertex, bool splittingIsConsideredLocal, bool joiningIsConsideredLocal
) const {
  return vertex.getState() != GridVertex::State::HangingVertex
         and _gridTraversalEventGenerator.isVertexAdjacentToLocalSpacetree(
           vertex,
           _splitTriggered,
           _splitting,
           _joinTriggered,
           _joining,
           splittingIsConsideredLocal,
           joiningIsConsideredLocal
         );
}

bool peano4::grid::Spacetree::areAllVerticesNonHanging(GridVertex vertices[TwoPowerD]) const {
  bool result = true;
  dfor2(k) result &= (vertices[kScalar].getState() != GridVertex::State::HangingVertex);
  enddforx return result;
}

bool peano4::grid::Spacetree::areAllVerticesRefined(GridVertex vertices[TwoPowerD]) const {
  bool result = true;
  dfor2(k) result &= (vertices[kScalar].getState() == GridVertex::State::Refined);
  enddforx return result;
}

bool peano4::grid::Spacetree::areAllVerticesUnrefined(GridVertex vertices[TwoPowerD]) const {
  bool result = true;
  dfor2(k) result &= (vertices[kScalar].getState() == GridVertex::State::Unrefined);
  enddforx return result;
}

bool peano4::grid::Spacetree::isSpacetreeNodeLocal(
  GridVertex vertices[TwoPowerD], bool splittingIsConsideredLocal, bool joiningIsConsideredLocal
) const {
  return _gridTraversalEventGenerator.isSpacetreeNodeLocal(
    vertices, _splitTriggered, _splitting, _joinTriggered, _joining, splittingIsConsideredLocal, joiningIsConsideredLocal
  );
}

void peano4::grid::Spacetree::traverse(TraversalObserver& observer, bool calledFromSpacetreeSet) {
  logTraceIn("traverse(TraversalObserver)");

  for (int d = 0; d < TwoTimesD; d++) {
    assertion2(_root.getAccessNumber(d) > -2 * Dimensions, d, _root.toString());
    assertion2(_root.getAccessNumber(d) < 2 * Dimensions, d, _root.toString());
  }

  if (calledFromSpacetreeSet) {
    assertion(_joinTriggered.empty() or _splitTriggered.empty());
    assertion(_joinTriggered.empty() or _splitting.empty());
    assertion(_joining.empty() or _splitTriggered.empty());
    assertion(_joining.empty() or _splitting.empty());
    logDebug(
      "traverse(TraversalObserver)",
      _splitTriggered.size() << " tree split triggered and " << _splitting.size() << " splitting trees on tree " << _id
    );
  }

  clear(_statistics, _id == 0);

  if (_spacetreeState == SpacetreeState::EmptyRun or _spacetreeState == SpacetreeState::NewFromSplit or _spacetreeState == SpacetreeState::Joining) {
    _gridControlEvents.clear();
  } else {
    // Shrinking the merged refinement boxes has to be the very last step
    // before the evaluation, see postprocessMergedRefinementBoxes()
    _gridControlEvents = postprocessMergedRefinementBoxes(
      merge(observer.createGridControlEventsForNextTraversal()), _root.getX(), _root.getH()
    );

    if (not _gridControlEvents.empty()) {
      tarch::logging::Statistics::getInstance().log(
        "grid-control-events", ::peano4::grid::toString(_gridControlEvents)
      );
    }
  }

  _splittedCells.clear();

  const bool isFirstTraversal = _spacetreeState == SpacetreeState::NewRoot;

  GridVertex                                 vertices[TwoPowerD];
  dfor2(k) tarch::la::Vector<TwoPowerD, int> adjacentRanks(InvalidRank);
    adjacentRanks(TwoPowerD - 1 - kScalar) = 0;
    vertices[kScalar]                      = createVertex(
      isFirstTraversal ? GridVertex::State::Refining : GridVertex::State::Refined,
      _root.getX() + tarch::la::convertScalar<double>(k),
      0,
      adjacentRanks,
      false
    );
    vertices[kScalar].setHasBeenParentOfSubtreeVertexInPreviousTreeSweep(true);
    if (isFirstTraversal) {
      _statistics.setNumberOfRefinementTriggeredVertices( _statistics.getNumberOfRefinementTriggeredVertices()+1 );
    }
    logDebug("traverse(TraversalObserver)", "create " << vertices[kScalar].toString() << " for tree " << _id);
  enddforx

  for (int d = 0; d < Dimensions; d++) {
    if (_periodicBC[d]) {
      dfor2(vertex) dfor2(entries) tarch::la::Vector<Dimensions, int> entry = entries;
      if (vertex(d) == 0) {
        entry(d) = 0;
      } else {
        entry(d) = 1;
      }
      vertices[vertexScalar].setAdjacentRanks(peano4::utils::dLinearised(entry, 2), RankOfPeriodicBoundaryCondition);
      enddforx logDebug(
        "traverse(TraversalObserver)", "set periodic boundary conditions: " << vertices[vertexScalar].toString()
      );
      enddforx
    }
  }

  observer.beginTraversal(_root.getX(), _root.getH());

  descend(_root, vertices, observer);

  observer.endTraversal(_root.getX(), _root.getH());

  _root.setInverted(not _root.getInverted());

  if (calledFromSpacetreeSet) {
    _hasSplit.clear();
    for (auto& rank : _splitting) {
      _childrenIds.insert(rank);
      _hasSplit.insert(rank);
    }
    _splitting.clear();
    for (auto& p : _splitTriggered) {
      if (p.second.numberOfFineGridCells > 0) {
        logInfo(
          "traverse(TraversalObserver)",
          "have not been able to assign enough cells from "
            << _id << " to new tree " << p.first << " (should have deployed " << p.second << " more cells)"
        );
      }
      _splitting.insert(p.first);
    }
    _splitTriggered.clear();

    _joining.clear();
    _joining.insert(_joinTriggered.begin(), _joinTriggered.end());
    _joinTriggered.clear();

    switch (_spacetreeState) {
    case SpacetreeState::EmptyRun:
      _spacetreeState = SpacetreeState::NewFromSplit;
      break;
    case SpacetreeState::NewRoot:
    case SpacetreeState::NewFromSplit:
      _spacetreeState = SpacetreeState::Running;
      break;
    case SpacetreeState::JoinTriggered:
      _spacetreeState = SpacetreeState::Joining;
      break;
    case SpacetreeState::Joining:
      _spacetreeState = SpacetreeState::Joined;
      break;
    case SpacetreeState::Running:
    case SpacetreeState::Joined:
      break;
    }
    logDebug(
      "traverse(TraversalObserver)", "switched tree " << _id << " into " << peano4::grid::toString(_spacetreeState)
    );
  }

  logTraceOut("traverse(TraversalObserver)");
}

void peano4::grid::Spacetree::refineState(
  const AutomatonState&              coarseGrid,
  AutomatonState                     fineGridStates[ThreePowerD],
  tarch::la::Vector<Dimensions, int> fineGridStatesPosition,
  int                                axis
) {
  if (axis == -1) {
    int arrayIndex             = peano4::utils::dLinearised(fineGridStatesPosition, 3);
    fineGridStates[arrayIndex] = coarseGrid;
    fineGridStates[arrayIndex].setLevel(coarseGrid.getLevel() + 1);
  } else {
    assertion(axis >= 0);
    assertion(axis < Dimensions);

    AutomatonState firstCell  = coarseGrid;
    AutomatonState secondCell = coarseGrid;
    AutomatonState thirdCell  = coarseGrid;

    if (PeanoCurve::isTraversePositiveAlongAxis(coarseGrid, axis)) {
      PeanoCurve::setExitFace(firstCell, axis);
    } else {
      PeanoCurve::setEntryFace(firstCell, axis);
    }
    firstCell.setH(axis, coarseGrid.getH(axis) / 3.0);
    fineGridStatesPosition(axis) = 0;
    firstCell.setX(axis, coarseGrid.getX(axis));
    refineState(firstCell, fineGridStates, fineGridStatesPosition, axis - 1);

    PeanoCurve::invertEvenFlag(secondCell, axis);
    PeanoCurve::setEntryFace(secondCell, axis);
    PeanoCurve::setExitFace(secondCell, axis);
    secondCell.setH(axis, coarseGrid.getH(axis) / 3.0);
    fineGridStatesPosition(axis) = 1;
    secondCell.setX(axis, coarseGrid.getX(axis) + coarseGrid.getH(axis) / 3.0);
    refineState(secondCell, fineGridStates, fineGridStatesPosition, axis - 1);

    if (PeanoCurve::isTraversePositiveAlongAxis(coarseGrid, axis)) {
      PeanoCurve::setEntryFace(thirdCell, axis);
    } else {
      PeanoCurve::setExitFace(thirdCell, axis);
    }
    thirdCell.setH(axis, coarseGrid.getH(axis) / 3.0);
    fineGridStatesPosition(axis) = 2;
    thirdCell.setX(axis, coarseGrid.getX(axis) + 2.0 * coarseGrid.getH(axis) / 3.0);
    refineState(thirdCell, fineGridStates, fineGridStatesPosition, axis - 1);
  }

  if (axis == Dimensions - 1) {
    for (int i = 0; i < ThreePowerD; i++) {
      for (int d = 0; d < TwoTimesD; d++) {
        assertion6(
          fineGridStates[i].getAccessNumber(d) > -2 * Dimensions,
          i,
          d,
          fineGridStates[i].toString(),
          coarseGrid.toString(),
          ThreePowerD,
          TwoTimesD
        );
        assertion6(
          fineGridStates[i].getAccessNumber(d) < 2 * Dimensions,
          i,
          d,
          fineGridStates[i].toString(),
          coarseGrid.toString(),
          ThreePowerD,
          TwoTimesD
        );
      }
    }
  }
}

tarch::la::Vector<Dimensions, int> peano4::grid::Spacetree::convertToIntegerVector(const std::bitset<Dimensions>& in) {
  tarch::la::Vector<Dimensions, int> result;
  for (int d = 0; d < Dimensions; d++) {
    result[d] = in[d] ? 1 : 0;
  }
  return result;
}

void peano4::grid::Spacetree::receiveAndMergeGridVertexAtVerticalBoundary(GridVertex& vertex) {
  logTraceInWith2Arguments("receiveAndMergeGridVertexAtVerticalBoundary(GridVertex)", vertex.toString(), _id);

  for (auto p : _joining) {
    if (tarch::la::contains(vertex.getAdjacentRanks(), p)) {
      const int stackNo = peano4::parallel::Node::getInstance().getInputStackNumberForVerticalDataExchange(p);
      logDebug(
        "receiveAndMergeGridVertexAtVerticalBoundary(GridVertex)",
        "merge "
          << vertex.toString() << " with its replica from worker as worker is joining. Incoming stack no=" << stackNo
      );

      assertion3(not _vertexStack.getForPop(_id, stackNo)->empty(), _id, stackNo, vertex.toString());
      GridVertex copyFromFormerWorker = _vertexStack.getForPop(_id, stackNo)->pop();

      assertionVectorNumericalEquals3(
        vertex.getX(), copyFromFormerWorker.getX(), vertex.toString(), copyFromFormerWorker.toString(), _id
      );

      vertex.setAdjacentRanks(copyFromFormerWorker.getAdjacentRanks());
      logDebug(
        "receiveAndMergeGridVertexAtVerticalBoundary(GridVertex)", "updated adjacency lists: " << vertex.toString()
      );
    }
  }

  logTraceOut("receiveAndMergeGridVertexAtVerticalBoundary(GridVertex)");
}

void peano4::grid::Spacetree::updateVertexAfterLoad(
  [[maybe_unused]] GridVertex&                               vertex,
  [[maybe_unused]] GridVertex                                fineGridVertices[TwoPowerD],
  [[maybe_unused]] const tarch::la::Vector<Dimensions, int>& position,
  [[maybe_unused]] TraversalObserver&                        observer
) {
  logTraceInWith2Arguments("updateVertexAfterLoad(GridVertex&)", vertex.toString(), _id);

  if (_spacetreeState != SpacetreeState::NewFromSplit and _spacetreeState != SpacetreeState::EmptyRun) {
    receiveAndMergeGridVertexAtHorizontalBoundary(vertex);
    receiveAndMergeGridVertexAtVerticalBoundary(vertex);

    vertex.setHasBeenAntecessorOfRefinedVertexInPreviousTreeSweep(
      vertex.getIsAntecessorOfRefinedVertexInCurrentTreeSweep()
    );
    vertex.setHasBeenParentOfSubtreeVertexInPreviousTreeSweep(vertex.getIsParentOfSubtreeVertexInCurrentTreeSweep());

    vertex.setIsAntecessorOfRefinedVertexInCurrentTreeSweep(false);
    vertex.setIsParentOfSubtreeVertexInCurrentTreeSweep(false);
    vertex.setNumberOfAdjacentRefinedLocalCells(0);

    if (vertex.getState() == GridVertex::State::RefinementTriggered) {
      if (isVertexAdjacentToLocalSpacetree(vertex, true, true)) {
        logDebug("updateVertexAfterLoad()", "switch vertex to refining on tree " << _id << ": " << vertex.toString());
        vertex.setState(GridVertex::State::Refining);
        _statistics.setNumberOfRefiningVertices( _statistics.getNumberOfRefiningVertices()+1 );
      } else {
        vertex.setState(GridVertex::State::Unrefined);
        // Could be set by number of adjacent cells, e.g.
        // Anyway, don't reset stationary counter as this might
        // stop the tree from merging into its father
        //_statistics.setStationarySweeps( 0 );
      }
    } else if (vertex.getState() == GridVertex::State::EraseTriggered) {
      if (vertex.getHasBeenAntecessorOfRefinedVertexInPreviousTreeSweep()) {
        logDebug(
          "updateVertexAfterLoad(...)",
          "vertex "
            << vertex.toString() << " may not be erased on tree " << _id
            << " as it is father of further refined vertices. Unroll flag"
        );
        vertex.setState(GridVertex::State::Refined);
        _statistics.setEraseCommandHasBeenVetoed(true);
      } else {
        logDebug(
          "updateVertexAfterLoad(...)", "erase vertex " << vertex.toString() << " outside of domain on tree " << _id
        );
        vertex.setState(GridVertex::State::Erasing);
        _statistics.setNumberOfErasingVertices( _statistics.getNumberOfErasingVertices()+1 );
      }
    }

    // has to be here. Don't want to interfere with state splitting
    if (
      not isVertexAdjacentToLocalSpacetree(vertex,true,true)
      and
      not vertex.getHasBeenAntecessorOfRefinedVertexInPreviousTreeSweep()
      and
      vertex.getState()==GridVertex::State::Refined
    ) {
      logDebug(
        "updateVertexAfterLoad(GridVertex&)", "would like to erase " << vertex.toString() << " in spacetree " << _id
      );
      vertex.setState(GridVertex::State::EraseTriggered);
    }
  }

  if (_spacetreeState == SpacetreeState::Joining and isVertexAdjacentToLocalSpacetree(vertex, true, true)) {
    const int stackNo = peano4::parallel::Node::getInstance().getOutputStackNumberForVerticalDataExchange(_masterId);
    logDebug(
      "updateVertexAfterLoad(GridVertex&)",
      "stream vertex "
        << vertex.toString() << " from tree " << _id << " to master " << _masterId << " through stack " << stackNo
    );
    _vertexStack.getForPush(_id, stackNo)->push(vertex);
  }

  logTraceOutWith1Argument("updateVertexAfterLoad(GridVertex&)", vertex.toString());
}

bool peano4::grid::Spacetree::restrictToCoarseGrid(
  const tarch::la::Vector<Dimensions, int>& coarseVertexPosition,
  const tarch::la::Vector<Dimensions, int>& fineVertexPosition
) {
  bool result = true;
  for (int d = 0; d < Dimensions; d++) {
    assertion2(coarseVertexPosition(d) >= 0, coarseVertexPosition, fineVertexPosition);
    assertion2(coarseVertexPosition(d) <= 1, coarseVertexPosition, fineVertexPosition);

    assertion2(fineVertexPosition(d) >= 0, coarseVertexPosition, fineVertexPosition);
    assertion2(fineVertexPosition(d) <= 3, coarseVertexPosition, fineVertexPosition);

    result
      &= ((coarseVertexPosition(d) == 1 and fineVertexPosition(d) > 0) or (coarseVertexPosition(d) == 0 and fineVertexPosition(d) < 3));
  }

  return result;
}

void peano4::grid::Spacetree::updateVertexBeforeStore(
  GridVertex&                               vertex,
  GridVertex                                coarseGridVertices[TwoPowerD],
  const tarch::la::Vector<Dimensions, int>& fineVertexPositionWithinPatch
) {
  logTraceInWith2Arguments("updateVertexBeforeStore()", vertex.toString(), _id);

  if (_spacetreeState != SpacetreeState::EmptyRun) {
    if (vertex.getState() == GridVertex::State::New) {
      vertex.setState(GridVertex::State::Unrefined);
    }

    if (
      _spacetreeState==SpacetreeState::Running
      and
      vertex.getNumberOfAdjacentRefinedLocalCells()==TwoPowerD
      and
      vertex.getState()==GridVertex::State::Unrefined
    ) {
      vertex.setState(GridVertex::State::RefinementTriggered);
      logDebug(
        "updateVertexBeforeStore(...)",
        "have to post-refine vertex "
          << vertex.toString() << " as it surrounded by 2^d refined cells on tree " << _id << " x "
          << peano4::grid::toString(_spacetreeState)
      );
    }

    /*
        @todo Do we want to avoid hanging vertices along boundary? I think this would make sense

        if (
          vertex.getState()==GridVertex::State::Unrefined
          and
          vertex.
        ) {
          vertex.setState( GridVertex::State::RefinementTriggered );
          logDebug( "updateVertexBeforeStore(...)", "have to post-refine vertex " << vertex.toString() );
        }
    */

    bool restrictIsAntecessorOfRefinedVertex = vertex.getIsAntecessorOfRefinedVertexInCurrentTreeSweep();

    if (vertex.getState() == GridVertex::State::RefinementTriggered) {
      restrictIsAntecessorOfRefinedVertex = true;
      _statistics.setNumberOfRefinementTriggeredVertices( _statistics.getNumberOfRefinementTriggeredVertices()+1 );
    } else if (vertex.getState() == GridVertex::State::Refining) {
      vertex.setState(GridVertex::State::Refined);
      restrictIsAntecessorOfRefinedVertex = true;
    } else if (vertex.getState() == GridVertex::State::EraseTriggered) {
      restrictIsAntecessorOfRefinedVertex = true;
      _statistics.setNumberOfEraseTriggeredVertices( _statistics.getNumberOfEraseTriggeredVertices()+1 );
    } else if (vertex.getState() == GridVertex::State::Erasing) {
      vertex.setState(GridVertex::State::Unrefined);
    }

    sendGridVertex(vertex);

    if (restrictIsAntecessorOfRefinedVertex) {
      dfor2(k) if (restrictToCoarseGrid(k, fineVertexPositionWithinPatch)) {
        logDebug(
          "updateVertexBeforeStore(...)",
          "set antecessor flag (veto coarsenign) on vertex " << coarseGridVertices[kScalar].toString(
          ) << " due to vertex " << vertex.toString()
        );
        coarseGridVertices[kScalar].setIsAntecessorOfRefinedVertexInCurrentTreeSweep(true);
        coarseGridVertices[kScalar].setIsParentOfSubtreeVertexInCurrentTreeSweep(
          coarseGridVertices[kScalar].getIsParentOfSubtreeVertexInCurrentTreeSweep()
          or vertex.getIsParentOfSubtreeVertexInCurrentTreeSweep()
        );
      }
      enddforx
    }

    if (shouldEraseAdjacencyInformation(vertex, coarseGridVertices, fineVertexPositionWithinPatch)) {
      vertex.setAdjacentRanks(InvalidRank);
    }
  }

  logTraceOutWith2Arguments("updateVertexBeforeStore()", vertex.toString(), _id);
}

bool peano4::grid::Spacetree::shouldEraseAdjacencyInformation(
  const GridVertex&                  vertex,
  GridVertex                         coarseGridVertices[TwoPowerD],
  tarch::la::Vector<Dimensions, int> fineVertexPositionWithinPatch
) const {
  if (isVertexAdjacentToLocalSpacetree(vertex, true, true) or vertex.getState() != GridVertex::State::Unrefined) {
    return false;
  }

  logTraceInWith2Arguments("shouldEraseAdjacencyInformation(...)", vertex.toString(), fineVertexPositionWithinPatch);
  for (int d = 0; d < Dimensions; d++) {
    if (fineVertexPositionWithinPatch(d) != 0 and fineVertexPositionWithinPatch(d) != 3) {
      tarch::la::Vector<Dimensions, int> positionA = fineVertexPositionWithinPatch;
      tarch::la::Vector<Dimensions, int> positionB = fineVertexPositionWithinPatch;

      positionA(d) = 0;
      positionB(d) = 3;

      bool result = shouldEraseAdjacencyInformation(vertex, coarseGridVertices, positionA)
                    and shouldEraseAdjacencyInformation(vertex, coarseGridVertices, positionB);

      logTraceOutWith1Argument("shouldEraseAdjacencyInformation(...)", result);
      return result;
    }
  }

  fineVertexPositionWithinPatch = fineVertexPositionWithinPatch / 3;

  bool result = not tarch::la::contains(
    coarseGridVertices[peano4::utils::dLinearised(fineVertexPositionWithinPatch, 2)].getAdjacentRanks(), _id
  );
  logTraceOutWith1Argument("shouldEraseAdjacencyInformation(...)", result);
  return result;
}

tarch::la::Vector<TwoPowerD, int> peano4::grid::Spacetree::getAdjacentRanksForNewVertex(
  GridVertex coarseGridVertices[TwoPowerD], const tarch::la::Vector<Dimensions, int>& vertexPositionWithin3x3Patch
) const {
  tarch::la::Vector<TwoPowerD, int> adjacentRanks(InvalidRank);

  dfor2(k) std::bitset<Dimensions> vertexToInherit;
  std::bitset<Dimensions>          indexToInherit;
  for (int d = 0; d < Dimensions; d++) {
    if (vertexPositionWithin3x3Patch(d) <= 1) {
      vertexToInherit.set(d, false);
      indexToInherit.set(d, k(d) > 0 or vertexPositionWithin3x3Patch(d) > 0);
    } else {
      vertexToInherit.set(d, true);
      indexToInherit.set(d, not(k(d) < 1 or vertexPositionWithin3x3Patch(d) < 3));
    }
  }
  logDebug(
    "createNewPersistentVertex(...)",
    "inherit "
      << indexToInherit.to_ulong() << "th index from coarse vertex " << vertexToInherit << " into local index "
      << kScalar
  );
  adjacentRanks(kScalar) = coarseGridVertices[vertexToInherit.to_ulong()].getAdjacentRanks(indexToInherit.to_ulong());
  enddforx

    return adjacentRanks;
}

void peano4::grid::Spacetree::loadVertices(
  const AutomatonState&                     fineGridStatesState,
  GridVertex                                coarseGridVertices[TwoPowerD],
  GridVertex                                fineGridVertices[TwoPowerD],
  const tarch::la::Vector<Dimensions, int>& cellPositionWithin3x3Patch,
  TraversalObserver&                        observer
) {
  logTraceInWith3Arguments("loadVertices(...)", fineGridStatesState.toString(), cellPositionWithin3x3Patch, _id);

  const std::bitset<Dimensions> coordinates = PeanoCurve::getFirstVertexIndex(fineGridStatesState);
  for (int i = 0; i < TwoPowerD; i++) {
    const std::bitset<Dimensions> vertexIndex(coordinates ^ std::bitset<Dimensions>(i));
    const tarch::la::Vector<Dimensions, int>
      vertexPositionWithinPatch = cellPositionWithin3x3Patch + convertToIntegerVector(vertexIndex);

    const tarch::la::Vector<Dimensions, double>
      x = fineGridStatesState.getX()
          + tarch::la::multiplyComponents(
            tarch::la::convertScalar<double>(convertToIntegerVector(vertexIndex)), fineGridStatesState.getH()
          );

    VertexType type        = _gridTraversalEventGenerator.getVertexType(coarseGridVertices, vertexPositionWithinPatch);
    int        stackNumber = PeanoCurve::getVertexReadStackNumber(fineGridStatesState, vertexIndex);

    // reset to persistent, as new vertex already has been generated
    if (not PeanoCurve::isInOutStack(stackNumber) and type == VertexType::New) {
      type = VertexType::Persistent;
      logDebug(
        "loadVertices(...)",
        "reset stack flag for local vertex " << vertexPositionWithinPatch << " from new/hanging to persistent"
      );
    }

    switch (type) {
    case VertexType::New:
      assertion(PeanoCurve::isInOutStack(stackNumber));
      fineGridVertices[peano4::utils::dLinearised(vertexIndex)] = createVertex(
        GridVertex::State::New,
        x,
        fineGridStatesState.getLevel(),
        getAdjacentRanksForNewVertex(coarseGridVertices, vertexPositionWithinPatch),
        true
      );
      break;
    case VertexType::Hanging:
      fineGridVertices[peano4::utils::dLinearised(vertexIndex)] = createVertex(
        GridVertex::State::HangingVertex,
        x,
        fineGridStatesState.getLevel(),
        getAdjacentRanksForNewVertex(coarseGridVertices, vertexPositionWithinPatch),
        true
      );
      break;
    case VertexType::Persistent: {
      logDebug("readVertices(...)", "read vertex from stack " << stackNumber);

      if (PeanoCurve::isInOutStack(stackNumber)) {
        assertion3(not _vertexStack.getForPop(_id, stackNumber)->empty(), _id, stackNumber, vertexIndex);
        fineGridVertices[peano4::utils::dLinearised(vertexIndex)] = _vertexStack.getForPop(_id, stackNumber)->pop();

        updateVertexAfterLoad(
          fineGridVertices[peano4::utils::dLinearised(vertexIndex)],
          coarseGridVertices,
          vertexPositionWithinPatch,
          observer
        );
      } else {
        assertion3(not _vertexStack.getForPop(_id, stackNumber)->empty(), _id, stackNumber, vertexIndex);
        fineGridVertices[peano4::utils::dLinearised(vertexIndex)] = _vertexStack.getForPop(_id, stackNumber)->pop();
      }
    } break;
    case VertexType::Delete: {
      logDebug("readVertices(...)", "read vertex from stack " << stackNumber);

      if (PeanoCurve::isInOutStack(stackNumber)) {
        assertion2(not _vertexStack.getForPop(_id, stackNumber)->empty(), stackNumber, _id);
        fineGridVertices[peano4::utils::dLinearised(vertexIndex)] = _vertexStack.getForPop(_id, stackNumber)->pop();

        updateVertexAfterLoad(
          fineGridVertices[peano4::utils::dLinearised(vertexIndex)],
          coarseGridVertices,
          vertexPositionWithinPatch,
          observer
        );
        fineGridVertices[peano4::utils::dLinearised(vertexIndex)].setState(GridVertex::State::Delete);
      } else {
        assertion2(not _vertexStack.getForPop(_id, stackNumber)->empty(), stackNumber, _id);
        fineGridVertices[peano4::utils::dLinearised(vertexIndex)] = _vertexStack.getForPop(_id, stackNumber)->pop();
      }
    } break;
    }
    logDebug(
      "loadVertices(...)",
      "handled "
        << peano4::grid::toString(type) << " vertex " << vertexIndex << " at " << vertexPositionWithinPatch << ": "
        << fineGridVertices[peano4::utils::dLinearised(vertexIndex)].toString()
    );

    assertionNumericalEquals5(
      fineGridVertices[peano4::utils::dLinearised(vertexIndex)].getX(),
      x,
      fineGridVertices[peano4::utils::dLinearised(vertexIndex)].toString(),
      fineGridStatesState.toString(),
      vertexIndex,
      toString(),
      _id
    );
    assertionEquals5(
      fineGridVertices[peano4::utils::dLinearised(vertexIndex)].getLevel(),
      fineGridStatesState.getLevel(),
      fineGridVertices[peano4::utils::dLinearised(vertexIndex)].toString(),
      fineGridStatesState.toString(),
      vertexIndex,
      toString(),
      _id
    );
  }

  logTraceOutWith1Argument("loadVertices(...)", fineGridStatesState.toString());
}

void peano4::grid::Spacetree::storeVertices(
  [[maybe_unused]] const AutomatonState&                     fineGridStatesState,
  [[maybe_unused]] GridVertex                                coarseGridVertices[TwoPowerD],
  [[maybe_unused]] GridVertex                                fineGridVertices[TwoPowerD],
  [[maybe_unused]] const tarch::la::Vector<Dimensions, int>& cellPositionWithin3x3Patch,
  [[maybe_unused]] TraversalObserver&                        observer
) {
  logTraceInWith1Argument("storeVertices(...)", fineGridStatesState.toString());

  const std::bitset<Dimensions> coordinates = PeanoCurve::getFirstVertexIndex(fineGridStatesState);
  for (int i = 0; i < TwoPowerD; i++) {
    const std::bitset<Dimensions> vertexIndex(coordinates ^ std::bitset<Dimensions>(i));
    const tarch::la::Vector<Dimensions, int>
      vertexPositionWithinPatch = cellPositionWithin3x3Patch + convertToIntegerVector(vertexIndex);

    // const tarch::la::Vector<Dimensions,double> x = fineGridStatesState.getX()
    //   + tarch::la::multiplyComponents(
    //       tarch::la::convertScalar<double>( convertToIntegerVector(vertexIndex) ),
    //       fineGridStatesState.getH()
    //     );

    const int  stackNumber = PeanoCurve::getVertexWriteStackNumber(fineGridStatesState, vertexIndex);
    VertexType type        = _gridTraversalEventGenerator.getVertexType(coarseGridVertices, vertexPositionWithinPatch);

    if (not PeanoCurve::isInOutStack(stackNumber) and type == VertexType::Delete) {
      type = VertexType::Persistent;
      logDebug(
        "storeVertices(...)",
        "reset stack flag for local vertex " << vertexPositionWithinPatch << " from new/hanging to persistent"
      );
    }

    switch (type) {
    case VertexType::New:
    case VertexType::Persistent: {
      logDebug(
        "storeVertices(...)",
        "write vertex "
          << fineGridVertices[peano4::utils::dLinearised(vertexIndex)].toString() << " to stack " << stackNumber
      );
      if (PeanoCurve::isInOutStack(stackNumber)) {
        updateVertexBeforeStore(
          fineGridVertices[peano4::utils::dLinearised(vertexIndex)], coarseGridVertices, vertexPositionWithinPatch
        );
      }
      _vertexStack.getForPush(_id, stackNumber)->push(fineGridVertices[peano4::utils::dLinearised(vertexIndex)]);
    } break;
    case VertexType::Hanging:
      logDebug(
        "storeVertices(...)", "discard vertex " << fineGridVertices[peano4::utils::dLinearised(vertexIndex)].toString()
      );
      break;
    case VertexType::Delete:
      logDebug(
        "storeVertices(...)", "delete vertex " << fineGridVertices[peano4::utils::dLinearised(vertexIndex)].toString()
      );
      assertion(PeanoCurve::isInOutStack(stackNumber));
      break;
    }
  }

  logTraceOutWith1Argument("storeVertices(...)", fineGridStatesState.toString());
}

bool peano4::grid::Spacetree::doesRankIndexIdentifyHorizontalDataExchange(int rank, bool calledByReceivingProcess)
  const {
  const bool receiverCriteria = (_joining.count(rank) == 0) and (_splitting.count(rank) == 0);
  const bool senderCriteria   = (_joining.count(rank) == 0) and (_splitTriggered.count(rank) == 0)
                              and _spacetreeState != SpacetreeState::Joining;

  const bool mandatoryCriteria = rank != _id and rank != InvalidRank and rank != RankOfPeriodicBoundaryCondition;

  return calledByReceivingProcess ? (mandatoryCriteria and receiverCriteria) : (mandatoryCriteria and senderCriteria);
}

bool peano4::grid::Spacetree::isFaceAlongPeriodicBoundaryCondition(
  GridVertex fineGridVertices[TwoPowerD], int faceNumber, bool calledByReceivingProcess
) const {
  logTraceInWith2Arguments("isFaceAlongPeriodicBoundaryCondition(...)", faceNumber, calledByReceivingProcess);

  tarch::la::Vector<TwoPowerD, int> adjacentRanksOfFace = _gridTraversalEventGenerator.getAdjacentRanksOfFace(
    fineGridVertices, faceNumber, calledByReceivingProcess
  );

  bool isAdjacentToLocalRank              = false;
  bool holdsPeriodicBoundaryConditionFlag = false; // semantics is either has been local or will be local
  for (int i = 0; i < TwoPowerD; i++) {
    isAdjacentToLocalRank |= adjacentRanksOfFace(i) == _id;
    holdsPeriodicBoundaryConditionFlag |= adjacentRanksOfFace(i) == RankOfPeriodicBoundaryCondition;
  }

  holdsPeriodicBoundaryConditionFlag &= isAdjacentToLocalRank;

  logTraceOutWith2Arguments(
    "isFaceAlongPeriodicBoundaryCondition(...)", holdsPeriodicBoundaryConditionFlag, isAdjacentToLocalRank
  );
  return holdsPeriodicBoundaryConditionFlag;
}

int peano4::grid::Spacetree::getNeighbourTrees(
  GridVertex fineGridVertices[TwoPowerD], int faceNumber, bool calledByReceivingProcess
) const {
  logTraceInWith3Arguments("getNeighbourTrees(...)", faceNumber, calledByReceivingProcess, _id);

  tarch::la::Vector<TwoPowerD, int> adjacentRanksOfFace = _gridTraversalEventGenerator.getAdjacentRanksOfFace(
    fineGridVertices, faceNumber, calledByReceivingProcess
  );

  logDebug("getNeighbourTrees(...)", "face adjacency list=" << adjacentRanksOfFace);

  // Study whether face is local and who neighbours it. See routine
  // documentation of our particular flavour of localness in this
  // case.
  // --------------------------------------------------------------
  bool isAdjacentToLocalRank = false; // semantics is either has been local or will be local
  int  neighbour             = TraversalObserver::NoData;
  for (int i = 0; i < TwoPowerD; i++) {
    const bool mandatoryCriteria = adjacentRanksOfFace(i) != _id and adjacentRanksOfFace(i) != InvalidRank
                                   and adjacentRanksOfFace(i) != RankOfPeriodicBoundaryCondition
                                   and _spacetreeState != SpacetreeState::EmptyRun;

    if (calledByReceivingProcess) {
      isAdjacentToLocalRank |= adjacentRanksOfFace(i) == _id or _splitTriggered.count(adjacentRanksOfFace(i)) == 1
                               or _splitting.count(adjacentRanksOfFace(i)) == 1;

      const bool receiverCriteria = _splitTriggered.count(adjacentRanksOfFace(i)) == 0
                                    and _splitting.count(adjacentRanksOfFace(i)) == 0
                                    and _spacetreeState != SpacetreeState::NewFromSplit;

      if (mandatoryCriteria and receiverCriteria) {
        neighbour = adjacentRanksOfFace(i);
      }
    } else {
      isAdjacentToLocalRank |= adjacentRanksOfFace(i) == _id or _splitTriggered.count(adjacentRanksOfFace(i)) == 1;

      const bool senderCriteria = _splitTriggered.count(adjacentRanksOfFace(i)) == 0;

      if (mandatoryCriteria and senderCriteria) {
        neighbour = adjacentRanksOfFace(i);
      }
    }
  }

  if (not isAdjacentToLocalRank) {
    neighbour = TraversalObserver::NoData;
  }

  logTraceOutWith1Argument("getNeighbourTrees(...)", neighbour);
  return neighbour;
}

std::set<int> peano4::grid::Spacetree::getNeighbourTrees(const GridVertex& vertex, bool calledByReceivingProcess)
  const {
  std::set<int> neighbourIds;

  const bool isLocalVertex = calledByReceivingProcess ? isVertexAdjacentToLocalSpacetree(vertex, true, false)
                                                      : isVertexAdjacentToLocalSpacetree(vertex, false, true);

  if (isLocalVertex) {
    auto adjacentRanks = calledByReceivingProcess ? vertex.getBackupOfAdjacentRanks() : vertex.getAdjacentRanks();

    for (int i = 0; i < TwoPowerD; i++) {
      if (doesRankIndexIdentifyHorizontalDataExchange(adjacentRanks(i), calledByReceivingProcess)) {
        neighbourIds.insert(adjacentRanks(i));
      }
    }
  }

  return neighbourIds;
}

void peano4::grid::Spacetree::mergeGridVertexAdjacencyListsAtHorizontalDomainBoundary(
  GridVertex& vertex, const GridVertex& inVertex, int neighbour
) {
  //
  // Merge adjacency lists. The neighbour owns some entries
  //
  for (int i = 0; i < TwoPowerD; i++) {
    if (vertex.getAdjacentRanks(i) == neighbour and neighbour != InvalidRank) {
      if (inVertex.getAdjacentRanks(i) != vertex.getAdjacentRanks(i)) {
        logDebug(
          "mergeGridVertexAdjacencyListsAtHorizontalDomainBoundary(...)",
          "update "
            << i << "th entry of adjacency data of vertex " << vertex.toString() << " with neighbouring vertex "
            << inVertex.toString() << " on tree " << _id
        );
      }
      vertex.setAdjacentRanks(i, inVertex.getAdjacentRanks(i));
    }
  }
}

void peano4::grid::Spacetree::mergeGridVertexRefinementStateAtHorizontalDomainBoundary(
  [[maybe_unused]] GridVertex& vertex, [[maybe_unused]] const GridVertex& inVertex, [[maybe_unused]] int neighbour
) {
  assertion4(
    vertex.getState() != GridVertex::State::HangingVertex, inVertex.toString(), vertex.toString(), _id, neighbour
  );
  assertion4(
    inVertex.getState() != GridVertex::State::HangingVertex, inVertex.toString(), vertex.toString(), _id, neighbour
  );
  assertion6(
    tarch::la::equals(vertex.getX(), inVertex.getX())
    or
    (
      tarch::la::contains(vertex.getAdjacentRanks(),RankOfPeriodicBoundaryCondition)
      and
      (_periodicBC.count()>1 or tarch::la::countEqualEntries(vertex.getX(), inVertex.getX())==Dimensions-static_cast<int>(_periodicBC.count()))
    ),
    inVertex.toString(), vertex.toString(), _id, neighbour,
    tarch::la::countEqualEntries(vertex.getX(), inVertex.getX()), _periodicBC
  );
  assertionEquals4(vertex.getLevel(), inVertex.getLevel(), inVertex.toString(), vertex.toString(), _id, neighbour);
  assertion4(
    not(vertex.getState() == GridVertex::State::Refined and inVertex.getState() == GridVertex::State::Erasing),
    inVertex.toString(),
    vertex.toString(),
    _id,
    neighbour
  );
  assertion4(
    not(vertex.getState() == GridVertex::State::Refined and inVertex.getState() == GridVertex::State::Unrefined),
    inVertex.toString(),
    vertex.toString(),
    _id,
    neighbour
  );

  //
  // Merge helper flags
  //
  vertex.setIsAntecessorOfRefinedVertexInCurrentTreeSweep(
    vertex.getIsAntecessorOfRefinedVertexInCurrentTreeSweep()
    or inVertex.getIsAntecessorOfRefinedVertexInCurrentTreeSweep()
  );

  //
  // Update refinement flags
  //
  assertion3(vertex.getState() != GridVertex::State::Erasing, vertex.toString(), inVertex.toString(), _id);
  assertion3(vertex.getState() != GridVertex::State::Refining, vertex.toString(), inVertex.toString(), _id);

  const bool OnlyNeighbourHasTriggeredRefinement
    = inVertex.getState() == GridVertex::State::RefinementTriggered
      && (vertex.getState() == GridVertex::State::Unrefined or vertex.getState() == GridVertex::State::New or vertex.getState() == GridVertex::State::Delete);
  const bool OnlyLocalHasTriggeredRefinement =
      vertex.getState()==GridVertex::State::RefinementTriggered &&
      (inVertex.getState()==GridVertex::State::Unrefined or inVertex.getState()==GridVertex::State::New or inVertex.getState()==GridVertex::State::Delete);
  const bool OnlyNeighbourHasTriggeredErase = inVertex.getState() == GridVertex::State::EraseTriggered
                                              && vertex.getState() == GridVertex::State::Refined;
  const bool OnlyLocalHasTriggeredErase = vertex.getState() == GridVertex::State::EraseTriggered
                                          && inVertex.getState() == GridVertex::State::Refined;

  if (OnlyNeighbourHasTriggeredRefinement || OnlyLocalHasTriggeredRefinement) {
    vertex.setState(GridVertex::State::RefinementTriggered);
    logDebug(
      "mergeGridVertexRefinementStateAtHorizontalDomainBoundary( GridVertex )",
      "set state to " << vertex.toString() << " on tree " << _id << " due to merge with neighbour"
    );
  } else if (OnlyNeighbourHasTriggeredErase || OnlyLocalHasTriggeredErase) {
    vertex.setState(GridVertex::State::EraseTriggered);
    logDebug(
      "mergeGridVertexRefinementStateAtHorizontalDomainBoundary( GridVertex )",
      "set state to " << vertex.toString() << " on tree " << _id << " due to merge with neighbour"
    );
  } else {
    assertion4(vertex.getState() == inVertex.getState(), inVertex.toString(), vertex.toString(), _id, neighbour);
  }
}

void peano4::grid::Spacetree::receiveAndMergeGridVertexAtHorizontalBoundary(GridVertex& vertex) {
  assertion(_spacetreeState != SpacetreeState::NewFromSplit and _spacetreeState != SpacetreeState::EmptyRun);

  logTraceInWith1Argument("receiveAndMergeGridVertexAtHorizontalBoundary(...)", vertex.toString());

  //
  // Backup adjacency lists
  //
  vertex.setBackupOfAdjacentRanks(vertex.getAdjacentRanks());

  std::set<int> neighbourIds = getNeighbourTrees(vertex, true);
  for (auto neighbour : neighbourIds) {
    assertion1(neighbour >= 0, neighbour);
    const int inStack = peano4::parallel::Node::getInstance().getInputStackNumberForHorizontalDataExchange(neighbour);

    assertion4(_vertexStack.holdsStack(_id, inStack), _id, inStack, neighbour, vertex.toString());
    assertion4(not _vertexStack.getForPop(_id, inStack)->empty(), _id, inStack, neighbour, vertex.toString());
    GridVertex inVertex = _vertexStack.getForPop(_id, inStack)->pop();

    mergeGridVertexRefinementStateAtHorizontalDomainBoundary(vertex, inVertex, neighbour);
    mergeGridVertexAdjacencyListsAtHorizontalDomainBoundary(vertex, inVertex, neighbour);
  }

  std::set<peano4::parallel::Node::PeriodicBoundaryStackIdentifier>
    periodicBCOutputStacks = _id == 0 ? peano4::parallel::Node::getInstance()
                                          .getOutputStacksForPeriodicBoundaryExchange(vertex.getAdjacentRanks())
                                      : std::set<peano4::parallel::Node::PeriodicBoundaryStackIdentifier>();
  std::set<peano4::parallel::Node::PeriodicBoundaryStackIdentifier> periodicBCInputStacks;
  for (auto& p : periodicBCOutputStacks) {
    periodicBCInputStacks.insert(peano4::parallel::Node::PeriodicBoundaryStackIdentifier(
      peano4::parallel::Node::getPeriodicBoundaryExchangeInputStackNumberForOutputStack(p)
    ));
  }

  for (auto stackNo : periodicBCInputStacks) {
    assertion4(_id == 0, _id, stackNo.first, stackNo.second, vertex.toString());
    assertion3(not _vertexStack.getForPop(_id, stackNo.first)->empty(), stackNo.first, stackNo.second, _id);
    GridVertex inVertex = _vertexStack.getForPop(_id, stackNo.first)->pop();
    logDebug(
      "receiveAndMergeGridVertexAtHorizontalBoundary(...)",
      "read periodic BC data from stack " << stackNo.first << ": " << inVertex.toString()
    );
    logDebug(
      "receiveAndMergeGridVertexAtHorizontalBoundary(...)", "normals of involved symmetry axes: " << stackNo.second
    );
    mergeGridVertexRefinementStateAtHorizontalDomainBoundary(vertex, inVertex, _id);

    dfor2(k) assertion3(
      vertex.getAdjacentRanks(kScalar) == RankOfPeriodicBoundaryCondition or vertex.getAdjacentRanks(kScalar) == _id
        or vertex.getAdjacentRanks(kScalar) == InvalidRank,
      vertex.toString(),
      inVertex.toString(),
      _id
    );
    enddforx
  }

  logTraceOut("receiveAndMergeGridVertexAtHorizontalBoundary(...)");
}

void peano4::grid::Spacetree::sendGridVertex(const GridVertex& vertex) {
  logTraceInWith2Arguments("sendGridVertex(GridVertex)", vertex.toString(), _id);

  assertion2(_spacetreeState != SpacetreeState::EmptyRun, _id, peano4::grid::toString(_spacetreeState));

  std::set<int> outRanks = getNeighbourTrees(vertex, false);

  for (auto p : outRanks) {
    //
    // Boundary exchange
    //
    const int stackNo = peano4::parallel::Node::getInstance().getOutputStackNumberForHorizontalDataExchange(p);

    GridVertex vertexCopy = vertex;
    for (int i = 0; i < TwoPowerD; i++) {
      int targetRank = vertexCopy.getAdjacentRanks(i);
      if (_spacetreeState == SpacetreeState::JoinTriggered and targetRank == _id and p != _masterId) {
        vertexCopy.setAdjacentRanks(i, _masterId);
      }
    }

    _vertexStack.getForPush(_id, stackNo)->push(vertexCopy);
  }

  std::set<peano4::parallel::Node::PeriodicBoundaryStackIdentifier>
    periodicBCStacks = _id == 0 ? peano4::parallel::Node::getInstance()
                                    .getOutputStacksForPeriodicBoundaryExchange(vertex.getAdjacentRanks())
                                : std::set<peano4::parallel::Node::PeriodicBoundaryStackIdentifier>();

  for (auto stackNo : periodicBCStacks) {
    _vertexStack.getForPush(_id, stackNo.first)->push(vertex);
    logDebug(
      "sendGridVertex(GridVertex)",
      "vertex "
        << vertex.toString() << " on tree " << _id << " goes to stack " << stackNo.first << " to realise periodic BC"
    );
  }

  logTraceOutWith1Argument("sendGridVertex(GridVertex)", isVertexAdjacentToLocalSpacetree(vertex, true, true));
}

void peano4::grid::Spacetree::incrementNumberOfAdjacentRefinedLocalCells(GridVertex vertices[TwoPowerD]) {
  dfor2(k) vertices[kScalar].setNumberOfAdjacentRefinedLocalCells(
    vertices[kScalar].getNumberOfAdjacentRefinedLocalCells() + 1
  );
  logDebug(
    "incrementNumberOfAdjacentRefinedLocalCells(...)", "incremented counter of " << vertices[kScalar].toString()
  );
  enddforx
}

void peano4::grid::Spacetree::updateVertexRanksWithinCell(GridVertex fineGridVertices[TwoPowerD], int newId) {
  dfor2(k) fineGridVertices[kScalar].setAdjacentRanks(TwoPowerD - kScalar - 1, newId);
  enddforx
}

void peano4::grid::Spacetree::evaluateGridControlEvents(
  const AutomatonState& state, GridVertex coarseGridVertices[TwoPowerD], GridVertex fineGridVertices[TwoPowerD]
) {
  if (not _gridControlEvents.empty()) {
    logTraceInWith2Arguments("evaluateGridControlEvents(...)", state.toString(), _gridControlEvents.size());

    assertion1(
      _spacetreeState != SpacetreeState::EmptyRun and _spacetreeState != SpacetreeState::NewFromSplit
        and _spacetreeState != SpacetreeState::Joining,
      toString()
    );

    bool mayChangeGrid = true;
    for (int i = 0; i < TwoPowerD; i++) {
      // excluding refinement triggered and refining ensures that we have no immediate
      // refine anymore. This is important for the adjacency lists. We have to allow
      // erase triggered, as the grid control events are evaluated top-down, i.e. data
      // might be set.
      mayChangeGrid &= (
        coarseGridVertices[i].getState()==GridVertex::State::HangingVertex
        or
        coarseGridVertices[i].getState()==GridVertex::State::Unrefined
        or
        coarseGridVertices[i].getState()==GridVertex::State::Refined
        or
        coarseGridVertices[i].getState()==GridVertex::State::EraseTriggered
      );
    }

    bool refine = false;
    bool erase  = false;

    std::bitset<TwoPowerD> refineVertex;
    if (mayChangeGrid) {
      for (auto p : _gridControlEvents) {
        if (
          p.getRefinementControl()==GridControlEvent::RefinementControl::Refine
          and
          tarch::la::allGreaterEquals( state.getH(), p.getH() )
        ) {
          dfor2(i)
            tarch::la::Vector<Dimensions, double> x = state.getX();
            for (int d = 0; d < Dimensions; d++) {
              x(d) += i(d) * state.getH()(d);
            }
            if (overlaps(x, p)) {
              refineVertex[iScalar] = true;
              refine                = true;
            }
          enddforx
        }

        if (
          isContained(state,p,3.0)
          and
          p.getRefinementControl()==GridControlEvent::RefinementControl::Erase
          and
          tarch::la::allSmaller( state.getH(), p.getH() )
        ) {
          erase = true;
        }
      }
    }

    logDebug(
      "evaluateGridControlEvents(...)",
      _gridControlEvents.size(
      ) << " event(s) in state "
        << state.toString() << " trigger change=" << mayChangeGrid << ", refine=" << refine << ", erase=" << erase
    );

    if (refine) {
      bool haveTriggeredRefinementForAtLeastOneVertex = false;
      dfor2(i
      ) if (refineVertex[iScalar] and isVertexAdjacentToLocalSpacetree(fineGridVertices[iScalar], true, true) and fineGridVertices[iScalar].getState() == GridVertex::State::Unrefined) {
        fineGridVertices[iScalar].setState(GridVertex::State::RefinementTriggered);
        haveTriggeredRefinementForAtLeastOneVertex = true;
      }
      enddforx

        if (not haveTriggeredRefinementForAtLeastOneVertex) {
        logDebug("evaluate...", "wanted to refine cell " << state.toString() << " but no vertex is refinable");
      }
    } else if (erase) {
      for (int i = 0; i < TwoPowerD; i++) {
        if (isVertexAdjacentToLocalSpacetree(fineGridVertices[i], true, true) and fineGridVertices[i].getState() == GridVertex::State::Refined) {
          fineGridVertices[i].setState(GridVertex::State::EraseTriggered);
        }
      }
    }

    logTraceOutWith3Arguments("evaluateGridControlEvents(...)", state.toString(), refine, erase);
  }
}

void peano4::grid::Spacetree::descend(
  const AutomatonState& state, GridVertex vertices[TwoPowerD], TraversalObserver& observer
) {
  assertion(isSpacetreeNodeRefined(vertices));
  logTraceInWith2Arguments("descend(...)", state.toString(), _id);

#if PeanoDebug >= 2
  dfor2(k) logDebug("descend(...)", "-" << vertices[kScalar].toString());
  enddforx
#endif

    peano4::utils::LoopDirection loopDirection
    = PeanoCurve::getLoopDirection(state);

  //
  // Construct the 3^d new children states
  //
  AutomatonState fineGridStates[ThreePowerD];
  refineState(state, fineGridStates);

#if PeanoDebug >= 2
  dfor3(k) logDebug("descend(...)", "-" << fineGridStates[kScalar].toString());
  enddforx
#endif

    //
    // Loop over children
    //
    zfor3(k, loopDirection)
    //
    // Load cell's vertices
    //
    GridVertex fineGridVertices[TwoPowerD];
  loadVertices(fineGridStates[peano4::utils::dLinearised(k, 3)], vertices, fineGridVertices, k, observer);

  mergeCellFromWorkerWithMasterThroughoutJoin(vertices, fineGridVertices);

  //
  // Enter cell
  //

  // flag areas which fork off further
  if (isSpacetreeNodeLocal(fineGridVertices, false, false) and not isSpacetreeNodeLocal(vertices, false, false)) {
    markVerticesAroundForkedCell(vertices, fineGridVertices);
  } else if (not isSpacetreeNodeLocal(fineGridVertices, false, false) and isSpacetreeNodeLocal(vertices, false, false)) {
    markVerticesAroundForkedCell(vertices, fineGridVertices);
  }

  // refinement control
  if (isSpacetreeNodeLocal(fineGridVertices, false, false)) {
    evaluateGridControlEvents(fineGridStates[peano4::utils::dLinearised(k, 3)], vertices, fineGridVertices);
  }

  splitCellTopDown(
    fineGridStates[peano4::utils::dLinearised(k, 3)],
    vertices,
    fineGridVertices
  );

  GridTraversalEvent enterCellTraversalEvent = _gridTraversalEventGenerator.createEnterCellTraversalEvent(
    vertices,
    fineGridVertices,
    fineGridStates[peano4::utils::dLinearised(k, 3)],
    _splitTriggered,
    _splitting,
    _joinTriggered,
    _joining,
    _hasSplit,
    k,
    _spacetreeState == SpacetreeState::Running
  );

  // We decide once per cell whether the observer sees it. The call stack
  // pushes a block in loadCell() and pops it in storeCell(), i.e. we have to
  // skip both or none.
  const bool skipFullyRemoteCell = observer.canSkipFullyRemoteCells()
                               and _spacetreeState == SpacetreeState::Running
                               and GridTraversalEventGenerator::mayMaskDataOnIntermediateStacks(
                                     _splitTriggered, _splitting, _joinTriggered, _joining, _hasSplit, true
                                   )
                               and GridTraversalEventGenerator::isFullyRemoteEnterEvent(enterCellTraversalEvent);

  if (not skipFullyRemoteCell) {
    observer.loadCell(
      _gridTraversalEventGenerator.createPrunedEnterCellTraversalEvent(_spacetreeState, enterCellTraversalEvent)
    );

    if (_spacetreeState != SpacetreeState::EmptyRun and _spacetreeState != SpacetreeState::NewFromSplit and _spacetreeState != SpacetreeState::Joined) {
      receiveAndMergeUserData(
        fineGridStates[peano4::utils::dLinearised(k, 3)], observer, enterCellTraversalEvent, fineGridVertices
      );
    }

    observer.enterCell(
      _gridTraversalEventGenerator.createPrunedEnterCellTraversalEvent(_spacetreeState, enterCellTraversalEvent)
    );
  }

  _statistics.setMinH(tarch::la::min(_statistics.getMinH(), 1.0 / 3.0 * state.getH()));

  //
  // DFS
  //
  if (isSpacetreeNodeRefined(fineGridVertices)) {
    if (isSpacetreeNodeLocal(fineGridVertices, false, false)) {
      _statistics.setNumberOfLocalRefinedCells(_statistics.getNumberOfLocalRefinedCells() + 1);
      incrementNumberOfAdjacentRefinedLocalCells(fineGridVertices);
    } else {
      _statistics.setNumberOfRemoteRefinedCells(_statistics.getNumberOfRemoteRefinedCells() + 1);
    }
    descend(fineGridStates[peano4::utils::dLinearised(k, 3)], fineGridVertices, observer);
  } else {
    if (isSpacetreeNodeLocal(fineGridVertices, true, true)) {
      _statistics.setNumberOfLocalUnrefinedCells(_statistics.getNumberOfLocalUnrefinedCells() + 1);
    } else {
      _statistics.setNumberOfRemoteUnrefinedCells(_statistics.getNumberOfRemoteUnrefinedCells() + 1);
    }
  }

  //
  // Leave cell
  //
  if (skipFullyRemoteCell) {
#if PeanoDebug > 0
    // The decision above is based on the enter event. Ensure that the cell
    // does not start to move data on its way down.
    assertion2(
      GridTraversalEventGenerator::isFullyRemoteLeaveEvent(
        _gridTraversalEventGenerator.createLeaveCellTraversalEvent(
          vertices,
          fineGridVertices,
          fineGridStates[peano4::utils::dLinearised(k, 3)],
          _splitTriggered,
          _splitting,
          _joinTriggered,
          _joining,
          _hasSplit,
          k,
          _spacetreeState == SpacetreeState::Running
        )
      ),
      _id,
      enterCellTraversalEvent.toString()
    );
#endif
  } else {
    GridTraversalEvent leaveCellTraversalEvent = _gridTraversalEventGenerator.createLeaveCellTraversalEvent(
      vertices,
      fineGridVertices,
      fineGridStates[peano4::utils::dLinearised(k, 3)],
      _splitTriggered,
      _splitting,
      _joinTriggered,
      _joining,
      _hasSplit,
      k,
      _spacetreeState == SpacetreeState::Running
    );

    observer.leaveCell(
      _gridTraversalEventGenerator.createPrunedLeaveCellTraversalEvent(_spacetreeState, leaveCellTraversalEvent)
    );

    if (_spacetreeState != SpacetreeState::EmptyRun and _spacetreeState != SpacetreeState::Joined) {
      sendUserData(fineGridStates[peano4::utils::dLinearised(k, 3)], observer, leaveCellTraversalEvent, fineGridVertices);
    }

    observer.storeCell(
      _gridTraversalEventGenerator.createPrunedLeaveCellTraversalEvent(_spacetreeState, leaveCellTraversalEvent)
    );
  }

  splitOrJoinCellBottomUp(
    fineGridStates[peano4::utils::dLinearised(k, 3)],
    vertices,
    fineGridVertices
  );

  //
  // Store vertices
  //
  storeVertices(fineGridStates[peano4::utils::dLinearised(k, 3)], vertices, fineGridVertices, k, observer);
  endzfor

    logTraceOut("descend(...)");
}

void peano4::grid::Spacetree::receiveAndMergeUserData(
  const AutomatonState&     state,
  TraversalObserver&        observer,
  const GridTraversalEvent& enterCellTraversalEvent,
  GridVertex                fineGridVertices[TwoPowerD]
) {
  logTraceInWith3Arguments("receiveAndMergeUserData(...)", state.toString(), enterCellTraversalEvent.toString(), _id);

  assertion3(
    _spacetreeState != SpacetreeState::EmptyRun and _spacetreeState != SpacetreeState::NewFromSplit
      and _spacetreeState != SpacetreeState::Joined,
    state.toString(),
    peano4::grid::toString(_spacetreeState),
    _id
  );

  for (int i = 0; i < TwoPowerD; i++) {
    int inVertexStack              = enterCellTraversalEvent.getVertexDataFrom(i);
    int inVertexPositionWithinCell = enterCellTraversalEvent.getVertexDataTo(i);

    if (peano4::grid::PeanoCurve::isInOutStack(inVertexStack)) {
      assertion(inVertexStack != peano4::grid::TraversalObserver::CreateOrDestroyPersistentGridEntity);
      assertion(inVertexStack != peano4::grid::TraversalObserver::CreateOrDestroyHangingGridEntity);

      if (enterCellTraversalEvent.getIsVertexLocal(inVertexPositionWithinCell)) {
        std::set<int> neighbours = getNeighbourTrees(fineGridVertices[inVertexPositionWithinCell], true);
        for (auto p : neighbours) {
          logDebug(
            "receiveAndMergeUserData(...)",
            "receive neighbour data from neighbour "
              << p << " for vertex " << fineGridVertices[inVertexPositionWithinCell].toString()
          );
          const int fromStack = peano4::parallel::Node::getInputStackNumberForHorizontalDataExchange(p);
          observer.receiveAndMergeVertex(
            inVertexPositionWithinCell,
            fromStack, // Rank
            TraversalObserver::SendReceiveContext::BoundaryExchange,
            enterCellTraversalEvent
          );
        }

        std::set<peano4::parallel::Node::PeriodicBoundaryStackIdentifier>
          periodicBCOutputStacks = _id == 0
                                     ? peano4::parallel::Node::getInstance().getOutputStacksForPeriodicBoundaryExchange(
                                       fineGridVertices[inVertexPositionWithinCell].getAdjacentRanks()
                                     )
                                     : std::set<peano4::parallel::Node::PeriodicBoundaryStackIdentifier>();

        std::set<peano4::parallel::Node::PeriodicBoundaryStackIdentifier> periodicBCInputStacks;
        for (auto& p : periodicBCOutputStacks) {
          periodicBCInputStacks.insert(
            peano4::parallel::Node::getPeriodicBoundaryExchangeInputStackNumberForOutputStack(p)
          );
        }

        for (auto p : periodicBCInputStacks) {
          observer.receiveAndMergeVertex(
            inVertexPositionWithinCell,
            p.first, // Rank
            TraversalObserver::SendReceiveContext::PeriodicBoundaryDataSwap,
            enterCellTraversalEvent
          );
        }
      }
    }
  }

  for (int i = 0; i < 2 * Dimensions; i++) {
    int inFaceStack              = enterCellTraversalEvent.getFaceDataFrom(i);
    int inFacePositionWithinCell = enterCellTraversalEvent.getFaceDataTo(i);
    if (peano4::grid::PeanoCurve::isInOutStack(inFaceStack)) {
      assertion(inFaceStack != peano4::grid::TraversalObserver::CreateOrDestroyPersistentGridEntity);
      assertion(inFaceStack != peano4::grid::TraversalObserver::CreateOrDestroyHangingGridEntity);

      if (enterCellTraversalEvent.getIsFaceLocal(inFacePositionWithinCell)) {
        int neighbour = getNeighbourTrees(fineGridVertices, inFacePositionWithinCell, true);
        if (neighbour >= 0) {
          const int fromStack = peano4::parallel::Node::getInputStackNumberForHorizontalDataExchange(neighbour);
          observer.receiveAndMergeFace(
            inFacePositionWithinCell,
            fromStack,
            TraversalObserver::SendReceiveContext::BoundaryExchange,
            enterCellTraversalEvent
          );
        }

        if (isFaceAlongPeriodicBoundaryCondition(fineGridVertices, inFacePositionWithinCell, true)) {
          const int fromStack = peano4::parallel::Node::getPeriodicBoundaryExchangeInputStackNumberForOutputStack(
            peano4::parallel::Node::getOutputStackForPeriodicBoundaryExchange(inFacePositionWithinCell)
          );

          peano4::datamanagement::FaceMarker marker(enterCellTraversalEvent, inFacePositionWithinCell /*oppositeFace*/);
          logDebug(
            "receiveAndMergeUserData(...)",
            "will merge face from periodic BC stack #"
              << fromStack << " with local face. Cell marker=" << marker.toString()
              << ". in-face=" << inFacePositionWithinCell
          );

          observer.receiveAndMergeFace(
            inFacePositionWithinCell,
            fromStack,
            TraversalObserver::SendReceiveContext::PeriodicBoundaryDataSwap,
            enterCellTraversalEvent
          );
        }
      }
    }
  }

  logTraceOut("receiveAndMergeUserData(...)");
}

void peano4::grid::Spacetree::sendUserData(
  [[maybe_unused]] const AutomatonState&     state,
  [[maybe_unused]] TraversalObserver&        observer,
  [[maybe_unused]] const GridTraversalEvent& leaveCellTraversalEvent,
  [[maybe_unused]] GridVertex                fineGridVertices[TwoPowerD]
) {
  logTraceInWith3Arguments("sendUserData(...)", state.toString(), leaveCellTraversalEvent.toString(), _id);
  assertion4(
    _spacetreeState != SpacetreeState::EmptyRun and _spacetreeState != SpacetreeState::Joined,
    peano4::grid::toString(_spacetreeState),
    state.toString(),
    leaveCellTraversalEvent.toString(),
    _id
  );

  for (int i = 0; i < TwoPowerD; i++) {
    int outVertexStack              = leaveCellTraversalEvent.getVertexDataTo(i);
    int outVertexPositionWithinCell = leaveCellTraversalEvent.getVertexDataFrom(i);

    if (peano4::grid::PeanoCurve::isInOutStack(outVertexStack)) {
      assertion(outVertexStack != peano4::grid::TraversalObserver::CreateOrDestroyPersistentGridEntity);
      assertion(outVertexStack != peano4::grid::TraversalObserver::CreateOrDestroyHangingGridEntity);

      if (leaveCellTraversalEvent.getIsVertexLocal(outVertexPositionWithinCell)) {
        std::set<int> neighbours = getNeighbourTrees(fineGridVertices[outVertexPositionWithinCell], false);

        for (auto p : neighbours) {
          logDebug(
            "sendUserData(...)",
            "send local vertex data of "
              << fineGridVertices[outVertexPositionWithinCell].toString() << " from stack " << outVertexStack
              << " on tree " << _id << " to neighbour " << p << ". Position within cell=" << outVertexPositionWithinCell
          );
          const int toStack = peano4::parallel::Node::getOutputStackNumberForHorizontalDataExchange(p);
          observer.sendVertex(
            outVertexPositionWithinCell,
            toStack,
            TraversalObserver::SendReceiveContext::BoundaryExchange,
            leaveCellTraversalEvent
          );
        }

        std::set<peano4::parallel::Node::PeriodicBoundaryStackIdentifier>
          periodicBCStacks = _id == 0 ? peano4::parallel::Node::getInstance().getOutputStacksForPeriodicBoundaryExchange(
                               fineGridVertices[outVertexPositionWithinCell].getAdjacentRanks()
                             )
                                      : std::set<peano4::parallel::Node::PeriodicBoundaryStackIdentifier>();

        for (auto stackNo : periodicBCStacks) {
          logDebug(
            "sendUserData(...)",
            "vertex "
              << fineGridVertices[outVertexPositionWithinCell].toString() << " on tree " << _id << " goes to stack "
              << stackNo.first << " to realise periodic BC"
          );

          observer.sendVertex(
            outVertexPositionWithinCell,
            stackNo.first,
            TraversalObserver::SendReceiveContext::PeriodicBoundaryDataSwap,
            leaveCellTraversalEvent
          );
        }
      }

      for (auto p : _splitting) {
        if (tarch::la::contains(fineGridVertices[outVertexPositionWithinCell].getBackupOfAdjacentRanks(), p)) {
          logDebug(
            "sendUserData(...)",
            "stream local vertex data of "
              << fineGridVertices[outVertexPositionWithinCell].toString() << " from stack " << outVertexStack
              << " on tree " << _id << " to upcoming worker " << p << ". Position within cell="
              << outVertexPositionWithinCell << ". event=" << leaveCellTraversalEvent.toString()
          );
          const int toStack = peano4::parallel::Node::getOutputStackNumberForVerticalDataExchange(p);
          observer.sendVertex(
            outVertexPositionWithinCell,
            toStack,
            TraversalObserver::SendReceiveContext::ForkDomain,
            leaveCellTraversalEvent
          );
        } else {
          logDebug(
            "sendUserData(...)",
            "skip vertex data of " << fineGridVertices[outVertexPositionWithinCell].toString() << " on tree " << _id
          );
        }
      }
    }
  }

  for (int i = 0; i < 2 * Dimensions; i++) {
    int outFaceStack              = leaveCellTraversalEvent.getFaceDataTo(i);
    int outFacePositionWithinCell = leaveCellTraversalEvent.getFaceDataFrom(i);

    if (peano4::grid::PeanoCurve::isInOutStack(outFaceStack)) {
      assertion(outFaceStack != peano4::grid::TraversalObserver::CreateOrDestroyPersistentGridEntity);
      assertion(outFaceStack != peano4::grid::TraversalObserver::CreateOrDestroyHangingGridEntity);
      if (leaveCellTraversalEvent.getIsFaceLocal(outFacePositionWithinCell)) {
        int neighbour = getNeighbourTrees(fineGridVertices, outFacePositionWithinCell, false);
        if (neighbour >= 0) {
          logDebug(
            "sendUserData(...)",
            "send local face from stack "
              << outFaceStack << " of tree " << _id << " to neighbour " << neighbour
              << ". Position within cell=" << outFacePositionWithinCell
          );

          const int toStack = peano4::parallel::Node::getOutputStackNumberForHorizontalDataExchange(neighbour);
          observer.sendFace(
            outFacePositionWithinCell,
            toStack,
            TraversalObserver::SendReceiveContext::BoundaryExchange,
            leaveCellTraversalEvent
          );
        }

        if (isFaceAlongPeriodicBoundaryCondition(fineGridVertices, outFacePositionWithinCell, false)) {
          const int toStack = peano4::parallel::Node::getOutputStackForPeriodicBoundaryExchange(
            outFacePositionWithinCell
          );

          logDebug(
            "sendUserData(...)",
            "send local face from stack " << outFaceStack << " of tree " << _id << " to periodic BC stack #" << toStack
          );

          observer.sendFace(
            outFacePositionWithinCell,
            toStack,
            TraversalObserver::SendReceiveContext::PeriodicBoundaryDataSwap,
            leaveCellTraversalEvent
          );
        }
      }

      for (auto p : _splitting) {
        if (tarch::la::contains(
              _gridTraversalEventGenerator.getAdjacentRanksOfFace(fineGridVertices, outFacePositionWithinCell, false), p
            )) {
          logDebug(
            "sendUserData(...)",
            "stream local face from stack "
              << outFaceStack << " of tree " << _id << " to new worker " << p
              << ". Position within cell=" << outFacePositionWithinCell
          );

          const int toStack = peano4::parallel::Node::getOutputStackNumberForVerticalDataExchange(p);
          observer.sendFace(
            outFacePositionWithinCell,
            toStack,
            TraversalObserver::SendReceiveContext::ForkDomain,
            leaveCellTraversalEvent
          );
        }
      }
    }
  }

  [[maybe_unused]] int outCellStack = leaveCellTraversalEvent.getCellData();
  for (auto p : _splitting) {
    if (_gridTraversalEventGenerator.getTreeOwningSpacetreeNode(fineGridVertices, _splitTriggered, _splitting, _joinTriggered, _joining) == p) {
      logDebug(
        "sendUserData(...)",
        "stream local cell of tree "
          << _id << " to new worker " << p << ". Left bottom vertex=" << fineGridVertices[0].toString()
      );

      const int toStack = peano4::parallel::Node::getOutputStackNumberForVerticalDataExchange(p);
      observer.sendCell(toStack, TraversalObserver::SendReceiveContext::ForkDomain, leaveCellTraversalEvent);
    }
  }
  logTraceOutWith3Arguments("sendUserData(...)", state.toString(), leaveCellTraversalEvent.toString(), _id);
}

bool peano4::grid::Spacetree::isCellSplitCandidate(
  GridVertex coarseGridVertices[TwoPowerD], GridVertex fineGridVertices[TwoPowerD]
) const {
  bool isOneVertexAdjacentToPeriodicBC  = false;
  bool isOneVertexParentOfForkedTree    = false;
  dfor2(k)
    isOneVertexAdjacentToPeriodicBC  |= tarch::la::contains(
      fineGridVertices[kScalar].getAdjacentRanks(), RankOfPeriodicBoundaryCondition
    );
    isOneVertexParentOfForkedTree    |= fineGridVertices[kScalar].getHasBeenParentOfSubtreeVertexInPreviousTreeSweep();
  enddforx

  bool result = isSpacetreeNodeLocal(fineGridVertices, false, false)
    and isSpacetreeNodeLocal(coarseGridVertices, false, false) and areAllVerticesNonHanging(fineGridVertices)
    and not isOneVertexAdjacentToPeriodicBC and (not isOneVertexParentOfForkedTree);

  return result;
}

void peano4::grid::Spacetree::splitOrJoinCellBottomUp(
  const AutomatonState& fineGridState,
  GridVertex            coarseGridVertices[TwoPowerD],
  GridVertex            fineGridVertices[TwoPowerD]
) {
  [[maybe_unused]] constexpr int NoSplit = -1;

  if (not _splitTriggered.empty() and _splitTriggered.begin()->second.mode == peano4::SplitInstruction::Mode::BottomUp) {
    const bool isSplitCandidate = isCellSplitCandidate(coarseGridVertices, fineGridVertices);
    const bool isRefined        = isSpacetreeNodeRefined(fineGridVertices);

    logDebug(
      "splitOrJoinCellBottomUp(...)",
      "checked cell for bottom-up splits (first target tree=" << _splitTriggered.begin()->first
        << "). is-refined=" << isRefined << ", is-split-candidate=" << isSplitCandidate
        << " / " << fineGridVertices[0].toString()
    );

    if (isSplitCandidate and isRefined) {
      int reducedMarker = _splittedCells.back();
      for (int i = 0; i < ThreePowerD; i++) {
        int topMarker = _splittedCells.back();
        _splittedCells.pop_back();
        if (topMarker != reducedMarker) {
          reducedMarker = NoSplit;
        }
      }

      if (reducedMarker >= 0) {
        updateVertexRanksWithinCell(fineGridVertices, reducedMarker);
      }

      _splittedCells.push_back(reducedMarker);
    } else if (not isSplitCandidate and isRefined) {
      for (int i = 0; i < ThreePowerD; i++) {
        _splittedCells.pop_back();
      }
      _splittedCells.push_back(NoSplit);
    } else if (isSplitCandidate and not isRefined) {
      int targetSpacetreeId = getSplittingTree(fineGridState, false);
      if (targetSpacetreeId >= 0) {
        updateVertexRanksWithinCell(fineGridVertices, targetSpacetreeId);
        updateSplittingCounter(targetSpacetreeId);
      }
      _splittedCells.push_back(targetSpacetreeId);
    } else if (not isSplitCandidate and not isRefined) {
      _splittedCells.push_back(NoSplit);
    } else {
      assertionMsg(false, "should not be entered as all combination are covered already");
    }
  }
  else if (
    not _splitTriggered.empty()
    and
    _splitTriggered.begin()->second.mode == peano4::SplitInstruction::Mode::AggressiveTopDown
    and
    not _splittedCells.empty()
  ) {
    int targetSpacetreeId = _splittedCells.back();
    _splittedCells.pop_back();

    logDebug(
      "splitOrJoinCellBottomUp(...)",
      "checked cell for top-down splits (first split " << _splitTriggered.begin()->first << ")"
    );
    assertion(isSpacetreeNodeLocal(fineGridVertices, false, false));
    assertion(isSpacetreeNodeLocal(coarseGridVertices, false, false));
    updateVertexRanksWithinCell(fineGridVertices, targetSpacetreeId);
  }
}

void peano4::grid::Spacetree::splitCellTopDown(
  const AutomatonState& fineGridState,
  GridVertex            coarseGridVertices[TwoPowerD],
  GridVertex            fineGridVertices[TwoPowerD]
) {
  [[maybe_unused]] constexpr int NoSplit = -1;

  if (not _splitTriggered.empty() and _splitTriggered.begin()->second.mode == peano4::SplitInstruction::Mode::AggressiveTopDown) {
    const bool isParentSplit     = not _splittedCells.empty();
    const bool isRefined         = isSpacetreeNodeRefined(fineGridVertices);
    const int  targetSpacetreeId = getSplittingTree(fineGridState, isRefined);
    const bool isSplitCandidate = targetSpacetreeId >= 0 and isCellSplitCandidate(coarseGridVertices, fineGridVertices);

    if (isParentSplit and isRefined) {
      assertion(isSpacetreeNodeLocal(fineGridVertices, false, false));
      assertion(isSpacetreeNodeLocal(coarseGridVertices, false, false));
      int parentId = _splittedCells.back();
      _splittedCells.push_back(parentId);
    } else if (isParentSplit and not isRefined) {
      assertion(isSpacetreeNodeLocal(fineGridVertices, false, false));
      assertion(isSpacetreeNodeLocal(coarseGridVertices, false, false));
      int parentId = _splittedCells.back();
      // The cell goes where its parent goes. With ranges, this does not have to
      // be the tree which getSplittingTree() picks for the cell
      updateSplittingCounter(
        getSplitInstruction(parentId).range.has_value()
          ? parentId
          : targetSpacetreeId
      );
      _splittedCells.push_back(parentId);
    } else if (not isParentSplit and isSplitCandidate and isRefined) {
      assertion(isSpacetreeNodeLocal(fineGridVertices, false, false));
      assertion(isSpacetreeNodeLocal(coarseGridVertices, false, false));
      logDebug(
        "splitCellTopDown(...)",
        "refined cell at "
          << fineGridVertices[0].toString() << " should go with all children to tree " << targetSpacetreeId
      );
      _splittedCells.push_back(targetSpacetreeId);
    } else if (not isParentSplit and isSplitCandidate and not isRefined) {
      updateSplittingCounter(targetSpacetreeId);
      assertion(isSpacetreeNodeLocal(fineGridVertices, false, false));
      assertion(isSpacetreeNodeLocal(coarseGridVertices, false, false));
      _splittedCells.push_back(targetSpacetreeId);
    }
    logDebug("splitOrJoinCellBottomUp(...)", "#splitted-cells=" << _splittedCells.size());
  }
}

void peano4::grid::Spacetree::mergeCellFromWorkerWithMasterThroughoutJoin(
  GridVertex coarseGridVertices[TwoPowerD], GridVertex fineGridVertices[TwoPowerD]
) {
  for (auto worker : _joining) {
    if (isSpacetreeNodeLocal(coarseGridVertices, false, false) and _gridTraversalEventGenerator.getTreeOwningSpacetreeNode(fineGridVertices, _splitTriggered, _splitting, _joinTriggered, _joining) == worker) {
      logDebug(
        "mergeCellFromWorkerWithMasterThroughoutJoin(...)",
        "cell from worker " << worker << " is merged into master " << _id
      );
      updateVertexRanksWithinCell(fineGridVertices, _id);
    } else {
      for (int i = 0; i < TwoPowerD; i++) {
        logDebug("mergeCellFromWorkerWithMasterThroughoutJoin(...)", "- " << coarseGridVertices[i].toString());
      }
      for (int i = 0; i < TwoPowerD; i++) {
        logDebug("mergeCellFromWorkerWithMasterThroughoutJoin(...)", "- " << fineGridVertices[i].toString());
      }
    }
  }
}

void peano4::grid::Spacetree::updateSplittingCounter(int treeId) {
  for (auto& p : _splitTriggered) {
    if (p.first == treeId) {
      p.second.numberOfFineGridCells = std::max(p.second.numberOfFineGridCells - 1, 0);
      break;
    }
  }
}

int peano4::grid::Spacetree::getSplittingTree(
  const AutomatonState& cell,
  bool                  isRefined
) const {
  for (const auto& p : _splitTriggered) {
    if (p.second.numberOfFineGridCells > 0 and p.second.range.has_value()
        and isCellWithinRange(_root, cell, *p.second.range, isRefined)) {
      return p.first;
    }
  }
  for (const auto& p : _splitTriggered) {
    if (p.second.numberOfFineGridCells > 0 and not p.second.range.has_value()) {
      return p.first;
    }
  }
  return -1;
}

const peano4::SplitInstruction& peano4::grid::Spacetree::getSplitInstruction(
  int treeId
) const {
  return _splitTriggered.at(treeId);
}

int peano4::grid::Spacetree::compareAlongCurve(
  const AutomatonState&                        root,
  const tarch::la::Vector<Dimensions, double>& cellCentre,
  const tarch::la::Vector<Dimensions, double>& point,
  double                                       resolution
) {
  AutomatonState state = root;

  while (state.getH()(0) > resolution * (1.0 + 1e-10)) {
    tarch::la::Vector<Dimensions, int> cellChild;
    tarch::la::Vector<Dimensions, int> pointChild;
    for (int d = 0; d < Dimensions; d++) {
      const double childWidth = state.getH()(d) / 3.0;
      cellChild(d)            = std::clamp(
        static_cast<int>(
          std::floor((cellCentre(d) - state.getX()(d)) / childWidth)
        ),
        0,
        2
      );
      pointChild(d) = std::clamp(
        static_cast<int>(std::floor((point(d) - state.getX()(d)) / childWidth)),
        0,
        2
      );
    }

    AutomatonState fineGridStates[ThreePowerD];
    refineState(state, fineGridStates);

    const int cellIndex  = peano4::utils::dLinearised(cellChild, 3);
    const int pointIndex = peano4::utils::dLinearised(pointChild, 3);
    if (cellIndex != pointIndex) {
      peano4::utils::LoopDirection loopDirection = PeanoCurve::getLoopDirection(
        state
      );
      // clang-format off
      int result = 0;
      zfor3(k, loopDirection)
        const int childIndex = peano4::utils::dLinearised(k, 3);
        if (result == 0 and childIndex == cellIndex) {
          result = -1;
        }
        if (result == 0 and childIndex == pointIndex) {
          result = 1;
        }
      endzfor
      return result;
      // clang-format on
    }

    state = fineGridStates[cellIndex];
  }

  return 0;
}

bool peano4::grid::Spacetree::isCellWithinRange(
  const AutomatonState&                      root,
  const AutomatonState&                      cell,
  const peano4::SplitInstruction::CellRange& range,
  bool                                       isRefined
) {
  const tarch::la::Vector<Dimensions, double>
               cellCentre = cell.getX() + 0.5 * cell.getH();
  const double resolution = std::max(cell.getH()(0), range.cellWidth);

  const int comparedToFirst = compareAlongCurve(
    root,
    cellCentre,
    range.firstCell,
    resolution
  );
  const int comparedToLast = compareAlongCurve(
    root,
    cellCentre,
    range.lastCell,
    resolution
  );

  // Both -1 or both 1 means that the cell is on one side of the whole range.
  // Which side depends on the traversal direction, i.e. we must not care
  if (comparedToFirst * comparedToLast > 0) {
    return false;
  }

  const bool isCoarserThanRangeCells = range.cellWidth > 0.0
                                       and cell.getH()(0
                                           ) > range.cellWidth * (1.0 + 1e-10);
  const bool containsAnEnd = comparedToFirst == 0 or comparedToLast == 0;
  return not(isRefined and isCoarserThanRangeCells and containsAnEnd);
}

peano4::grid::GridStatistics peano4::grid::Spacetree::getGridStatistics() const { return _statistics; }

void peano4::grid::Spacetree::markVerticesAroundForkedCell(
  GridVertex coarseGridVertices[TwoPowerD], GridVertex fineGridVertices[TwoPowerD]
) const {
  dfor2(k) assertion1(
    coarseGridVertices[kScalar].getState() != GridVertex::State::HangingVertex, coarseGridVertices[kScalar].toString()
  );
  coarseGridVertices[kScalar].setIsAntecessorOfRefinedVertexInCurrentTreeSweep(true);
  coarseGridVertices[kScalar].setIsParentOfSubtreeVertexInCurrentTreeSweep(true);
  fineGridVertices[kScalar].setIsParentOfSubtreeVertexInCurrentTreeSweep(true);
  enddforx
}

void peano4::grid::Spacetree::split(int newSpacetreeId, const SplitInstruction& instruction) {
  assertion3(
    instruction.numberOfFineGridCells == std::numeric_limits<int>::max() or maySplit(),
    newSpacetreeId,
    instruction,
    toString()
  );
  assertion3(
    instruction.numberOfFineGridCells != std::numeric_limits<int>::max(), newSpacetreeId, instruction, toString()
  );
  assertion3(instruction.numberOfFineGridCells >= 1, newSpacetreeId, instruction, toString());

  _splitTriggered.insert(std::pair<int, SplitInstruction>(newSpacetreeId, instruction));

  auto firstMode = _splitTriggered.begin()->second.mode;
  for (auto& p : _splitTriggered) {
    if (p.second.mode != firstMode) {
      logWarning(
        "split(...)",
        "split of tree "
          << p.first << " is of type " << p.second.mode << " while other splits have mode " << firstMode
          << ". Switch all splits to " << firstMode
      );
      p.second.mode = firstMode;
    }
  }
}

std::string peano4::grid::Spacetree::toString() const {
  std::ostringstream msg;
  msg << "(id=" << _id << ",master=" << _masterId << ",state=" << peano4::grid::toString(_spacetreeState)
      << ",statistics=" << _statistics.toString();
  if (_joinTriggered.empty()) {
    msg << ",no-join-triggered-with-any-tree";
  } else {
    msg << ",join-triggered={";
    for (const auto& p : _joinTriggered) {
      msg << "(" << p << ")";
    }
    msg << "}";
  }
  if (_joining.empty()) {
    msg << ",not-joining";
  } else {
    msg << ",joining={";
    for (const auto& p : _joining) {
      msg << "(" << p << ")";
    }
    msg << "}";
  }
  /*
    if (_hasJoined.empty()) {
      msg << ",noone-has-joined-recently";
    }
    else {
      msg << ",has-joined-recently={";
      for (const auto& p: _hasJoined) {
        msg << "(" << p << ")";
      }
      msg << "}";
    }
  */
  if (_splitTriggered.empty()) {
    msg << ",no-split-triggered";
  } else {
    msg << ",split-triggered={";
    for (const auto& p : _splitTriggered) {
      msg << "(" << p.first << "," << p.second << ")";
    }
    msg << "}";
  }
  if (_splitting.empty()) {
    msg << ",not-splitting";
  } else {
    msg << ",splitting={";
    for (const auto& p : _splitting) {
      msg << "(" << p << ")";
    }
    msg << "}";
  }
  msg << ",stacks:" << _vertexStack.toString() << ")";
  return msg.str();
}

bool peano4::grid::Spacetree::maySplit() const {
  return _spacetreeState == SpacetreeState::Running and _joinTriggered.empty() and _joining.empty()
         and _splitting.empty() and _statistics.getNumberOfLocalUnrefinedCells() > 0
         and (_splitTriggered.empty() or _splitTriggered.begin()->second.numberOfFineGridCells < std::numeric_limits<int>::max());
}

bool peano4::grid::Spacetree::mayJoinWithWorker() const {
  return _spacetreeState == SpacetreeState::Running
     and _splitTriggered.empty() and _joining.empty()
     and _splitting.empty() and _joinTriggered.empty();
}

bool peano4::grid::Spacetree::mayJoinWithMaster() const {
  return _spacetreeState == SpacetreeState::Running and _masterId >= 0
     and isGridStationary(_statistics)
     and _splitTriggered.empty() and _splitting.empty() and _joinTriggered.empty() and _joining.empty()
     and _statistics.getNumberOfLocalRefinedCells() == 0;
}

void peano4::grid::Spacetree::joinWithMaster() {
  assertion1(mayJoinWithMaster(), _id);
  _spacetreeState = SpacetreeState::JoinTriggered;
  assertion(_splitTriggered.empty());
  assertion(_splitting.empty());
  assertion(_splittedCells.empty());
  assertion(_joining.empty());
}

void peano4::grid::Spacetree::joinWithWorker(int id) {
  logInfo("joinWithWorker(int)", "merge tree " << id << " into tree " << _id);
  assertion2(_joinTriggered.count(id) == 0, id, _id);
  _joinTriggered.insert(id);
  assertion2(_splitTriggered.empty(), id, toString());
  assertion2(_splitting.empty(), id, toString());
}

bool peano4::grid::Spacetree::isInvolvedInJoinOrFork() const {
  return not _joinTriggered.empty() or not _joining.empty() or not _splitTriggered.empty() or not _splitting.empty();
}
