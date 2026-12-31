#include "GridControlEventTest.h"

#include "../grid.h"
#include "../AutomatonState.h"
#include "../GridControlEvent.h"
#include "peano4/utils/Loop.h"

#include <algorithm>

tarch::logging::Log peano4::grid::tests::GridControlEventTest::_log("peano4::grid::tests::GridControlEventTest");

#ifdef UseTestSpecificCompilerSettings
#pragma optimize("", off)
#endif

peano4::grid::tests::GridControlEventTest::GridControlEventTest():
  TestCase("peano4::grid::tests::GridControlEventTest") {}

void peano4::grid::tests::GridControlEventTest::testMerge1() {
#if Dimensions == 2
  std::vector<GridControlEvent> events;

  events.push_back(GridControlEvent(
    GridControlEvent::RefinementControl::Refine, {-0.0333333, -0.0333333}, {0.4, 0.4}, {0.111111, 0.111111}
  , {0.111111, 0.111111}));
  events.push_back(
    GridControlEvent(GridControlEvent::RefinementControl::Refine, {-0.0333333, 0.3}, {0.4, 0.4}, {0.111111, 0.111111}, {0.111111, 0.111111})
  );
  events.push_back(GridControlEvent(
    GridControlEvent::RefinementControl::Refine, {-0.0333333, 0.633333}, {0.4, 0.4}, {0.111111, 0.111111}
  , {0.111111, 0.111111}));
  events.push_back(
    GridControlEvent(GridControlEvent::RefinementControl::Refine, {0.3, -0.0333333}, {0.4, 0.4}, {0.111111, 0.111111}, {0.111111, 0.111111})
  );
  events.push_back(GridControlEvent(
    GridControlEvent::RefinementControl::Refine, {0.633333, -0.0333333}, {0.4, 0.4}, {0.111111, 0.111111}
  , {0.111111, 0.111111}));
  events.push_back(
    GridControlEvent(GridControlEvent::RefinementControl::Refine, {0.633333, 0.3}, {0.4, 0.4}, {0.111111, 0.111111}, {0.111111, 0.111111})
  );
  events.push_back(
    GridControlEvent(GridControlEvent::RefinementControl::Refine, {0.3, 0.3}, {0.4, 0.4}, {0.111111, 0.111111}, {0.111111, 0.111111})
  );
  events.push_back(
    GridControlEvent(GridControlEvent::RefinementControl::Refine, {0.3, 0.633333}, {0.4, 0.4}, {0.111111, 0.111111}, {0.111111, 0.111111})
  );
  events.push_back(GridControlEvent(
    GridControlEvent::RefinementControl::Refine, {0.633333, 0.633333}, {0.4, 0.4}, {0.111111, 0.111111}
  , {0.111111, 0.111111}));

  const double tolerance = 0.1;
  events                 = peano4::grid::merge(events, tolerance);

  validateEquals(events.size(), 1);
  validateWithParams1(tarch::la::equals(events[0].getOffset(), -0.0333333, 0.001), events[0].toString());
  validateWithParams1(tarch::la::equals(events[0].getWidth(), 1.06667, 0.001), events[0].toString());

#endif
}

void peano4::grid::tests::GridControlEventTest::testMerge2() {
#if Dimensions == 2
  const double tolerance = 0.1;

  GridControlEvent event0(
    GridControlEvent::RefinementControl::Refine, {0.316667, 0.316667}, {0.366667, 0.366667}, {0.111111, 0.111111}
  , {0.111111, 0.111111});
  GridControlEvent event1(
    GridControlEvent::RefinementControl::Refine, {0.65, 0.316667}, {0.366667, 0.366667}, {0.111111, 0.111111}
  , {0.111111, 0.111111});
  GridControlEvent event2(
    GridControlEvent::RefinementControl::Refine, {0.65, -0.0166667}, {0.366667, 0.366667}, {0.111111, 0.111111}
  , {0.111111, 0.111111});
  GridControlEvent event3(
    GridControlEvent::RefinementControl::Refine, {0.316667, -0.0166667}, {0.366667, 0.366667}, {0.111111, 0.111111}
  , {0.111111, 0.111111});
  GridControlEvent event4(
    GridControlEvent::RefinementControl::Refine, {-0.0166667, -0.0166667}, {0.366667, 0.366667}, {0.111111, 0.111111}
  , {0.111111, 0.111111});

  validateWithParams2(
    peano4::grid::internal::twoEventsAreAdjacent(event0, event1, tolerance), event0.toString(), event1.toString()
  );
  validateWithParams2(
    peano4::grid::internal::twoEventsAreAdjacent(event1, event2, tolerance), event1.toString(), event2.toString()
  );
  validateWithParams2(
    not peano4::grid::internal::twoEventsAreAdjacent(event0, event2, tolerance), event0.toString(), event2.toString()
  );

  std::vector<GridControlEvent> events;
  events.push_back(event0);
  events.push_back(event1);
  events.push_back(event2);
  events.push_back(event3);
  events.push_back(event4);

  events = peano4::grid::merge(events, 0.1);

  validate(events.size() > 1);
#endif
}

void peano4::grid::tests::GridControlEventTest::testMerge3() {
#if Dimensions == 2
  std::vector<GridControlEvent> events;

  events.push_back(GridControlEvent(
    GridControlEvent::RefinementControl::Refine, {0.65, 0.65}, {0.366667, 0.366667}, {0.111111, 0.111111}
  , {0.111111, 0.111111}));
  events.push_back(GridControlEvent(
    GridControlEvent::RefinementControl::Refine, {0.883333, 0.883333}, {0.122222, 0.122222}, {0.037037, 0.037037}
  , {0.037037, 0.037037}));

  events = peano4::grid::merge(events, 0.4);

  validateEquals(events.size(), 2);
#endif
}

// Der erste Fehler ist, dass der Merge in 3d net geht
// Der zweite Fehler ist, dass offensichtlich Merge Events nicht ausgetauscht werden oder nicht lange genug ueberleben

void peano4::grid::tests::GridControlEventTest::testSortWithinMerge() {
#if Dimensions == 3
  std::list<GridControlEvent> events;

  events.push_back(GridControlEvent(
    GridControlEvent::RefinementControl::Refine,
    {-0.0611111, 0.05, 0.272222},
    {0.122222, 0.122222, 0.122222},
    {0.037037, 0.037037, 0.037037}
  , {0.037037, 0.037037, 0.037037}));
  events.push_back(GridControlEvent(
    GridControlEvent::RefinementControl::Refine,
    {-0.172222, -0.0611111, 0.272222},
    {0.122222, 0.233333, 0.122222},
    {0.037037, 0.037037, 0.037037}
  , {0.037037, 0.037037, 0.037037}));
  events.push_back(GridControlEvent(
    GridControlEvent::RefinementControl::Refine,
    {-0.172222, -0.0611111, 0.383333},
    {0.122222, 0.455556, 0.122222},
    {0.037037, 0.037037, 0.037037}
  , {0.037037, 0.037037, 0.037037}));
  events.push_back(GridControlEvent(
    GridControlEvent::RefinementControl::Refine,
    {-0.172222, 0.161111, 0.272222},
    {0.233333, 0.233333, 0.122222},
    {0.037037, 0.037037, 0.037037}
  , {0.037037, 0.037037, 0.037037}));
  events.push_back(GridControlEvent(
    GridControlEvent::RefinementControl::Refine,
    {-0.505556, 0.383333, 0.383333},
    {0.455556, 0.122222, 0.122222},
    {0.037037, 0.037037, 0.037037}
  , {0.037037, 0.037037, 0.037037}));
  events.push_back(GridControlEvent(
    GridControlEvent::RefinementControl::Refine,
    {-0.0611111, 0.05, 0.383333},
    {0.122222, 0.455556, 0.122222},
    {0.037037, 0.037037, 0.037037}
  , {0.037037, 0.037037, 0.037037}));
  events.push_back(GridControlEvent(
    GridControlEvent::RefinementControl::Refine,
    {-0.505556, 0.383333, 0.272222},
    {0.566667, 0.122222, 0.122222},
    {0.037037, 0.037037, 0.037037}
  , {0.037037, 0.037037, 0.037037}));
  events.push_back(GridControlEvent(
    GridControlEvent::RefinementControl::Refine,
    {-0.0611111, -0.0611111, 0.272222},
    {0.566667, 0.122222, 0.233333},
    {0.037037, 0.037037, 0.037037}
  , {0.037037, 0.037037, 0.037037}));
  events.push_back(GridControlEvent(
    GridControlEvent::RefinementControl::Refine,
    {-0.505556, -0.0611111, 0.272222},
    {0.344444, 0.455556, 0.233333},
    {0.037037, 0.037037, 0.037037}
  , {0.037037, 0.037037, 0.037037}));
  events.push_back(GridControlEvent(
    GridControlEvent::RefinementControl::Refine,
    {0.272222, -0.505556, 0.272222},
    {0.233333, 0.455556, 0.233333},
    {0.037037, 0.037037, 0.037037}
  , {0.037037, 0.037037, 0.037037}));

  peano4::grid::internal::sort(events);

  validateEqualsWithParams1(events.size(), 10, peano4::grid::toString(events));

  std::list<GridControlEvent>::const_iterator p = events.begin();
  validateNumericalEqualsWithParams1(p->getOffset(0), -0.505556, peano4::grid::toString(events));
  p++;
  validateNumericalEqualsWithParams1(p->getOffset(0), -0.505556, peano4::grid::toString(events));
#endif
}

void peano4::grid::tests::GridControlEventTest::testMergeDoesNotFillGaps() {
#if Dimensions == 2
  std::vector<GridControlEvent> events;
  // Events of 3.03 blocks around the blocks which are at least three blocks
  // away from the centre block (0,0), i.e. no event touches the centre block
  // or its direct neighbours
  for (int i = -5; i <= 5; i++) {
    for (int j = -5; j <= 5; j++) {
      if (std::max(std::abs(i), std::abs(j)) >= 3) {
        events.push_back(GridControlEvent(
          GridControlEvent::RefinementControl::Erase, {i - 1.515, j - 1.515}, {3.03, 3.03}, {1.1, 1.1}
        , {1.1, 1.1}));
      }
    }
  }
  const std::vector<GridControlEvent> merged = peano4::grid::merge(events, 0.1);

  auto contains = [](const GridControlEvent& event, double x, double y) -> bool {
    return x >= event.getOffset(0) - 1e-8 and x <= event.getOffset(0) + event.getWidth(0) + 1e-8
           and y >= event.getOffset(1) - 1e-8 and y <= event.getOffset(1) + event.getWidth(1) + 1e-8;
  };
  // Sample points which are not covered by any event have to stay uncovered,
  // and covered ones have to stay covered
  for (double x = -6.4; x < 6.5; x += 0.1) {
    for (double y = -6.4; y < 6.5; y += 0.1) {
      bool coveredBefore = false;
      bool coveredAfter  = false;
      for (const auto& event : events) {
        coveredBefore |= contains(event, x, y);
      }
      for (const auto& event : merged) {
        coveredAfter |= contains(event, x, y);
      }
      validateWithParams2(coveredBefore == coveredAfter, x, y);
    }
  }
  validate(merged.size() < events.size());
#endif
}

void peano4::grid::tests::GridControlEventTest::testPostprocessMergedRefinementBoxes() {
  // Domain [-3,6]^d with cells of size 1/3, so the cell boundaries are subject
  // to round-off
  const double                                h = 1.0 / 3.0;
  const tarch::la::Vector<Dimensions, double> domainOffset(-3.0);
  const tarch::la::Vector<Dimensions, double> domainWidth(9.0);
  const tarch::la::Vector<Dimensions, double> cellSize(h);
  const tarch::la::Vector<Dimensions, double> targetH(h / 3.0 * 1.01);

  auto cellEvent = [&](const tarch::la::Vector<Dimensions, int>& index) -> GridControlEvent {
    tarch::la::Vector<Dimensions, double> offset;
    for (int d = 0; d < Dimensions; d++) {
      offset(d) = domainOffset(d) + index(d) * h;
    }
    return GridControlEvent(GridControlEvent::RefinementControl::Refine, offset, cellSize, targetH, cellSize);
  };

  std::vector<GridControlEvent> events;
  // Block of 2^d cells starting at cell (9,9,...), i.e. at the origin: merged
  // into one box which spans two cells along each axis, so it is shrunk
  dfor2(k) events.push_back(cellEvent(tarch::la::Vector<Dimensions, int>(9) + k));
  enddforx
  // Slab of two cells along x at (12,9,...) and (13,9,...), i.e. [1,1+2h]x[0,h]^(d-1):
  // kept as it is, as it is one cell thick along the other axes
  for (int i = 12; i <= 13; i++) {
    tarch::la::Vector<Dimensions, int> index(9);
    index(0) = i;
    events.push_back(cellEvent(index));
  }
  // Isolated cell at (15,15,...), i.e. [2,2+h]^d: expanded
  events.push_back(cellEvent(tarch::la::Vector<Dimensions, int>(15)));
  // Isolated cell at the domain boundary: expanded
  events.push_back(cellEvent(tarch::la::Vector<Dimensions, int>(0)));
  // Erase event far away: unaltered
  events.push_back(GridControlEvent(
    GridControlEvent::RefinementControl::Erase,
    tarch::la::Vector<Dimensions, double>(4.0),
    tarch::la::Vector<Dimensions, double>(1.0),
    tarch::la::Vector<Dimensions, double>(1.1),
    cellSize
  ));

  const std::vector<GridControlEvent> merged = peano4::grid::merge(events);
  validateEqualsWithParams1(merged.size(), 5, peano4::grid::toString(merged));
  const std::vector<GridControlEvent> postprocessed = peano4::grid::postprocessMergedRefinementBoxes(
    merged, domainOffset, domainWidth
  );
  validateEqualsWithParams1(postprocessed.size(), 5, peano4::grid::toString(postprocessed));

  int checked = 0;
  for (const auto& event : postprocessed) {
    if (event.getRefinementControl() == GridControlEvent::RefinementControl::Erase) {
      validateWithParams1(tarch::la::equals(event.getOffset(), 4.0), event.toString());
      validateWithParams1(tarch::la::equals(event.getWidth(), 1.0), event.toString());
      checked++;
    } else if (event.getOffset(0) > -0.5 and event.getOffset(0) < 0.5) {
      // Block: unscaled union [0,2h]^d, each face moves inwards by 1% of h
      for (int d = 0; d < Dimensions; d++) {
        validateNumericalEqualsWithParams1(event.getOffset(d), 0.01 * h, event.toString());
        validateNumericalEqualsWithParams1(event.getWidth(d), 2.0 * h - 0.02 * h, event.toString());
      }
      checked++;
    } else if (event.getOffset(0) > 0.5 and event.getOffset(0) < 1.5) {
      // Slab: unscaled union [1,1+2h]x[0,h]^(d-1), kept
      validateNumericalEqualsWithParams1(event.getOffset(0), 1.0, event.toString());
      validateNumericalEqualsWithParams1(event.getWidth(0), 2.0 * h, event.toString());
      for (int d = 1; d < Dimensions; d++) {
        validateNumericalEqualsWithParams1(event.getOffset(d), 0.0, event.toString());
        validateNumericalEqualsWithParams1(event.getWidth(d), h, event.toString());
      }
      checked++;
    } else if (event.getOffset(0) > 1.5) {
      // Isolated interior cell [2,2+h]^d grows by 10% of h
      for (int d = 0; d < Dimensions; d++) {
        validateNumericalEqualsWithParams1(event.getOffset(d), 2.0 - 0.05 * h, event.toString());
        validateNumericalEqualsWithParams1(event.getWidth(d), 1.1 * h, event.toString());
      }
      checked++;
    } else {
      // Boundary cell [-3,-3+h]^d grows by 10% of h
      for (int d = 0; d < Dimensions; d++) {
        validateNumericalEqualsWithParams1(event.getOffset(d), -3.0 - 0.05 * h, event.toString());
        validateNumericalEqualsWithParams1(event.getWidth(d), 1.1 * h, event.toString());
      }
      checked++;
    }
  }
  validateEquals(checked, 5);
}

void peano4::grid::tests::GridControlEventTest::testRefinedCellsOfRequests() {
  // Cells of size 1/3 within [-3,6]^d, so the cell boundaries are subject to
  // round-off
  const int                                   N = 9;
  const double                                h = 1.0 / 3.0;
  const tarch::la::Vector<Dimensions, double> cellSize(h);
  const tarch::la::Vector<Dimensions, double> targetH(h / 3.0 * 1.01);

  // A block of 2^d cells and an isolated cell
  std::vector<tarch::la::Vector<Dimensions, int>> requestingCells;
  dfor2(k) requestingCells.push_back(tarch::la::Vector<Dimensions, int>(1) + k);
  enddforx requestingCells.push_back(tarch::la::Vector<Dimensions, int>(6));

  std::vector<GridControlEvent> events;
  for (const auto& cell : requestingCells) {
    tarch::la::Vector<Dimensions, double> offset;
    for (int d = 0; d < Dimensions; d++) {
      offset(d) = cell(d) * h;
    }
    events.push_back(
      GridControlEvent(GridControlEvent::RefinementControl::Refine, offset, cellSize, targetH, cellSize)
    );
  }

  const std::vector<GridControlEvent> boxes = peano4::grid::postprocessMergedRefinementBoxes(
    peano4::grid::merge(events), tarch::la::Vector<Dimensions, double>(0.0), tarch::la::Vector<Dimensions, double>(N * h)
  );
  validateEqualsWithParams1(static_cast<int>(boxes.size()), 2, toString(boxes));

  // The block refines exactly its own cells, the isolated cell its 3^d
  // neighbourhood
  int wrongCells = 0;
  dfor(cell, N) {
    bool isInBlock    = true;
    bool isAroundCell = true;
    for (int d = 0; d < Dimensions; d++) {
      isInBlock &= cell(d) >= 1 and cell(d) <= 2;
      isAroundCell &= cell(d) >= 5 and cell(d) <= 7;
    }

    bool isRefined = false;
    dfor2(k) tarch::la::Vector<Dimensions, double> x;
    for (int d = 0; d < Dimensions; d++) {
      x(d) = (cell(d) + k(d)) * h;
    }
    for (const auto& box : boxes) {
      isRefined |= peano4::grid::overlaps(x, box);
    }
    enddforx

    wrongCells += (isRefined != (isInBlock or isAroundCell)) ? 1 : 0;
  }
  validateEqualsWithParams1(wrongCells, 0, toString(boxes));
}


void peano4::grid::tests::GridControlEventTest::testRotationalSymmetryOfRefinementPattern() {
  const int                                   N = 11;
  const double                                h = 1.0 / 3.0;
  const tarch::la::Vector<Dimensions, double> cellSize(h);
  const tarch::la::Vector<Dimensions, double> targetH(h / 3.0 * 1.01);

  auto lowerCorner = [&](const tarch::la::Vector<Dimensions, int>& cell) -> tarch::la::Vector<Dimensions, double> {
    tarch::la::Vector<Dimensions, double> x;
    for (int d = 0; d < Dimensions; d++) {
      x(d) = cell(d) * h;
    }
    return x;
  };

  // Rotation by 90 degrees within the plane of the axes a and b
  auto rotate = [&](const tarch::la::Vector<Dimensions, int>& cell, int a, int b) -> tarch::la::Vector<Dimensions, int> {
    tarch::la::Vector<Dimensions, int> result = cell;
    result(a)                                 = N - 1 - cell(b);
    result(b)                                 = cell(a);
    return result;
  };

  for (int radiusSquared : {1, 2, 5, 10}) {
    // Requests: cells of a discrete ball around the centre cell
    std::vector<GridControlEvent> events;
    dfor(cell, N) {
      int distanceSquared = 0;
      for (int d = 0; d < Dimensions; d++) {
        distanceSquared += (cell(d) - N / 2) * (cell(d) - N / 2);
      }
      if (distanceSquared <= radiusSquared) {
        events.push_back(
          GridControlEvent(GridControlEvent::RefinementControl::Refine, lowerCorner(cell), cellSize, targetH, cellSize)
        );
      }
    }

    const std::vector<GridControlEvent> boxes = peano4::grid::postprocessMergedRefinementBoxes(
      peano4::grid::merge(events), tarch::la::Vector<Dimensions, double>(0.0), tarch::la::Vector<Dimensions, double>(N * h)
    );

    // Vertices within a box are marked
    std::vector<bool> markedVertices(tarch::la::aPowI(Dimensions, N + 1), false);
    dfor(vertex, N + 1) {
      for (const auto& box : boxes) {
        if (peano4::grid::overlaps(lowerCorner(vertex), box)) {
          markedVertices[peano4::utils::dLinearised(vertex, N + 1)] = true;
        }
      }
    }

    // A cell is refined if one of its vertices is refined
    std::vector<bool> refined(tarch::la::aPowI(Dimensions, N), false);
    dfor(cell, N) {
      dfor2(k) if (markedVertices[peano4::utils::dLinearised(cell + k, N + 1)]) {
        refined[peano4::utils::dLinearised(cell, N)] = true;
      }
      enddforx
    }

    for (int a = 0; a < Dimensions; a++) {
      for (int b = a + 1; b < Dimensions; b++) {
        int numberOfCellsBreakingSymmetry = 0;
        int numberOfRefinedCells          = 0;
        dfor(cell, N) {
          const bool isRefined        = refined[peano4::utils::dLinearised(cell, N)];
          const bool isRotatedRefined = refined[peano4::utils::dLinearised(rotate(cell, a, b), N)];
          numberOfRefinedCells += isRefined ? 1 : 0;
          numberOfCellsBreakingSymmetry += (isRefined != isRotatedRefined) ? 1 : 0;
        }
        validateWithParams6(
          numberOfCellsBreakingSymmetry == 0,
          radiusSquared,
          a,
          b,
          numberOfRefinedCells,
          numberOfCellsBreakingSymmetry,
          peano4::grid::toString(boxes)
        );
      }
    }
  }
}

void peano4::grid::tests::GridControlEventTest::testIsolationIsJudgedPerMeshLevel() {
  const tarch::la::Vector<Dimensions, double> domainOffset(-3.0);
  const tarch::la::Vector<Dimensions, double> domainWidth(9.0);

  const GridControlEvent coarse(
    GridControlEvent::RefinementControl::Refine,
    tarch::la::Vector<Dimensions, double>(0.0),
    tarch::la::Vector<Dimensions, double>(1.0),
    tarch::la::Vector<Dimensions, double>(1.0 / 3.0),
    tarch::la::Vector<Dimensions, double>(1.0)
  );
  const GridControlEvent fine(
    GridControlEvent::RefinementControl::Refine,
    tarch::la::Vector<Dimensions, double>(1.0 / 3.0),
    tarch::la::Vector<Dimensions, double>(1.0 / 3.0),
    tarch::la::Vector<Dimensions, double>(1.0 / 9.0),
    tarch::la::Vector<Dimensions, double>(1.0 / 3.0)
  );

  auto widthOfFineBox = [&](const std::vector<GridControlEvent>& requests) {
    double result = 0.0;
    for (auto event : postprocessMergedRefinementBoxes(merge(requests), domainOffset, domainWidth)) {
      if (event.getH(0) < 0.2) {
        result = event.getWidth(0);
      }
    }
    return result;
  };

  validateNumericalEquals(widthOfFineBox({fine}), 1.1 / 3.0);
  validateNumericalEquals(widthOfFineBox({coarse, fine}), 1.1 / 3.0);
}

void peano4::grid::tests::GridControlEventTest::testMergeOfSeveralLevelsIsIndependentOfInputOrder() {
  // Two adjacent fine cells and a coarse cell elsewhere, whose offset lies
  // between theirs
  auto request = [](double x0, double x1, double size) {
    tarch::la::Vector<Dimensions, double> offset(x1);
    offset(0) = x0;
    return GridControlEvent(
      GridControlEvent::RefinementControl::Refine,
      offset,
      tarch::la::Vector<Dimensions, double>(size),
      tarch::la::Vector<Dimensions, double>(size / 3.0),
      tarch::la::Vector<Dimensions, double>(size)
    );
  };

  const std::vector<GridControlEvent> events = {
    request(0.0, 0.0, 1.0 / 3.0), request(1.0 / 3.0, 0.0, 1.0 / 3.0), request(0.1, 4.0, 1.0)
  };

  int order[] = {0, 1, 2};
  do {
    const std::vector<GridControlEvent> result = merge({events[order[0]], events[order[1]], events[order[2]]});
    validateEqualsWithParams1(static_cast<int>(result.size()), 2, toString(result));
  } while (std::next_permutation(order, order + 3));
}

void peano4::grid::tests::GridControlEventTest::run() {
  testMethod(testMerge1);
  testMethod(testMerge2);
  testMethod(testMerge3);
  testMethod(testSortWithinMerge);
  testMethod(testMergeDoesNotFillGaps);
  testMethod(testPostprocessMergedRefinementBoxes);
  testMethod(testRefinedCellsOfRequests);
  testMethod(testRotationalSymmetryOfRefinementPattern);
  testMethod(testIsolationIsJudgedPerMeshLevel);
  testMethod(testMergeOfSeveralLevelsIsIndependentOfInputOrder);
}

#ifdef UseTestSpecificCompilerSettings
#pragma optimize("", on)
#endif
