// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/tests/TestCase.h"
#include "tarch/logging/Log.h"


namespace peano4 {
  namespace grid {
    namespace tests {
      class GridControlEventTest;
    }
  }
}


/**
 * The GridControlEvent is a generated type, so we don't really test
 * this type. We test the routines around it which are held in grid.h.
 */
class peano4::grid::tests::GridControlEventTest: public tarch::tests::TestCase {
  private:
    /**
     * Logging device
     */
    static tarch::logging::Log _log;

    /**
     * From a debugging session:
     *
     <pre>

 69568402     00:00:00     rank:0       core:0       info         peano4::grid::consolidate(...)                                (refinementControl=Refine,offset=[-0.0333333,-0.0333333],width=[0.4,0.4],h=[0.111111,0.111111])
 69600708     00:00:00     rank:0       core:0       info         peano4::grid::consolidate(...)                                (refinementControl=Refine,offset=[0.3,-0.0333333],width=[0.4,0.4],h=[0.111111,0.111111])
 69630098     00:00:00     rank:0       core:0       info         peano4::grid::consolidate(...)                                (refinementControl=Refine,offset=[0.633333,-0.0333333],width=[0.4,0.4],h=[0.111111,0.111111])
 69658414     00:00:00     rank:0       core:0       info         peano4::grid::consolidate(...)                                (refinementControl=Refine,offset=[0.633333,0.3],width=[0.4,0.4],h=[0.111111,0.111111])
 69739708     00:00:00     rank:0       core:0       info         peano4::grid::consolidate(...)                                (refinementControl=Refine,offset=[0.3,0.3],width=[0.4,0.4],h=[0.111111,0.111111])
 69769194     00:00:00     rank:0       core:0       info         peano4::grid::consolidate(...)                                (refinementControl=Refine,offset=[-0.0333333,0.3],width=[0.4,0.4],h=[0.111111,0.111111])
 69797019     00:00:00     rank:0       core:0       info         peano4::grid::consolidate(...)                                (refinementControl=Refine,offset=[-0.0333333,0.633333],width=[0.4,0.4],h=[0.111111,0.111111])
 69824642     00:00:00     rank:0       core:0       info         peano4::grid::consolidate(...)                                (refinementControl=Refine,offset=[0.3,0.633333],width=[0.4,0.4],h=[0.111111,0.111111])
 69852630     00:00:00     rank:0       core:0       info         peano4::grid::consolidate(...)                                (refinementControl=Refine,offset=[0.633333,0.633333],width=[0.4,0.4],h=[0.111111,0.111111])
 69894892     00:00:00     rank:0       core:0       info         peano4::grid::consolidate(...)                                1: (refinementControl=Refine,offset=[0.633333,0.3],width=[0.4,0.733333],h=[0.111111,0.111111])

     </pre>
     */
    void testMerge1();


    /**
     *
     * From another debugging session:
     *
     * <pre>

 enter with 5
 - in: (refinementControl=Refine,offset=[0.316667,0.316667],width=[0.366667,0.366667],h=[0.111111,0.111111])
 - in: (refinementControl=Refine,offset=[0.65,0.316667],width=[0.366667,0.366667],h=[0.111111,0.111111])
 - in: (refinementControl=Refine,offset=[0.65,-0.0166667],width=[0.366667,0.366667],h=[0.111111,0.111111])
 - in: (refinementControl=Refine,offset=[0.316667,-0.0166667],width=[0.366667,0.366667],h=[0.111111,0.111111])
 - in: (refinementControl=Refine,offset=[-0.0166667,-0.0166667],width=[0.366667,0.366667],h=[0.111111,0.111111])


 8800440139   00:00:08     rank:0       core:0       info         peano4::grid::merge(...)                                       enter with 3
 8800449454   00:00:08     rank:0       core:0       info         peano4::grid::merge(...)                                       - in: (refinementControl=Refine,offset=[-0.0166667,-0.0166667],width=[0.7,0.366667],h=[0.111111,0.111111])
 8800457618   00:00:08     rank:0       core:0       info         peano4::grid::merge(...)                                       - in: (refinementControl=Refine,offset=[0.65,-0.0166667],width=[0.366667,0.7],h=[0.111111,0.111111])
 8800465519   00:00:08     rank:0       core:0       info         peano4::grid::merge(...)                                       - in: (refinementControl=Refine,offset=[0.316667,0.316667],width=[0.366667,0.366667],h=[0.111111,0.111111])

 8800471873   00:00:08     rank:0       core:0       info         peano4::grid::merge(...)                                      have to handle 3 refine/coarsen commands
 - (refinementControl=Refine,offset=[0.316667,0.316667],width=[0.366667,0.366667],h=[0.111111,0.111111])
 - (refinementControl=Refine,offset=[0.65,-0.0166667],width=[0.366667,0.7],h=[0.111111,0.111111])
 - (refinementControl=Refine,offset=[-0.0166667,-0.0166667],width=[0.7,0.366667],h=[0.111111,0.111111])

       </pre>
     *
     */
    void testMerge2();

    /**
     * Test for this bug:
     *
peano4::grid::merge(...)  merge two adjacent events ((refinementControl=Refine,offset=[0.65,0.65],width=[0.366667,0.366667],h=[0.111111,0.111111]) and (refinementControl=Refine,offset=[0.883333,0.883333],width=[0.122222,0.122222],h=[0.037037,0.037037])) into (refinementControl=Refine,offset=[0.65,0.65],width=[0.366667,0.366667],h=[0.111111,0.111111])
     */
    void testMerge3();

    /**
     * For this 3d test, I use the following setup which arises from our infall tests:
     *
     *
     * (refinementControl=Refine,offset=[-0.0611111,0.05,0.272222],width=[0.122222,0.122222,0.122222],h=[0.037037,0.037037,0.037037])
     * (refinementControl=Refine,offset=[-0.172222,-0.0611111,0.272222],width=[0.122222,0.233333,0.122222],h=[0.037037,0.037037,0.037037])
     * (refinementControl=Refine,offset=[-0.505556,0.383333,0.383333],width=[0.455556,0.122222,0.122222],h=[0.037037,0.037037,0.037037])
     * (refinementControl=Refine,offset=[-0.0611111,0.05,0.383333],width=[0.122222,0.455556,0.122222],h=[0.037037,0.037037,0.037037])
     * (refinementControl=Refine,offset=[-0.172222,-0.0611111,0.383333],width=[0.122222,0.455556,0.122222],h=[0.037037,0.037037,0.037037])
     * (refinementControl=Refine,offset=[-0.505556,0.383333,0.272222],width=[0.566667,0.122222,0.122222],h=[0.037037,0.037037,0.037037])
     * (refinementControl=Refine,offset=[-0.172222,0.161111,0.272222],width=[0.233333,0.233333,0.122222],h=[0.037037,0.037037,0.037037])
     * (refinementControl=Refine,offset=[-0.0611111,-0.0611111,0.272222],width=[0.566667,0.122222,0.233333],h=[0.037037,0.037037,0.037037])
     * (refinementControl=Refine,offset=[-0.505556,-0.0611111,0.272222],width=[0.344444,0.455556,0.233333],h=[0.037037,0.037037,0.037037])
     * (refinementControl=Refine,offset=[0.272222,-0.505556,0.272222],width=[0.233333,0.455556,0.233333],h=[0.037037,0.037037,0.037037]))
     *
     */
    void testSortWithinMerge();

    /**
     * A merge must not cover anything that no event covers
     *
     * The events overlap and surround a gap, as the erase requests of the
     * ::exahype2::RefinementControlService do around a region which has to
     * stay fine: One event per block of a lattice of 11x11 blocks, which
     * covers the block and its neighbours, apart from the blocks next to the
     * centre. Merging two overlapping events into their bounding box once
     * filled this gap, and Peano coarsened cells which had not asked for it.
     */
    void testMergeDoesNotFillGaps();

    /**
     * merge() and postprocessMergedRefinementBoxes() on unscaled cell boxes
     *
     * The events mirror exahype2::RefinementControl, i.e. unscaled cells of
     * size 1/3 whose faces are subject to round-off. A block of 2^d cells and
     * a slab of two cells, which is one cell thick, are merged and shrunk
     * strictly into their cells. An isolated cell and a cell at the domain
     * boundary are expanded by 10%. An erase event stays unaltered.
     */
    void testPostprocessMergedRefinementBoxes();

    /**
     * The refinement pattern has to be invariant under 90 degree rotations
     *
     * We take refinement requests which are invariant under all 90 degree
     * rotations of the mesh: All cells of a lattice of 11^d cells whose centre
     * lies within a ball around the lattice's centre cell, for several radii.
     * The requests are unscaled cell boxes, as exahype2::RefinementControl
     * issues them. They run through merge() and
     * postprocessMergedRefinementBoxes(), and the test then derives the cells
     * which the spacetree would refine: every cell which overlaps a box
     * (peano4::grid::overlaps(), i.e. the closed interval, plus the mesh size
     * test of Spacetree::evaluateGridControlEvents()) marks its vertices, and
     * every cell with a marked vertex is refined. The lattice lies far away
     * from the domain boundary, so the boundary rule of the postprocessing
     * does not interfere. The refined cells have to be invariant under the
     * same rotations as the requests (one rotation in 2d, three in 3d).
     *
     * Two ingredients make the pattern invariant. First,
     * postprocessMergedRefinementBoxes() must not depend on how merge()
     * decomposes a region into boxes, so it expands isolated requests only.
     * Second, merge() fuses refine events with a tolerance of 0. With the
     * former default of 0.1, merge() fused two boxes if their bounding box
     * covered at most 10% more than the boxes themselves, greedily along a
     * fixed order of the axes. The bounding boxes then covered cells which
     * had not asked for refinement, and which cells these were depended on
     * the orientation of the region: the test failed for radius^2=10 in 2d
     * and 3d.
     */
    void testRotationalSymmetryOfRefinementPattern();

    /**
     * A cluster of requests refines exactly the requesting cells, an isolated
     * request its cell and the neighbours of this cell.
     */
    void testRefinedCellsOfRequests();

    /**
     * Whether a request is isolated is judged per mesh level
     *
     * A request of a coarse cell stays alive for a few sweeps, i.e. it can
     * meet the request of a cell inside it. The finer box must not depend on
     * this: it gets the same box with and without the coarse request.
     */
    void testIsolationIsJudgedPerMeshLevel();

    /**
     * The merger must not depend on the order of its input if it holds
     * requests of several mesh levels
     */
    void testMergeOfSeveralLevelsIsIndependentOfInputOrder();
  public:
    GridControlEventTest();
    virtual void run() override;
};


