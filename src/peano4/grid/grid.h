// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "GridVertex.h"

#include <list>
#include <map>
#include <optional>
#include <set>
#include <vector>

namespace peano4 {
  /**
   * Instruction to split
   *
   * An instruction to split always holds the number of splits that we should
   * fork off, and it also contains an instruction how we want the tree to
   * split the data off. We can either do the bottom up scheme, where we try
   * to find exactly the right number of fine grid cells on the finest level
   * and then assign refined cells to remote trees where it is a fit. The
   * realisation of these splitting variants is discussed in peano4::grid::Spacetree::isCellBottomUpSplitCandidate(),
   * ::grid::Spacetree::isCellTopDownSplitCandidate()
   * and peano4::grid::Spacetree::splitOrJoinCell(). The underlying algorithmic
   * considerations are documented in @ref peano_domain_decomposition "the domain decomposition overview".
   *
   * I have no constructor for this struct, but you can easily create one via
   *
   * ~~~~~~~~~~~~~~~~~~~~~~~~~
   * SplitInstruction{24,SplitInstruction::Mode::AggressiveTopDown}
   * ~~~~~~~~~~~~~~~~~~~~~~~~~
   *
   * using the brace initialisation of C++.
   */
  struct SplitInstruction {
    enum class Mode { AggressiveTopDown, BottomUp };

    /**
     * Part of the space-filling curve a split is restricted to
     *
     * A split with a range only hands over cells which lie between firstCell
     * and lastCell along the Peano space-filling curve, both ends included.
     * numberOfFineGridCells still applies, i.e. the range is a guard on top of
     * the cell count.
     *
     *
     * ## First and last can be inverted
     *
     * Peano inverts its traversal every other mesh sweep, so there is no such
     * thing as the one direction of the curve: The cell which the traversal
     * meets first can be lastCell. The range hence is not ordered. A cell is
     * within the range if it is not before both ends and not behind both ends,
     * which holds for either direction and for either order of the two ends.
     * You may swap firstCell and lastCell without changing anything.
     *
     *
     * ## Cell width
     *
     * A cell is identified by its centre. The centre alone does not say how
     * big the cell is, so please pass the mesh width of firstCell and lastCell
     * in cellWidth. Cells which are finer than this width, i.e. which lie
     * within one of the two cells, are then part of the range, too. Any bound
     * which is not smaller than the width of the two cells and smaller than
     * the width of their parents does, as we take the coarsest level whose
     * mesh width does not exceed cellWidth. With the default 0, we compare at
     * the resolution of the cell in question, i.e. the two points have to lie
     * on the finest cells of the range.
     */
    struct CellRange {
      tarch::la::Vector<Dimensions, double> firstCell;
      tarch::la::Vector<Dimensions, double> lastCell;
      double                                cellWidth = 0.0;
    };

    int  numberOfFineGridCells;
    Mode mode;

    /**
     * Without a range (default), the split takes the next cells which the
     * traversal meets
     */
    std::optional<CellRange> range = std::nullopt;

    static std::string toString(Mode mode);
    std::string        toString() const;
  };

  typedef std::map<int, SplitInstruction> SplitSpecification;

  /**
   * @namespace peano4::grid
   *
   * The grid namespace is Peano's core.
   *
   * There are a few key classes in this namespace which realise Peano's core:
   *
   * - GridVertex: Represents one vertex of the tree. These vertices are geometric
   *     objects and do not carry any user data. They solely span the grid.
   * - Spacetree: Represents one tree. A tree is totally defined via its vertices.
   *     When we run through the mesh, we have a unique AutomatonState and the
   *     vertices which give us all information we need for our DFS.
   * - PeanoCurve: A collection of utility routines which are used to work with
   *     the Peano SFC. The routines therein help us to identify which stacks are
   *     to be accessed. This is main purpose of this routine collection/class.
   * - GridTraversalEvent and TraversalObserver: The spacetree holds the grid data
   *     and manages the grid traversal through its automaton. It does not invoke
   *     any user routines, manage partitions or move around user data. It however
   *     issues GridTraversalEvents and passes them over to a TraversalObserver.
   *     That's where the user code plugs in.
   * - GridTraversalEventGenerator Translates the transitions of the tree traversal
   *     automaton into GridTraversalEvents. It is a collection of utility
   *     routines.
   *
   */
  namespace grid {
    /**
     * Forward declaration
     */
    struct GridStatistics;
    struct GridControlEvent;

    struct AutomatonState;
    struct GridControlEvent;

    struct GridVertex;

    /**
     * The term clear() is not 100% correct, as the number of stationary traversals
     * is not reset to a dummy but instead incremented.
     */
    void clear(GridStatistics& statistics, bool isGlobalMasterTree);

    /**
     * Merge set of refinement/coarsening commands
     *
     * This routine has two roles:
     * - It shall reduce the number of refine events, so the actual AMR
     *   checks are faster when we next trigger the traversal
     * - It brings together the erase events: Erases are only triggered
     *   if a cell is completely embedded into an event. See
     *   Spacetree::evaluateGridControlEvents() for details. However, if
     *   we have two adjacent erase events, then it might happen that none
     *   of them hosts a cell, while the merger of the two of them does
     *   host one.
     *
     *
     * ## Algorithm
     *
     * The algorithm works in multiple steps:
     *
     * - We separate erase from refine events.
     * - We remove those erase events which are overwritten by refinement
     *   events. As we work conservatively, refinement events are always
     *   more important than coarsening ones.
     * - Sort the events
     * - Create the erase power set.
     * - The code is asked to fuse multiple adjacent refinement events into
     *   fewer large ones, and to fuse multiple coarsening events as well.
     *   This reduces the event count, and gives the coarsening more
     *   flexibility (see discussion above).
     * - We join the remaining erase and refinement lists.
     *
     *
     * ## Sorting
     *
     * We sort the respective events along x,y,z offset. In 2d, this doesn't
     * make that much of a difference, for d>2 it is important: The merger of
     * multiple events works in a greedy fashion. Otherwise, it would be too
     * slow. Due to this greediness, we now might run into situations where we
     * are stuck. Consider a 2x2x2 cube of refinement operations which all have
     * the same target resolution. It should be possible to merge this cube
     * into one single large cube. However, we might end up with
     *
     *        (r_111,r_211), (r_121,r_122), (r_212,r_222), r_112, r221)
     *
     * These six events now can't be merged greedily anymore.
     *
     * Once we sort the events by x,y,z, the original input sequence implicitly
     * ensures that we first merge along the z direction, then along y, and
     * finally along x:
     *
     *        (r_111,r1_112,r_121,r_122,r_211,r1_212,r_221,r_222)
     *
     *
     * ##  Erasing the mesh (again)
     *
     * We have to create the power sets over all
     * erase events. This gives the mesh the opportunity to see faster
     * where erases are possible, as it also handle non-rectangular
     * regions: Assume there's a large L-shape of erase instructions consisting
     * of three erase commands. Our algorithm will create a rectangle
     * plus a square when it fuses the erases.
     *
     * Consequently, any cell overlapping with the boundary between the square
     * and the rectangle will not be erased.
     *
     * If we had not merged the three cubic erases forming the L into 2+1 but
     * into 2+2, we would also cover the boundary of the L shape. Therefore,
     * it is important that we construct the power set before we merge events.
     *
     * The power set construction very quickly explodes, i.e. leads to a vast
     * number of events. I thus manually truncate the creation of new events.
     *
     * Remark: I had to remove this power set step, as it turned out to be too
     * time consuming.
     *
     *
     * ## Tolerance of refine events
     *
     * Refine events are merged with a tolerance of 0 by default: Two refine
     * events are fused only if their union is a box (up to round-off; the
     * adjacency test works with the copies of enlargeForMerger()). A positive
     * tolerance lets the merger fuse two boxes whose bounding box covers more
     * than the two boxes, i.e. cells which have not asked for refinement. As
     * the merger is greedy along a fixed order of the axes, which cells these
     * are depends on the orientation of the region, and the refinement pattern
     * of a rotated setup would not be the rotated pattern (see
     * tests::GridControlEventTest::testRotationalSymmetryOfRefinementPattern()).
     * The price is a slightly higher number of refine events: The FV single
     * black hole with three AMR levels yields 27 instead of 21 refine events,
     * but refines fewer cells.
     *
     *
     * ## Properties
     *
     * The algorithm has to be idempotent, i.e. if we invoke it multiple times
     * over the input set, the outcome should always remain the same.
     *
     * @param events Set of events which we try to merge
     *
     * @param Tolerance Relative tolerance passed into the actual merger of the
     *   erase events, i.e. the tolerance at which two events are merged, even
     *   though they might not exactly be adjacent. A default of 10% (relative
     *   tolerance) is sufficient for most cases, but there might be situation
     *   where a larger tolerance is reasonable to ensure that some events
     *   which are slightly disjoint are actually merged, too.
     *
     * @param RefineTolerance Relative tolerance for the merger of the refine
     *   events. Keep the default of 0 unless you accept refinement patterns
     *   which depend on the orientation of the mesh (see above).
     */
    std::vector<GridControlEvent> merge(
      std::vector<GridControlEvent> events, const double Tolerance = 0.1, const double RefineTolerance = 0.0
    );

    /**
     * Shrink or expand the merged refinement boxes before the tree evaluates them
     *
     * This is the very last step of the event handling: It takes the
     * outcome of merge() and is applied immediately before the spacetree
     * evaluates the events (Spacetree::traverse() hands the result straight
     * to Spacetree::evaluateGridControlEvents()). Nothing may merge, fuse,
     * exchange or otherwise postprocess the events after this routine. Erase
     * events pass through unaltered.
     *
     * @dot
     * digraph RefinementBoxPipeline {
     *   rankdir=TB; node [shape=box, fontsize=10]; edge [fontsize=9];
     *   add [label="cell asks for refinement\n(e.g. exahype2::RefinementControl::addCommand())"];
     *   event [label="event = unscaled box of the cell\n+ triggering cell size"];
     *   merge [label="peano4::grid::merge()\nfinds neighbours with copies enlarged by 10%,\nfuses the unscaled boxes,\nkeeps the maximum triggering cell size"];
     *   boundary [shape=diamond, label="merged box touches\ndomain boundary?"];
     *   single [shape=diamond, label="isolated request, i.e.\nsingle cell which touches\nno other box?"];
     *   shrink [label="shrink slightly"];
     *   expand [label="expand by 10%"];
     *   eval [label="Spacetree::evaluateGridControlEvents()"];
     *   add -> event -> merge;
     *   merge -> boundary [label="  postprocessMergedRefinementBoxes()\n  (very last step)"];
     *   boundary -> expand [label="yes"];
     *   boundary -> single [label="no"];
     *   single -> expand [label="yes"];
     *   single -> shrink [label="no"];
     *   shrink -> eval; expand -> eval;
     * }
     * @enddot
     *
     *
     * ## Unscaled boxes, and the enlargement within the merger
     *
     * Codes which issue refinement events, such as
     * exahype2::RefinementControl::addCommand(), hand in the box of the cell
     * which asks for refinement as it is, i.e. without any scaling, and they
     * store the size of this cell in the event's triggeringCellSize. This is
     * the one additional attribute of a GridControlEvent. It is part of the
     * event's MPI datatypes, as the events travel between ranks.
     *
     * Two boxes of adjacent cells share a face, but only up to floating point
     * accuracy. merge() therefore works with copies of the boxes which are
     * enlarged by 10% of the triggering cell size (internal::enlargeForMerger()
     * with internal::MergerEnlargement), so round-off never decides whether
     * two boxes are merged. The enlargement is temporary. The merged box
     * however is built from the original boxes (internal::createBoundingBoxEvent()),
     * i.e. it is the exact union of the unscaled boxes, and it carries the
     * maximum triggering cell size of all boxes which it fuses.
     *
     * Consider three requests A, B and C, where A and B are adjacent. merge()
     * yields X and C, where X is the union of A and B. This routine then
     * shrinks X, as it spans more than one cell, while C is an isolated
     * request, i.e. a single cell which touches no other box, and hence
     * expanded:
     *
     * @dot
     * digraph RefinementBoxExample {
     *   rankdir=LR; node [shape=box, fontsize=10]; edge [fontsize=9];
     *   A; B; C;
     *   X [label="X = A u B\n(unscaled union)"];
     *   C2 [label="C"];
     *   Xs [label="X shrunk slightly:\nstrictly inside A u B"];
     *   Ce [label="C expanded by 10%:\noverlaps its neighbours"];
     *   A -> X; B -> X; C -> C2 [label="merge()"];
     *   X -> Xs [label="more than one cell"];
     *   C2 -> Ce [label="isolated request"];
     * }
     * @enddot
     *
     *
     * ## Why large boxes are shrunk
     *
     * @ref exahype2_refinement_region "The documentation of exahype2::RefinementControl"
     * walks through the whole way from a request to the refined region, with
     * pictures.
     *
     * Spacetree::evaluateGridControlEvents() refines any cell that overlaps a
     * refinement box (peano4::grid::overlaps(), which works with closed
     * intervals, i.e. touching is enough), and it refines such a cell by
     * marking all of its @f$ 2^d @f$ vertices. As a cell is refined as soon as
     * one of its vertices is refined (isSpacetreeNodeRefined()), this vertex
     * rule alone refines a @f$ 3^d @f$ patch of cells per cell which has asked
     * for refinement. That is inherent to Peano's vertex-based refinement.
     *
     * A box which is not smaller than the cells which have asked for
     * refinement however touches or overlaps all @f$ 3^d-1 @f$ neighbours of
     * each of these cells, too. These neighbours then mark their vertices as
     * well, and the vertex rule turns them into a @f$ 5^d @f$ patch: Each
     * cell which asks for refinement grows by two cells in each direction
     * instead of one. With multiple AMR levels on top of each other, the mesh
     * explodes. For the Finite Volume version of the single black hole
     * benchmark (benchmarks/exagrype/single-black-hole) as configured by its
     * integration-study.py with two AMR levels, Peano reported 12,689 fine
     * grid cells, which a model of the two rules reproduces exactly. With the
     * vertex rule only, the model yields 4,473 cells, and the cells which ask
     * for refinement alone span 1,249 cells.
     *
     * The sketch shows the footprint of a single cell X which asks for
     * refinement in 2d, with a box which touches or overlaps the neighbours,
     * and with a box which lies strictly inside X:
     *
     * @dot
     * digraph RefinementFootprint {
     *   node [shape=plaintext, fontsize=10];
     *   before [label=<<TABLE BORDER="0" CELLSPACING="2">
     *     <TR><TD>box not inside X: 5x5 cells refined</TD></TR>
     *     <TR><TD><TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0">
     *       <TR><TD WIDTH="24" HEIGHT="24" BGCOLOR="lightblue"></TD><TD WIDTH="24" BGCOLOR="lightblue"></TD><TD WIDTH="24" BGCOLOR="lightblue"></TD><TD WIDTH="24" BGCOLOR="lightblue"></TD><TD WIDTH="24" BGCOLOR="lightblue"></TD></TR>
     *       <TR><TD HEIGHT="24" BGCOLOR="lightblue"></TD><TD BGCOLOR="orange">b</TD><TD BGCOLOR="orange">b</TD><TD BGCOLOR="orange">b</TD><TD BGCOLOR="lightblue"></TD></TR>
     *       <TR><TD HEIGHT="24" BGCOLOR="lightblue"></TD><TD BGCOLOR="orange">b</TD><TD BGCOLOR="red">X</TD><TD BGCOLOR="orange">b</TD><TD BGCOLOR="lightblue"></TD></TR>
     *       <TR><TD HEIGHT="24" BGCOLOR="lightblue"></TD><TD BGCOLOR="orange">b</TD><TD BGCOLOR="orange">b</TD><TD BGCOLOR="orange">b</TD><TD BGCOLOR="lightblue"></TD></TR>
     *       <TR><TD HEIGHT="24" BGCOLOR="lightblue"></TD><TD BGCOLOR="lightblue"></TD><TD BGCOLOR="lightblue"></TD><TD BGCOLOR="lightblue"></TD><TD BGCOLOR="lightblue"></TD></TR>
     *     </TABLE></TD></TR></TABLE>>];
     *   after [label=<<TABLE BORDER="0" CELLSPACING="2">
     *     <TR><TD>box strictly inside X: 3x3 cells refined</TD></TR>
     *     <TR><TD><TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0">
     *       <TR><TD WIDTH="24" HEIGHT="24"></TD><TD WIDTH="24"></TD><TD WIDTH="24"></TD><TD WIDTH="24"></TD><TD WIDTH="24"></TD></TR>
     *       <TR><TD HEIGHT="24"></TD><TD BGCOLOR="lightblue"></TD><TD BGCOLOR="lightblue"></TD><TD BGCOLOR="lightblue"></TD><TD></TD></TR>
     *       <TR><TD HEIGHT="24"></TD><TD BGCOLOR="lightblue"></TD><TD BGCOLOR="red">X</TD><TD BGCOLOR="lightblue"></TD><TD></TD></TR>
     *       <TR><TD HEIGHT="24"></TD><TD BGCOLOR="lightblue"></TD><TD BGCOLOR="lightblue"></TD><TD BGCOLOR="lightblue"></TD><TD></TD></TR>
     *       <TR><TD HEIGHT="24"></TD><TD></TD><TD></TD><TD></TD><TD></TD></TR>
     *     </TABLE></TD></TR></TABLE>>];
     *   legend [label=<<TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
     *     <TR><TD BGCOLOR="red">X</TD><TD ALIGN="LEFT">cell which asks for refinement</TD></TR>
     *     <TR><TD BGCOLOR="orange">b</TD><TD ALIGN="LEFT">neighbour which the box touches or overlaps</TD></TR>
     *     <TR><TD BGCOLOR="lightblue"></TD><TD ALIGN="LEFT">refined as one of its vertices is refined</TD></TR>
     *   </TABLE>>];
     *   {rank=same; before; after; legend;}
     * }
     * @enddot
     *
     * Every box which is not an isolated request hence shrinks, even if it
     * is only one cell thick along some axes, or if it is a single cell
     * which touches another box: Each face moves inwards
     * by RelativeShrink times the triggering cell size. The box then lies
     * strictly inside the union of the cells which have asked for refinement,
     * and it no longer touches their neighbours. As the triggering cell size
     * of a merged box is the maximum over all boxes it fuses, the faces move
     * inwards by at least RelativeShrink of the respective cell, so the shrink
     * is never swallowed by the floating point tolerance of the overlap test,
     * and with the default of 1% it stays far below the size of the finest
     * contributing cell, i.e. no cell which has asked for refinement drops
     * out of the box.
     *
     *
     * ## Why isolated requests and boundary boxes are expanded
     *
     * The 10% enlargement of the merger is applied for good only to isolated
     * requests: final boxes which consist of one single cell and which do
     * not touch any other refinement box, not even along an edge or in a
     * corner (tested with the enlarged copies of the merger). A box counts as
     * a single cell if it is narrower than 1.5 times its triggering cell size
     * along every axis, as boxes are unions of whole cells. We do not shrink
     * these, but expand them: Each face moves outwards by RelativeExpansion/2
     * times the triggering cell size, i.e. the box grows by 10% with the
     * default. The box then overlaps all neighbours of the cell, i.e.
     * isolated requests keep the aggressive @f$ 5^d @f$ footprint from above.
     *
     * It is important that the decision does not depend on whether a box is a
     * single cell only. merge() fuses greedily along a fixed order of the
     * axes, i.e. it decomposes a region into boxes which depend on the
     * region's orientation: a plus shape of five cells becomes one column and
     * two single cells. If the single cells were expanded, the refinement
     * pattern would change under a rotation by 90 degrees
     * (tests::GridControlEventTest::testRotationalSymmetryOfRefinementPattern()).
     * Whether a request is isolated, in contrast, is a property of the
     * requests and not of their decomposition into boxes.
     *
     * The same holds for every box which overlaps with or touches the domain
     * boundary, whatever its size. We want the mesh always to refine
     * aggressively along the domain boundary, as that is where the boundary
     * conditions act. A shrunk box could furthermore pull away from the
     * boundary.
     *
     *
     * ## Why this has to be the very last step
     *
     * If we shrank the boxes before merge() or if anybody merged the result
     * again, the shrunk boxes of adjacent cells would no longer touch, and
     * the expanded ones would overlap and be fused into boxes which cover
     * cells that have not asked for refinement. Furthermore, the routine is
     * not idempotent: Every further invocation would shrink or expand the
     * boxes further. Therefore, the routine is to be applied exactly once to
     * the outcome of merge(), and the outcome is then to be used only by the
     * spacetree's own evaluation. It must never be fed back into the
     * observers or into the events that are exchanged between trees or ranks.
     *
     *
     * ## Requirements on the codes that issue events
     *
     * Every refinement event has to carry a positive triggeringCellSize,
     * either through the constructor or through setTriggeringCellSize() if
     * the event is assembled via setters. The default constructor leaves it
     * uninitialised. Assertion builds check this. Events which are not
     * triggered by one particular cell (e.g. a refinement of the whole domain
     * to a regular grid) use the mesh size they ask for.
     *
     * @param events Outcome of merge(). The routine takes a copy.
     * @param domainOffset Offset of the global computational domain, i.e. not of
     *   the tree's local subdomain.
     * @param domainWidth Width of the global computational domain.
     * @param RelativeShrink Distance by which each face of a multi-cell box moves
     *   inwards, relative to the triggering cell size.
     * @param RelativeExpansion Amount by which a single-cell or boundary box grows
     *   along each axis, relative to the triggering cell size.
     * @return Postprocessed refinement events plus the unaltered erase events.
     */
    std::vector<GridControlEvent> postprocessMergedRefinementBoxes(
      std::vector<GridControlEvent>                events,
      const tarch::la::Vector<Dimensions, double>& domainOffset,
      const tarch::la::Vector<Dimensions, double>& domainWidth,
      const double                                 RelativeShrink    = 0.01,
      const double                                 RelativeExpansion = 0.1
    );

    /**
     * Factory mechanism
     *
     * We expect the calling code to tell us about the adjacent ranks of a
     * vertex. There is a routine Spacetree::getAdjacentRanksForNewVertex()
     * which allows you to distill adjacency information while you step down
     * within the tree and create new vertices. This is information we write
     * directly into the new data plus the backup of the old data. This means,
     * by the time we create a new vertex, anybody analysing the adjacency
     * information things that this data has always been there.
     *
     * <h2> Dummy values </h2>
     *
     * There are a few attributes which should have dummy values. There are
     * also a few attributes which are set later on throughout the traversal,
     * but I should initialise them here properly to ensure that valgrind's
     * memchecker doesn't complain.
     *
     * @image html grid_createVertex.png
     *
     * @param adjacentRanks  Typically the result from
     * Spacetree::getAdjacentRanksForNewVertex(coarseGridVertices,vertexPositionWithin3x3Patch).
     */
    GridVertex createVertex(
      GridVertex::State                            state,
      const tarch::la::Vector<Dimensions, double>& x,
      int                                          level,
      const tarch::la::Vector<TwoPowerD, int>&     adjacentRanks,
      bool                                         isNewFineGridVertex
    );

    /**
     * A spacetree node is refined if any of its adjacent vertices holds one of
     * the following flags:
     *
     * - refining If all vertices are refining or hanging or triggered, but
     *     none of them has one of the flags discussed below, then we run into
     *     a brand new cell of the tree.
     * - refinement-triggered
     * - erase-triggered We want to erase this spacetree node, but the erase
     *     process is not triggered yet.
     * - erasing If none of the other vertices holds another flag of this list,
     *     then this cell is to be removed.
     */
    bool isSpacetreeNodeRefined(GridVertex vertices[TwoPowerD]);

    /**
     * A vertex will be refined if it is already refined or currently refining.
     * It also will be refined if the erase is only triggered.
     */
    bool willVertexBeRefined(const GridVertex& vertex);

    /**
     * A vertex has been refined if it is (already) refined or is erasing or
     * the erase has been triggered.
     */
    bool hasVertexBeenRefined(const GridVertex& vertex);

    /**
     * A vertex is unrefined if it is hanging.
     *
     * @return bitset of vertices for which isVertexRefined() holds. If you wanna
     *   find out whether a cell is refined, you can compare the result to zero.
     *   You can also use isSpacetreeNodeRefined() instead.
     */
    std::bitset<TwoPowerD> willVerticesBeRefined(GridVertex vertices[TwoPowerD]);
    std::bitset<TwoPowerD> haveVerticesBeenRefined(GridVertex vertices[TwoPowerD]);

    /**
     * A spacetree node as 2^d adjacent vertices. So there are 2^d integers
     * stored within these vertices that overlap with the current node. They
     * all have to be the same. If they identify the local _id, then the
     * node is local. They are also local if the markers are set to
     * RankOfCellWitchWillBeJoined. This magic constant identifies cells on a
     * worker which might join into their master.
     *
     * Throughout the splitting process, an id might be already set to a
     * remote rank, though it still is technically and logically local. So
     * this routine interprets locality pretty technical and even marks those
     * cells as non-local (anymore) which still are for another grid sweep or
     * two.
     */
    bool isSpacetreeNodeLocal(
      GridVertex vertices[TwoPowerD], bool splittingIsConsideredLocal, bool joiningIsConsideredLocal, int id
    );

    enum class VertexType { New, Hanging, Persistent, Delete };

    enum class FaceType { New, Hanging, Persistent, Delete };

    enum class CellType { New, Persistent, Delete };

    std::string toString(VertexType type);
    std::string toString(FaceType type);
    std::string toString(CellType type);

    constexpr int InvalidRank(-1);

    enum class SpacetreeState {
      /**
       * Not yet a new root. Just got created, so we have to run through the
       * cloned data once, just to get it into the right order, and then we
       * can really mirror the master's traversal and send out stuff (in state
       * NewRoot).
       */
      EmptyRun,
      NewRoot,
      /**
       * Set if this tree results from a split and if this is the first
       * grid sweep when the former owner actually is in the mode
       * splitting.
       */
      NewFromSplit,
      Running,
      /**
       * Join has been triggered for this tree. Nothing is happening yet. It is
       * only the worker that updates all adjacency lists. These updates
       * however are not yet given to the master.
       */
      JoinTriggered,
      Joining,
      Joined
    };

    std::string toString(SpacetreeState state);

    bool overlaps(const tarch::la::Vector<Dimensions, double>& x, const GridControlEvent& event);
    bool overlaps(const AutomatonState& x, const GridControlEvent& event);

    /**
     * isContained() is defined over the closed interval, i.e. we look if x is
     * contained within the cube spanned by x including its faces.
     *
     * @return x is completely embedded into event. x is subject to a re-calibration.
     */
    bool isContained(const AutomatonState& x, const GridControlEvent& event, double upscaleAutomatonState = 1.0);

    /**
     * Peano 4 does not reduce any grid control events globally. If you
     * want to reduce these events, you have to do so manually. Operation
     * becomes identify if you don't compile with MPI.
     *
     * This is a blocking routine, and it thus requires all ranks to call
     * it at exactly the same time. Use it with care. In ExaHyPE 2, e.g.,
     * I prefer a more anarchic exchange of grid control events.
     */
    void reduceGridControlEvents(std::vector<GridControlEvent>& events);

    /**
     * Reduce the GridStatistics of every rank into one combined
     * GridStatistics that every rank then holds a copy of.
     *
     * Unlike reduceGridControlEvents(), which relies on a proper MPI
     * collective (Allgather plus one Bcast per rank, since a vector of
     * GridControlEvent has no fixed size), GridStatistics is a fixed-size
     * record, so this routine takes the simpler route deliberately: no
     * MPI_Allreduce, no MPI_Allgather. The global master receives every
     * other rank's GridStatistics one by one
     * (peano4::grid::GridStatistics::receiveAndPollDanglingMessages() -
     * deadlock-safe the same way every other point-to-point exchange in
     * Peano is, @see its own implementation), combining each into a
     * running total via GridStatistics' own operator+(); every other rank
     * sends its own local GridStatistics the same way. Only the very last
     * step - handing the combined result back to every rank - is a real
     * MPI collective (MPI_Bcast), since there every rank already knows
     * exactly what is coming (one GridStatistics, from the master).
     *
     * This is a blocking routine, and it thus requires all ranks to call
     * it at exactly the same time - @see reduceGridControlEvents() for the
     * same caveat. Operation becomes identity (a plain copy of
     * localStatistics) if you don't compile with MPI.
     *
     * You do not need this routine for the statistics of the whole mesh:
     * peano4::parallel::SpacetreeSet::getGridStatistics() already returns
     * them reduced over all ranks. Use it only for GridStatistics objects
     * you assemble yourself, e.g. from the statistics of individual trees.
     * @see page_grid_statistics
     */
    GridStatistics reduceGridStatistics(const GridStatistics& localStatistics);

    bool isGridStationary( const peano4::grid::GridStatistics& statistics );


    std::string toString(const std::vector<GridControlEvent>& events);
    std::string toString(const std::list<GridControlEvent>& events);

    namespace internal {
      /**
       * This is the first thing I do. Before I even start to think about the
       * erase events, lets get rid of those that are definitely cancelled.
       *
       * Uses the routine internal::refinementEventOverrulesCoarsening() to
       * flag those events within eraseEvents which have to go.
       */
      void removeEraseEventsThatAreCancelledByRefineEvents(
        const std::list<peano4::grid::GridControlEvent>& refineEvents,
        std::list<peano4::grid::GridControlEvent>&       eraseEvents
      );

      /**
       * Merge adjacent events
       *
       * This routine merges adjacent events, i.e. events of the same time which
       * share a common face and can be combined into one larger, rectangular
       * event. The routine does not distinguish refine from coarsen events, i.e.
       * you should only pass in events of the same type.
       *
       * To make this routine faster, we first sort() the events geometrically.
       * After that, we sweep over them and merge. As we have sorted the elements,
       * we can "only" consider neighbouring events. Once a sweep has completed,
       * we have to decide to rerun the whole procedure. This is necessary if
       * something has changed within the list.
       *
       * @see createBoundingBoxEvent()
       * @see twoEventsAreAdjacent()
       */
      void mergeAdjacentRefinementEvents(std::list<peano4::grid::GridControlEvent>& inputEvents, double Tolerance);

      /**
       * Enlargement of the boxes within the merger, relative to their
       * triggering cell size. See enlargeForMerger().
       */
      constexpr double MergerEnlargement = 0.1;

      /**
       * Copy of an event whose box is enlarged by MergerEnlargement times its
       * triggering cell size along each axis, i.e. each face moves outwards by
       * half of this
       *
       * The events which the codes issue describe the unscaled boxes of the
       * cells that have asked for refinement. Two boxes of adjacent cells hence
       * share a face, but only up to floating point accuracy. The merger works
       * with slightly enlarged copies of the boxes (twoEventsAreAdjacent()), so
       * round-off never decides whether two boxes are merged. The merged
       * event however is constructed from the original, unscaled boxes
       * (createBoundingBoxEvent()). The enlargement thus never makes it into
       * the merged events, and postprocessMergedRefinementBoxes() can rely
       * on unscaled boxes.
       */
      peano4::grid::GridControlEvent enlargeForMerger(const peano4::grid::GridControlEvent& event);

      /**
       * Helper function which helps us throughout the merge.
       */
      bool twoEventsOverlap(const peano4::grid::GridControlEvent& lhs, const peano4::grid::GridControlEvent& rhs);

      bool equals(const peano4::grid::GridControlEvent& lhs, const peano4::grid::GridControlEvent& rhs);

      /**
       * A refinement event overrules the coarsening if
       *
       * - The two events overlap
       * - The refine event defines a way coarser mesh then the coarse event.
       */
      bool refinementEventOverrulesCoarsening(
        const peano4::grid::GridControlEvent& refineEvent, const peano4::grid::GridControlEvent& eraseEvent
      );

      /**
       * Are two events adjacent
       *
       * Two events are adjacent if they have the same h, and if the volume of
       * their union is roughly the same as the volume of their bounding box,
       * i.e. if merging them covers nothing that none of them covers. We
       * notice that the name is slightly wrong: We are not only flagging
       * adjacent events, we are even searching for adjacent events of the same
       * size, and they may overlap.
       *
       * ## Why the overlap must not count twice
       *
       * The routine once compared the bounding box with the sum of the two
       * volumes. If two events overlap, this sum is bigger than their union,
       * so their bounding box passed even if it held regions which neither
       * of them covered. Repeated merges then filled gaps: With the Euler
       * point source, the erase requests surrounded the cells at the source,
       * which had not asked to be coarsened. They were merged into one event
       * over the whole domain, and Peano coarsened the source.
       *
       * ## Enlarged boxes
       *
       * The test works with copies of the two events which are enlarged by
       * enlargeForMerger(), so boxes which touch only up to round-off are
       * recognised as adjacent.
       */
      bool twoEventsAreAdjacent(
        const peano4::grid::GridControlEvent& lhs, const peano4::grid::GridControlEvent& rhs, double Tolerance
      );

      /**
       * Sort grid control events geometrically
       *
       * Very simplistic sorting algorithm. The only "interesting" thing
       * here is the fact that we provide the actual comparison operator. In a
       * real C++ world, we would define the operator < over GridControlEvent.
       * This GridControlEvent class however is usually generated, i.e. we
       * dump it through Python. It would be a little bit of a headache to
       * add the operator (it would have to be defined in Python, and then
       * piped into the C++ code), so I decided to wrap one here manually.
       *
       * The routine defines a natural order over the individual coordinates.
       *
       * Sort has to work purely spatially. Otherwise, we would never be
       * able to handle strong AMR.
       *
       * ## Comparison operator
       *
       * The comparison operator represents a < operator. First of all, we
       * distinguish events that trigger different mesh sizes. That is, if
       * you request a mesh size of h=0.1 and then of h=0.001, then the latter
       * request is always bigger than the first one. If two events request
       * the same mesh resolution, we first sort along the x-axis, then along
       * the y-axis, and so forth. This way, we ensure that merges (which
       * always merge two events next to each other) are deterministic.
       *
       * @see merge() for a discussion
       * @param events Input and output set of grid control events
       */
      void sort(std::list<peano4::grid::GridControlEvent>& events);

      /**
       * Bounding box of two events
       *
       * The bounding box is built from the original, unscaled boxes, and it
       * inherits the maximum of the two triggering cell sizes, as
       * postprocessMergedRefinementBoxes() needs the coarsest cell which has
       * contributed to a merged box.
       */
      peano4::grid::GridControlEvent createBoundingBoxEvent(
        const peano4::grid::GridControlEvent& lhs, const peano4::grid::GridControlEvent& rhs
      );
    } // namespace internal
  }   // namespace grid
} // namespace peano4

peano4::grid::GridStatistics operator+(peano4::grid::GridStatistics lhs, peano4::grid::GridStatistics rhs);

std::ostream& operator<<(std::ostream& out, const peano4::SplitInstruction& instruction);
std::ostream& operator<<(std::ostream& out, const peano4::SplitInstruction::Mode& mode);
