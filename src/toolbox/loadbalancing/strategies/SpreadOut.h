// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once



#include "tarch/logging/Log.h"

#include "peano4/parallel/Node.h"

#include <map>

#include "toolbox/loadbalancing/AbstractLoadBalancing.h"

#include "toolbox/loadbalancing/metrics/CellCount.h"

namespace toolbox {
  namespace loadbalancing {
    namespace strategies {
      class SpreadOut;
    }
  }
}





/**
 * Spread out: give each core on each rank a tree in one rush
 *
 * Rank 0 starts with one tree which holds the whole mesh. The strategy cuts
 * this tree into (ranks x trees per rank) parts of (nearly) the same number
 * of unrefined cells and hands them out in one go, i.e. in one mesh sweep. The
 * first part stays with tree 0. After that, the strategy switches into
 * State::Stagnation and never does anything again. It is a pure
 * "decompose once" scheme: it does not react to load imbalances and it never
 * joins trees. Use RecursiveBipartition or SplitOversizedTree behind it (see
 * strategies::cascade::SpreadOut_RecursiveBipartition) for rebalancing.
 *
 * The routine tries to get as many cores/ranks in as possible. Therefore, we
 * employ a bottom-up splitting strategy which prioritises fair fine grid
 * splits over an "efficient" tree decomposition. Consult a discussion of
 * splitting variants and constraints in peano4::grid::Spacetree::isCellTopDownSplitCandidate()
 * and  peano4::grid::Spacetree::isCellBottomUpSplitCandidate(),
 * peano4::grid::Spacetree::splitOrJoinCell() and notably the general
 * @ref page_peano_domain_decomposition "domain decomposition overview" for the
 * rationale.
 *
 * @image html SpreadOut.png
 *
 * The picture is generated from SpreadOut.dot via
 *
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 * dot -Tpng -Gdpi=110 SpreadOut.dot -o SpreadOut.png
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 *
 *
 * ## When does the strategy split?
 *
 * In each sweep, it checks two conditions (see getNumberOfTreesPerRank()):
 *
 * 1. The mesh is stable, i.e. no vertex is refining and no refinement has
 *    been triggered anywhere in the last sweep. Then the strategy splits
 *    as aggressively as the minimal tree size permits, even if this leaves
 *    cores idle.
 * 2. The mesh is not stable yet, but already holds at least
 *    minTreeSize x (trees per rank) x (ranks) cells. Then it splits right
 *    away, while the mesh continues to grow. All trees then keep refining
 *    on their own, so the initial split is only a rough decomposition.
 *
 * Trees per rank are the minimum of the number of threads and
 * Configuration::getMaxLocalTreesPerRank().
 *
 *
 * ## Example
 *
 * A regular mesh of @f$ 27 \times 27 @f$ cells (729 cells) on one rank with
 * four threads. The mesh is stable, so the strategy cuts the mesh into
 * four parts:
 *
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 *   sweep 1..n (mesh grows)       sweep n+1 (mesh stable)         afterwards
 *   tree 0 [ 9 | 81 | 729 ]  -->  tree 0 splits three times  -->  tree 0: 183 cells
 *                                 (182 cells each)                tree 1: 182 cells
 *                                                                 tree 2: 182 cells
 *                                                                 tree 3: 182 cells
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 *
 * With two ranks of four threads, rank 0 forks off seven splits: three stay
 * on rank 0, four go to rank 1. The remainder of the integer division is
 * spread over the first splits rather than dumped on tree 0.
 *
 * This is the same decomposition that the enumerated splits of strategies::Hardcoded
 * produce for  {0,0,0}, {182,182,182}, {0,0,0}.
 *
 *
 * ## Constraints
 *
 * - The strategy always splits tree 0 on the global master. It therefore
 *   assumes that it is the only strategy that has split anything before
 *   (assertion: one local tree).
 * - All ranks other than rank 0 switch to State::Stagnation in their first
 *   sweep: their trees are created by rank 0.
 * - The split mode comes from Configuration::getMode().
 */
class toolbox::loadbalancing::strategies::SpreadOut: public toolbox::loadbalancing::AbstractLoadBalancing {
  public:
    SpreadOut(
      Configuration* configuration = new DefaultConfiguration(),
      CostMetrics*   costMetrics   = new toolbox::loadbalancing::metrics::CellCount()
    );
    virtual ~SpreadOut();

    virtual void finishStep() override;

  private:
    static tarch::logging::Log  _log;

    /**
     * Return 0 if the load balancing should not split (yet) and otherwise
     * return number of splits required.
     *
     * There are two reasons to split:
     *
     * - The mesh is stable, i.e. the grid statistics of
     *   peano4::parallel::SpacetreeSet::getGridStatistics() report that no
     *   vertex has been refined and no refinement has been triggered in the
     *   most recent traversal. In this case, we split up as aggressively as
     *   the minimal tree size permits, even if we cannot keep all cores busy.
     *   As the grid statistics are reduced over all ranks, all ranks agree
     *   on this criterion.
     * - The mesh is already big enough to give every core on every rank a
     *   tree of at least the minimal tree size.
     */
    int getNumberOfTreesPerRank() const;

    void updateLoadBalancing();

    void triggerSplit( int numberOfCells, int targetRank );
};

