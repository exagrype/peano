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
      class SpreadOutOnceGridStagnates;
    }
  }
}





/**
 * Spread out once the mesh has stopped changing
 *
 * Like SpreadOut, this strategy cuts the tree of rank 0 into
 * (ranks x trees per rank) parts of (nearly) the same size in one rush, and
 * then switches into State::Stagnation for good. The difference: SpreadOut
 * may split while the mesh still grows, as soon as the mesh holds enough
 * cells for all cores. This strategy never does. It waits until the mesh is
 * stable, i.e. until no vertex is refining and no refinement has been
 * triggered anywhere in the most recent sweep.
 *
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 *   mesh grows, grows, grows ...      mesh stable          afterwards
 *   tree 0 [ ... ]  (no splits)  -->  one rush of splits -->  ranks x trees per rank trees
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 *
 * That makes the decomposition exact for the final mesh of the setup: the
 * parts have equal cell counts as the mesh is no longer changing while the
 * splits take effect. The price is that the mesh construction runs on one
 * tree (on one core) until it has terminated. For adaptive meshes that keep
 * refining throughout the simulation, the strategy never splits.
 *
 * Splits are always BottomUp, independent of the mode of the configuration. We
 * therefore get exactly the requested number of cells per tree.
 *
 * The routine tries to get as many cores/ranks in as possible. Consult a discussion of
 * splitting variants and constraints in peano4::grid::Spacetree::isCellTopDownSplitCandidate()
 * and  peano4::grid::Spacetree::isCellBottomUpSplitCandidate(),
 * peano4::grid::Spacetree::splitOrJoinCell() and notably the general
 * @ref page_peano_domain_decomposition "domain decomposition overview" for the
 * rationale.
 *
 * @image html SpreadOutOnceGridStagnates.png
 *
 * The picture is generated from SpreadOutOnceGridStagnates.dot via
 *
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 * dot -Tpng -Gdpi=110 SpreadOutOnceGridStagnates.dot -o SpreadOutOnceGridStagnates.png
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 *
 *
 * ## Number of trees
 *
 * Per rank, the strategy creates the minimum of
 *
 * - the number of threads (capped by Configuration::getMaxLocalTreesPerRank()),
 *   and
 * - the number of trees which still hold at least Configuration::getMinTreeSize()
 *   cells each (at least one).
 *
 * Example: a stable mesh of 729 cells, one rank, eight threads, minimum tree size
 * 200. Eight threads would give 91 cells per tree, but only 729/200 = 3 trees
 * fulfil the minimum size, so the strategy cuts the mesh into three parts of
 * 243 cells.
 *
 *
 * ## Comparison with other strategies
 *
 * | Strategy | splits while mesh grows | exact cell counts | reacts to imbalance |
 * |---|---|---|---|
 * | SpreadOut | yes, once big enough | only if mesh is stable | no |
 * | SpreadOutOnceGridStagnates | no | yes | no |
 * | SpreadOutHierarchically | yes, in two phases | no | no |
 * | strategies::Hardcoded | once mesh is stable (or mesh width reached) | yes | no |
 */
class toolbox::loadbalancing::strategies::SpreadOutOnceGridStagnates: public toolbox::loadbalancing::AbstractLoadBalancing {
  public:
    SpreadOutOnceGridStagnates(Configuration* configuration = new DefaultConfiguration(), CostMetrics*   costMetrics = new toolbox::loadbalancing::metrics::CellCount() );
    virtual ~SpreadOutOnceGridStagnates() override = default;

    virtual void finishStep() override;
  private:
    static tarch::logging::Log  _log;

    /**
     * Return 0 if the load balancing should not split (yet) and otherwise
     * return number of splits required.
     *
     * The strategy only splits once the grid has stagnated, i.e. once the
     * grid statistics of peano4::parallel::SpacetreeSet::getGridStatistics()
     * report that no vertex has been refined and no refinement has been
     * triggered in the most recent traversal. As these statistics are
     * reduced over all ranks, all ranks agree on this criterion.
     */
    int getNumberOfTreesPerRank() const;

    void updateLoadBalancing();

    void triggerSplit( int numberOfCells, int targetRank );
};

