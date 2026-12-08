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
      class SpreadOutHierarchically;
    }
  }
}


/**
 * Spread out hierarchically: first over the ranks, then over the threads
 *
 * First give each rank one tree, and then make each rank fork out once more
 * such that each thread gets one tree. After that, the strategy switches into
 * stagnation. In contrast to SpreadOut, the two levels are separate phases,
 * and each rank takes care of its own threads. The per-rank phase therefore
 * works on the (smaller) tree that the rank has received, and the strategy
 * never asks rank 0 to create all trees of all ranks.
 *
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 *   InterRankDistribution              IntraRankDistribution                  Stagnation
 *   rank 0: tree 0 [ all ]             rank 0: tree 0 | tree 1 | tree 2       (nothing happens)
 *   rank 1: -                    -->   rank 1: tree 3 | tree 4 | tree 5   -->
 *   (rank 0 splits once per rank)      (each rank splits its heaviest tree)
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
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
 * @image html SpreadOutHierarchically.png
 *
 * The picture is generated from SpreadOutHierarchically.dot via
 *
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 * dot -Tpng -Gdpi=110 SpreadOutHierarchically.dot -o SpreadOutHierarchically.png
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 *
 *
 * ## Phases
 *
 * - **InterRankDistribution.** Only the global master acts. Once the mesh holds
 *   at least minTreeSize x ranks cells (so that each rank gets a worthwhile
 *   tree), rank 0 splits tree 0 once per other rank. All parts have the same
 *   number of cells; the remainder is distributed over the first ranks. The
 *   phase ends as soon as there is more than one tree globally (or if
 *   there is only one rank, at once).
 * - **IntraRankDistribution.** Every rank waits until its tree holds at least
 *   minTreeSize x min(threads, max trees per rank) cells. Then it splits its heaviest local
 *   tree into min(threads, max trees per rank) trees, subject to the minimal
 *   tree size and, if the configuration asks for it
 *   (Configuration::makeSplitDependOnMemory()), to the memory that is left.
 *   The phase ends as soon as the rank hosts more than one tree, or
 *   immediately if the rank has only one thread.
 * - **Stagnation.** Nothing happens anymore. hasStagnated() holds.
 *
 * After each split, the strategy pauses for three sweeps
 * (_stepsToWaitForNextLoadBalancingDecision) so that the new trees can
 * take over their cells before the next decision is made.
 *
 * Each rank takes the decision on its own, i.e. the strategy does not
 * synchronise ranks for the second phase. Ranks therefore enter
 * the second phase at different times if the mesh reaches them at different
 * times.
 */
class toolbox::loadbalancing::strategies::SpreadOutHierarchically: public toolbox::loadbalancing::AbstractLoadBalancing {
  public:
    /**
     * @see getAction()
     */
    enum class Action {
      /**
       * Required for the strategy.
       */
      Unspecified,
      None,
      SpreadEquallyOverAllRanks,
      SpreadEquallyOverAllThreads
    };

    static std::string toString( Action action );

    SpreadOutHierarchically(Configuration* configuration = new DefaultConfiguration(), CostMetrics*   costMetrics = new toolbox::loadbalancing::metrics::CellCount());
    virtual ~SpreadOutHierarchically();

    virtual void finishStep() override;

  private:
    static tarch::logging::Log  _log;

    int _stepsToWaitForNextLoadBalancingDecision;

    void updateState();
    void updateLoadBalancing();
    void triggerSplit( int numberOfCells, int targetRank );
    Action getAction() const;
    int getNumberOfSplitsOnLocalRank() const;
};

