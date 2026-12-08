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
      class RecursiveBipartition;
    }
  }
}


/**
 * Recursive load balancing mimicking the behaviour of the guided partitioning in OpenMP
 *
 * This is one of the simplest load balancing strategies one can think about.
 * Per mesh sweep, each rank takes its heaviest tree and, if this tree is
 * large enough, cuts it in two halves: one half stays, the other half goes
 * into a new tree. The new tree (on the same rank or on the lightest rank,
 * depending on the state) may in turn be split in a later sweep. The decomposition
 * therefore grows like a binary tree: 1, 2, 4, 8, ... trees.
 *
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 *   sweep 1          sweep 2          sweep 3          sweep 4
 *   tree 0 [ 800 ]   tree 0 [ 400 ]   tree 0 [ 400 ]   tree 0 [ 200 ]
 *                    tree 1 [ 400 ]   tree 1 [ 200 ]   tree 1 [ 200 ]
 *                                     tree 2 [ 200 ]   tree 2 [ 200 ]
 *                                                      tree 3 [ 200 ]
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 *
 * (Cell counts per tree on one rank; every sweep splits the heaviest tree
 * of the rank in two halves and at most one tree per rank is split per sweep.
 * The splitting stops once the maximum number of trees per rank or the
 * minimal tree size is reached.)
 *
 * We try to mimic the behaviour of OpenMP's guided scheduling: We determine
 * the maximum number vs the minimum number of unrefined inner cells within a
 * check set. If the ratio between the two is worse than the balancing
 * threshold (Configuration::getWorstCaseBalancingRatio()), we split the
 * maximum tree into two parts.
 *
 * This strategy is often used "late" throughout the grid construction. We can
 * phrase it the other way round: As it is an incremental strategy, we have to
 * assume that even a dynamically constructed grid is well ahead of this
 * balancing. So we split aggressively, top-down here. Consult a discussion of
 * splitting variants and constraints in peano4::grid::Spacetree::isCellTopDownSplitCandidate()
 * and  peano4::grid::Spacetree::isCellBottomUpSplitCandidate(),
 * peano4::grid::Spacetree::splitOrJoinCell() and the general
 * @ref page_peano_domain_decomposition "domain decomposition overview".
 *
 * The splitting stops, once we have met the maximum number of trees on a node
 * (or cannot split anymore).
 *
 * @image html RecursiveBipartition.png
 *
 * The picture is generated from RecursiveBipartition.dot via
 *
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 * dot -Tpng -Gdpi=110 RecursiveBipartition.dot -o RecursiveBipartition.png
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 *
 *
 * ## States
 *
 * The strategy is a state machine. At the end of each sweep it first acts
 * according to its current state, and then it picks the state for the next
 * sweep (updateState()). The first matching rule wins:
 *
 * | Condition | Next state | Action in that sweep |
 * |---|---|---|
 * | some rank hosts no tree | State::InterRankDistribution | split heaviest local tree, half of its cells to the lightest rank |
 * | inter-rank balance is bad, and it is this rank's turn (round-robin token) | State::InterRankBalancing | same, if the tree is not blacklisted |
 * | intra-rank balance is bad (one tree, or max/min cost ratio too big) | State::IntraRankBalancing | split heaviest local tree, half of its cells to a new tree on this rank |
 * | otherwise | State::WaitForRoundRobinToken | nothing; token moves on to the next rank |
 *
 * A split only takes place if the tree is not on the blacklist (see Blacklist), holds more
 * than Configuration::getMinTreeSize() cells and the new tree fits into the
 * memory that is left. The new tree receives
 * max(cells/2, min tree size) cells.
 *
 * The round-robin token ensures that not all ranks fork off to the same
 * "victim" rank in the same sweep.
 *
 *
 * ## Strengths and weaknesses
 *
 * + Reacts to load changes: it keeps splitting heavy trees throughout the run.
 * + Works with any CostMetrics.
 * - Never joins trees, i.e. it cannot undo a split if the mesh coarsens.
 * - Recursive splitting yields deep tree topologies. These can conflict with
 *   some domain split-up constraints (the logical tree depth is bounded by the
 *   depth of the spacetree). SplitOversizedTree avoids this.
 */
class toolbox::loadbalancing::strategies::RecursiveBipartition: public toolbox::loadbalancing::AbstractLoadBalancing {
  public:
    /**
     * Set up recursive subdivision
     *
     * The ownership of the pointer goes over to the recursive subdivision
     * instance, i.e. you don't have to delete the passed object.
     *
     * The strategy is enabled by default, i.e. it starts in
     * State::InterRankDistribution like the other strategies of the
     * toolbox. Earlier versions started in State::SwitchedOff, so the
     * strategy never split anything unless user code explicitly called
     * enable(true). Call enable(false) if you want to switch it off.
     */
    RecursiveBipartition(Configuration* configuration = new DefaultConfiguration(), CostMetrics*   costMetrics = new toolbox::loadbalancing::metrics::CellCount() );
    virtual ~RecursiveBipartition();

    /**
     * Triggers actual load balancing data exchange, triggers rebalancing, and
     * dumps statistics.
     *
     * ## Spread equally
     *
     * This step is usually called early throughout the grid construction. At
     * this point, we want to bring in ranks as soon as possible. However, it
     * is very unlikely that the grid at that point will allow us to balance
     * properly. We will likely have something like 27 cells for 8 ranks. With
     * integer arithmetics, we would now get 3 cells per rank with the
     * remainder of cells remaining on rank 0. This is not a big issue for
     * small meshes, but for large meshes even a tiny overloading of rank 0 can
     * result in an out-of-memory situation. I therefore have this module
     * increment within the for loop such that module imbalances are at least
     * spread out.
     */
    virtual void finishStep() override;

    /**
     * I need the stats here mainly for debugging purposes. The load balancing
     * alread dumps information per time step. This routine however is more
     * elaborate/detailed and not used by default.
     */
    virtual std::string toString() const override;

  private:
    static tarch::logging::Log  _log;

    /**
     * If it equals the rank, then we are allowed to do something
     *
     * @see updateState()
     */
    int _roundRobinToken;

    /**
     * Wrapper around the spacetree set which also updates the blacklist.
     *
     * ## Rationale
     *
     * I originally wanted to add an assertion
     *
     *       assertionEquals(_stepsToWaitForNextLoadBalancingDecision,0);
     *
     * which is correct for the very first split. However, if a tree splits
     * multiple times, then the first split will set this counter to something
     * greater to 0 and therefore the assertion will fail for the next split.
     * So I removed this statement.
     *
     *
     */
    void triggerSplit( int sourceTree, int numberOfCells, int targetRank );

    /**
     * <h2> Init has-spread-over-all-ranks flag </h2>
     *
     * By the time we construct the load balancing, we often haven't
     * initialised the MPI environment properly yet. At least, I don't want
     * to rely on this. Therefore, I set _hasSpreadOutOverAllRanks to false
     * by default, and then make updateGlobalView() set it to true for the
     * non-0 rank. The 0-rank case is covered anyway.
     *
     * <h2> Round-robin balancing </h2>
     *
     * I test my load balancing typically first with a rather regular grid.
     * What happens here is that the grid is decomposed and one or two ranks
     * are slightly "too light". All the others identify a rank to which
     * they could outsource cells and then all outsource to the same ranks
     * at the same time. To avoid this, I introduce a round-robin token such
     * that only one rank at a time does balance in-between ranks (the other
     * types of lb are not affected). This way, it cannot happen that a high
     * number of ranks all outsource cells to the same ''victim'' in one
     * rush.
     *
     * <h2> Stagnation </h2>
     *
     * Weird things can happen with our greedy approach: We might have three
     * heavy trees on our rank which all cover regions that cannot be forked
     * further (as they have already children or cover boundaries or some 
     * AMR regions). In this case, it might happen that we rotate through: We
     * ask tree 1 to split, then tree 2, then 3. Once the split of 3 has 
     * finished (unsuccessfully), 1 has already left the blacklist. We end up
     * with a cycle.
     *
     * Therefore, we increase the time how long a tree stays on the blacklist
     * everytime the maximum tree weight has not changed. This way, we avoid
     * the rotations.
     *
     * If everybody is on the blacklist, then we have obviously tried to 
     * split every tree and it did not really work, so we would like to split 
     * further, but we have run into a stagnation.
     */
    void updateState();

    /**
     * Core actions where we take the action and translate it into action -
     * what a pun.
     *
     * Please call this routine before you invoke updateState().
     */
    void updateLoadBalancing();
};



