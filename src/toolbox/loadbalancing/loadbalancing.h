// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "toolbox/loadbalancing/metrics/CellCount.h"
#include "toolbox/loadbalancing/metrics/CustomCellWeight.h"

/**
 * @page toolbox_loadbalancing Load Balancing (Domain Decomposition)
 *
 * <!-- Add this one for href links to subitems -->
 * \tableofcontents
 *
 * Suite of generic load balancing algorithms (strategies) for Peano 4 including preprocessing and visualisation tools. 
 *
 * All load balancing strategies have one simple purpose: They invoke
 * @ref peano4::parallel::SpacetreeSet::split() at the right point with appropriate parameters. That is, Peano
 * does not offer any built-in load balancing in itself. Instead, it requires the
 * user to call split() at one point and hence to trigger the domain
 * decomposition. 
 *
 * In practice, it makes limited sense if each and every user writes their own 
 * load balancing. We quickly would end up with redundant implementations. Many
 * load balancing strategies also are quite generic. This toolbox hence  
 * provides off-the-shelf load balancing. It also offers pre- and
 * postprocessing tools.
 * 
 * Still, you have to add calls to this toolbox to your code, and the chosen 
 * load balancing strategy might in return need additional settings and 
 * information. These are details. At the end of the day, the workflow 
 * always reads the same:
 *
 * - You tell Peano to run through the mesh.
 * - Every now and then, you invoke the load balancing toolbox which might,
 *   hidden away from you, trigger rebalancing.
 * - You continue to invoke mesh traversals, and these will then somehow
 *   realise additional splits (as well as joins).
 * 
 *
 * ## Off-the-shelf load balancing strategies
 *
 * The @ref toolbox::loadbalancing::strategies namespace hosts various primitive strategies, but you
 * can combine them into more sophisticated cascade of load balancing
 * schemes. You find examples for such cascades in the namespace
 * @ref toolbox::loadbalancing::strategies::cascade.
 *
 *
 * ## Usage through Python API
 *
 * Many extensions, such as ExaHyPE 2, not only use the load balancing
 * toolbox, they also offer a tailored load balancing configuration/interface,
 * i.e. they provide means for users to employ the toolbox without interfering
 * with the main functions or calling the load balancing manually.
 *
 * - See more on how to @ref page_exahype_domain-decomposition "configure load balancing within ExaHyPE 2".
 * - There's a dedicated page on @ref exaparty_parallelisation "the parallelisation aspects within ExaParty".
 *
 *
 * The off-the-shelf strategies are documented in @ref toolbox::loadbalancing::strategies.
 *
 *
 * ## Implementation remarks
 *
 * The toolbox's strategies typically have a
 *
 * - blacklist (@ref toolbox::loadbalancing::Blacklist)
 * - configuration (@ref toolbox::loadbalancing::Configuration)
 * - cost metrics (@ref toolbox::loadbalancing::CostMetrics)
 * - state (@ref toolbox::loadbalancing::State)
 * - statistics (@ref toolbox::loadbalancing::Statistics)
 *
 * These are generic properties modelled as attributes of toolbox::loadbalancing::AbstractLoadBalancing.
 * Each attribute is in turn a class of its own. They have all different jobs.
 * Please consult the individual class documentations for further details.
 *
 *
 * ## Rebalancing, joins and AMR
 *
 * Peano does not support rebalancing with joins. That is, once a domain is
 * split into two parts, the cuts in-between these parts will stay there
 * forever. Almost. If a domain A splits into A and B, and if B degenerates,
 * i.e. hosts exclusively unrefined cells, then B can be instructed to join
 * A again.
 *
 * This strict commitments to tree-like joins and forks makes the
 * implementation easier - notably in a multiscale context. You can still
 * oversubscribe the threads, i.e. create more logical subpartitions than
 * threads, and hence mimic diffusion-based load balancing for example.
 *
 * Dynamic AMR is no problem for the domain decomposition. That is, a refined
 * region can ripple or propagate through a domain cut. However, Peano will
 * never deploy a cell to another tree if that cell hosts a hanging vertex
 * and its parent cell is not deployed to the same tree, too. This constrains
 * notably the SFC-based bottom-up splitting. You might encounter situations
 * where the AMR effectively "stops" the SFC decomposition from adding further
 * cells to a new domain. The reason for this policy is that the tracking of
 * multiscale data consistency between hanging nodes on different trees
 * otherwise becomes unmanageable hard.
 *
 *
 * ## Visualising and understanding the domain decomposition
 *
 * The toolbox ships scripts to plot the load distribution and to inspect the
 * trees in Paraview. They are described on the page
 * @ref page_toolbox_loadbalancing_api_postprocessing "Postprocessing and visualisation".
 *
 *
 * ## Further readings
 *
 * - @ref toolbox::loadbalancing::strategies
 * - @ref toolbox::loadbalancing::strategies::cascade
 * - @subpage page_toolbox_loadbalancing_offline
 * - @subpage page_toolbox_loadbalancing_api_postprocessing
 * - @ref tutorials_exahype2_35_offline-load-balancing (tutorial)
 * - @ref page_peano_domain_decomposition (implementation in Peano)
 */
namespace toolbox {
  /**
   * @namespace toolbox::loadbalancing
   *
   * The namespace hosts some generic utilities, it hosts a statistics class
   * (Statistics) and the Blacklist, and it finally hosts a few core load
   * balancing classes. They are rather primitive. You can construct more
   * sophisticated load balancing schemes from there by combining simple
   * schemes via a Cascade, e.g.
   */
  namespace loadbalancing {
    /**
     * Dump the stats of the lb to the terminal (info device). It is invoked
     * around once per time step/grid sweep and runs through all the spacetrees
     * held on this particular rank.
     */
    void dumpStatistics();

    /**
     * This is a helper routine which is used by ExaHyPE's default main for
     * for example. It is never used by the actual load balancing at the
     * moment.
     *
     * @return -1 if there is no local tree yet
     */
    int getWeightOfHeaviestLocalSpacetree();
  }
}

/**
 * @namespace toolbox::loadbalancing::strategies
 *
 * Overview over some pre-manufactured load balancing strategies. Combine them into
 * cascades (see toolbox::loadbalancing::strategies::cascade) if one primitive
 * strategy does not suffice.
 *
 * - toolbox::loadbalancing::strategies::Hardcoded Don't do any analysis but hand out the
 *   partitioning instructions following a rulebook. This version allows you
 *   to create a reproducible load balancing scheme or to manually determine
 *   the splitting.
 *   \n
 *   Offline helpers (see @ref page_toolbox_loadbalancing_offline) yield an
 *   enumerated list of splits, i.e. four lists splittingTrees, numberOfCells,
 *   subTrees (subtree ids) and bottomUpFlags, where entry k describes the kth
 *   split. The strategy itself decides when to issue the kth split.
 *   Interpretation:
 *   - splittingTrees = unique parent subtree id for all introduced cells of the split,
 *     or 0 if ambiguous.
 *   - numberOfCells = number of cells that switch ownership across a parent–child
 *     edge (child is target subtree, parent exists and has a different subtree id). For level 0,
 *     it is the number of cells on level 0 that already belong to the target subtree.
 *   - subTrees = subtree identifiers (not MPI ranks); you must map them to destinationRanks for
 *     the Hardcoded constructor.
 *   - bottomUpFlags = whether the split is a bottom-up or top-down split.
 * - toolbox::loadbalancing::strategies::SpreadOut Ensure that, if the problem is large
 *   enough, each thread on each rank gets one partition.
 * - toolbox::loadbalancing::strategies::SpreadOutHierarchically This strategy is very
 *   similar to toolbox::loadbalancing::strategies::SpreadOut, but is spreads out in two
 *   phases. First, the strategy tries to give each rank a partition. From
 *   thereon, each rank tries to give each of its threads one partition.
 * - toolbox::loadbalancing::strategies::RecursiveBipartition As the name suggests, the
 *   load balancing tries to identify oversized partitions and then splits
 *   these guys into two.
 */
namespace toolbox {
  namespace loadbalancing {
    namespace strategies {}
  }
}
