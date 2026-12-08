// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once


#include "tarch/logging/Log.h"
#include "toolbox/loadbalancing/AbstractLoadBalancing.h"
#include "toolbox/loadbalancing/loadbalancing.h"


namespace toolbox {
  namespace loadbalancing {
    namespace strategies {
      class NoLoadBalancing;
    } // namespace strategies
  }   // namespace loadbalancing
} // namespace toolbox


/**
 * No load balancing
 *
 * A dummy that you can use if you want to have a class around with a proper
 * load balancing signature. It never splits and never joins a tree: the
 * decomposition stays whatever it is, i.e. one tree on rank 0 unless another
 * mechanism (such as strategies::Hardcoded in a different load balancing
 * object) changes it.
 *
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 *   before:  tree 0 [ all cells ]       after any number of sweeps:
 *   rank 0                              tree 0 [ all cells ]   (unchanged)
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 *
 * The strategy is switched off right from the start (State::SwitchedOff),
 * enable(true) is ignored, and hasStagnated() holds immediately. Within a
 * cascade (strategies::cascade::Cascade), it therefore hands over to the next
 * strategy in the very first sweep.
 *
 * Use it to
 *
 * - run a code serially, i.e. as a baseline against which you measure the
 *   speedup of the other strategies;
 * - plug a load balancing object into code that insists on one, while the
 *   decomposition is realised by other means (a fixed decomposition,
 *   manual calls of peano4::parallel::SpacetreeSet::split());
 * - switch off load balancing for debugging without removing the object.
 */
class toolbox::loadbalancing::strategies::NoLoadBalancing: public toolbox::loadbalancing::AbstractLoadBalancing {
public:
  /**
   * Delegate to other constructor with nullptr arguments, as configuration
   * does not matter anyway.
   */
  NoLoadBalancing();

  /**
   * Only there to be compatible with other classes.
   *
   * The important detail here is that the load balancing is switched off
   * right from the start.
   */
  NoLoadBalancing(Configuration* configuration, CostMetrics* costMetrics);


  virtual ~NoLoadBalancing() = default;

  /**
   * Finish a mesh sweep
   *
   * This only updates the statistics, the cost metrics and the blacklist, and
   * dumps the statistics. It never triggers a split or a join.
   */
  virtual void finishStep() override;

  /**
   * You cannot enable the no load balancing. This routine therefore sets
   * value to false and calls the superclass.
   */
  virtual void enable(bool value) override;
};
