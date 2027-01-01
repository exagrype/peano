// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "Strategy.h"

namespace tarch {
  namespace multicore {
    namespace orchestration {
      class Hardcoded;
    } // namespace orchestration
  }   // namespace multicore
} // namespace tarch


/**
 * A hard coded strategy how to handle tasks and task fusion
 *
 * This hardcoded variant can be used to realise a few standard tasking
 * patterns. As trivial example, it allows us to switch off all tasking,
 * to map all tasks immediately onto one GPU device, or to fix the number
 * of tasks that are to be fused.
 *
 */
class tarch::multicore::orchestration::Hardcoded: public ::tarch::multicore::orchestration::Strategy {
  private:
    int  _minTasksToFuse;
    int  _maxTasksToFuse;
    int  _deviceForFusedTasks;
    int  _maxNestedConcurrency;
    FusionImplementation       _fusionImplementation;
    int                        _maxNumberOfHeldBackTasks;

  public:
    /**
     * If you want to use sole BSP, you effectively switch off the tasking.
     * Technically, this is realised by a strategy which enqueues all tasks
     * that are spawned into the pending task queue. No tasks are handed
     * over to the actual back-end. Therefore, the tasks will be done
     * lazily upon demand within processPendingTasks().
     */
    static Hardcoded* createBSP();

    /**
     * Fall back to native tasking
     *
     * Native tasking means simply that we do not hold back any tasks but
     * immediately map them onto native tasks.
     */
    static Hardcoded* createNative();

    /**
     * Always fuse all tasks possible
     *
     * Create a strategy where tasks are always fused if possible given the
     * configuration constraints. This variant is very similar to
     * AllOnGPU, but it ties the fusion to one device rather than trying to
     * keep all devices busy in a round-robin fashion.
     *
     * @param numberOfTasksToFuse The remaining tasks(<numberOfTasksToFuse) will
     *   remain stuck in the background queue and will stay there until processed
     *   lazily.
     * @param targetDevice Non-negative number or tarch::multicore::Task::Host.
     * @param maxNumberOfHeldBackTasks See
     *   Strategy::getMaxNumberOfHeldBackTasks().
     */
    static Hardcoded* createFuseAll(
      int numberOfTasksToFuse, int targetDevice,
      int  maxNumberOfHeldBackTasks = Strategy::UnlimitedNumberOfHeldBackTasks
    );

    static constexpr int                       NoNestedParallelism = 1;

    /**
     * Construct hardcoded scheme
     *
     * Please read through @ref documentation_tarch_task_fusion_strategies for
     * some hints and remarks on the strategies.
     *
     * @param deviceForFusedTasks Use tarch::multicore::Task::Host if you do
     *   not intend to use GPUs
     * @param maxNestedConcurrency Pass in NoNestedParallelism if you don't
     *   want nested parallelism.
     */
    Hardcoded(
      int  minTasksToFuse,
      int  maxTasksToFuse,
      int  deviceForFusedTasks,
      int  maxNestedConcurrency,
      FusionImplementation fusionImplementation,
      int  maxNumberOfHeldBackTasks = Strategy::UnlimitedNumberOfHeldBackTasks
    );
    virtual ~Hardcoded() = default;

    virtual void            startBSPSection(int nestedParallelismLevel) override;
    virtual void            endBSPSection(int nestedParallelismLevel) override;
    virtual FuseInstruction fuse(int taskType) override;
    virtual ExecutionPolicy paralleliseForkJoinSection(int nestedParallelismLevel, int numberOfTasks, int taskType)
      override;

    virtual void updateFuseStatistics(
      int    taskType,
      int    queueSize,
      double averageNumberOfPendingReadyTasksPerProcessTaskExecution,
      double probabilityThatTaskIsCompleted
    ) override;

    virtual FusionImplementation getFusionImplementation() const override;

    virtual int getMaxNumberOfHeldBackTasks() const override;
};
