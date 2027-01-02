// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once


#include "tarch/logging/Log.h"
#include "tarch/multicore/multicore.h"
#include "tarch/multicore/Task.h"
#include "tarch/multicore/taskfusion/taskfusion.h"


namespace tarch {
  namespace multicore {
    namespace taskfusion {
      class LogReadyTask;
      class ProcesseOneReadyTask;
      struct FusableTasksQueue;
    }
  }
}


/**
 * Process one ready tasks
 *
 * @see ProcessSetOfReadyTasks for further implementation remarks
 * @see FusionImplementation::ProducerConsumerTaskSequence for context
 */
class tarch::multicore::taskfusion::ProcessOneReadyTask: public tarch::multicore::Task {
  private:
    FusableTasksQueue& _taskQueue;
    const TaskNumber   _taskNumber;

    static tarch::logging::Log  _log;

    /**
     * Counts the fused tasks which ran on their own, i.e. not within a batch
     *
     * We run a task on its own when we drain the fusion queues, and with the
     * EagerConsumerTasks strategy if a successor waits for it. If this counter
     * is high compared to the total number of fusable tasks, the fusion is not
     * really efficient.
     */
    static const std::string    ProcessOneReadyTaskFromFusableTasksStatisticsIdentifier;

  public:
    /**
     * Construct task
     *
     */
    ProcessOneReadyTask(
      TaskNumber          taskNumber,
      FusableTasksQueue&  taskQueue
    );

    /**
     * Run the task
     *
     * Runs the task with taskNumber if it is still in the queue. If a batch
     * or another instance has taken it, the routine returns immediately: The
     * successors of the task are parked in tarch::multicore::taskfusion and
     * are released once it has finished, i.e. nobody has to wait here.
     */
    virtual void run() override;
};

