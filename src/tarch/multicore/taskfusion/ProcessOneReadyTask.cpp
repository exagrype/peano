#include "FusableTasksQueue.h"
#include "ProcessOneReadyTask.h"

#include "tarch/Assertions.h"
#include "tarch/multicore/Lock.h"
#include "tarch/logging/Statistics.h"
#include "tarch/multicore/Core.h"


tarch::logging::Log tarch::multicore::taskfusion::ProcessOneReadyTask::_log( "tarch::multicore::taskfusion::ProcessOneReadyTask" );
const std::string   tarch::multicore::taskfusion::ProcessOneReadyTask::ProcessOneReadyTaskFromFusableTasksStatisticsIdentifier( "tarch::multicore::taskfusion::ProcessOneReadyTask::ProcessOneReadyTaskFromFusableTasksStatisticsIdentifier" );


tarch::multicore::taskfusion::ProcessOneReadyTask::ProcessOneReadyTask(
  TaskNumber          taskNumber,
  FusableTasksQueue&  taskQueue
):
  Task(DontFuse,DefaultPriority),
  _taskQueue(taskQueue),
  _taskNumber(taskNumber) {
  assertion( _taskNumber!=tarch::multicore::taskfusion::FusableTasksQueue::AnyTask );
}


void tarch::multicore::taskfusion::ProcessOneReadyTask::run() {
  Task* task = _taskQueue.extractReadyTask( _taskNumber, _taskNumber );

  if ( task!=nullptr ) {
    ::tarch::logging::Statistics::getInstance().inc(ProcessOneReadyTaskFromFusableTasksStatisticsIdentifier + "(" + std::to_string(_taskQueue.getType()) + ")", 1, false, true);

    logDebug( "run()", "task " << _taskNumber << " is ready, i.e. not running yet. Execute it manually" );

    task->run();

    delete task;

    _taskQueue.runningTaskFinished(_taskNumber);
  }
  else {
    // Someone else has taken the task, i.e. its successors are their business
    _taskQueue.updateTaskFusionProbabilities(false);
  }
}
