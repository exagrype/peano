#include "LogReadyTask.h"
#include "FusableTasksQueue.h"

#include "tarch/multicore/Lock.h"
#include "tarch/logging/Statistics.h"
#include "tarch/Assertions.h"


const std::string tarch::multicore::taskfusion::LogReadyTask::SubmitFusedTasksStatisticsIdentifier = "tarch::multicore::taskfusion::LogReadyTask::SubmitFusedTasksStatisticsIdentifier";
tarch::logging::Log tarch::multicore::taskfusion::LogReadyTask::_log( "tarch::multicore::taskfusion::LogReadyTask" );


tarch::multicore::taskfusion::LogReadyTask::LogReadyTask( Task* task, int taskNumber, FusableTasksQueue& taskQueue ):
  Task(DontFuse,DefaultPriority),
  _task(task),
  _taskNumber(taskNumber),
  _taskQueue(taskQueue) {
  assertion1( taskNumber>=0, taskNumber );
}


void tarch::multicore::taskfusion::LogReadyTask::run() {
  ::tarch::logging::Statistics::getInstance().inc(SubmitFusedTasksStatisticsIdentifier, 1, false, true);

  logDebug( "run(...)", "task of type " << _task->getTaskType() << " is now ready to run. Put into ready queue" );

  insertReadyTask(_task, _taskNumber, _taskQueue);
}


tarch::multicore::TaskNumber tarch::multicore::taskfusion::LogReadyTask::getNumber() const {
  return _taskNumber;
}
