#include "ProcessSetOfReadyTasks.h"
#include "FusableTasksQueue.h"

#include "tarch/Assertions.h"
#include "tarch/multicore/Lock.h"
#include "tarch/logging/Statistics.h"
#include "tarch/multicore/Core.h"

#include <tuple>


tarch::logging::Log tarch::multicore::taskfusion::ProcessSetOfReadyTasks::_log( "tarch::multicore::taskfusion::ProcessSetOfReadyTasks" );
const std::string tarch::multicore::taskfusion::ProcessSetOfReadyTasks::ProcessFusedTasksStatisticsIdentifier = "tarch::multicore::taskfusion::ProcessSetOfReadyTasks::ProcessFusedTasksStatisticsIdentifier";


tarch::multicore::taskfusion::ProcessSetOfReadyTasks::ProcessSetOfReadyTasks(
  TaskNumber          taskNumber,
  FusableTasksQueue&  taskQueue
):
  Task(DontFuse,DefaultPriority),
  _taskQueue( taskQueue ),
  _taskNumber(taskNumber) {}


void tarch::multicore::taskfusion::ProcessSetOfReadyTasks::run() {
  const bool requestedTask = _taskNumber!=FusableTasksQueue::AnyTask;
  if ( not requestedTask and _taskQueue.getNumberOfReadyTasks()==0 ) {
    return;
  }

  tarch::multicore::orchestration::Strategy::FuseInstruction instruction = tarch::multicore::getOrchestration().fuse(_taskQueue.getType());
  assertion( instruction.minTasks>=1 );
  assertion( instruction.maxTasks>=1 );

  TaskNumber firstTaskNumber = _taskNumber;
  Task*      firstTask       = nullptr;

  if (requestedTask) {
    firstTask = _taskQueue.extractReadyTask(_taskNumber, _taskNumber);
    if (firstTask==nullptr) {
      return;
    }
  }

  const int  readyTasks    = _taskQueue.getNumberOfReadyTasks() + (requestedTask ? 1 : 0);
  const bool triggerFusion = instruction.minTasks<=readyTasks;

  _taskQueue.updateTaskFusionProbabilities(triggerFusion);

  if (not requestedTask) {
    if (not triggerFusion) {
      return;
    }
    std::tie(firstTaskNumber, firstTask) = _taskQueue.extractFirstReadyTask(_taskNumber);
    if (firstTask==nullptr) {
      return;
    }
  }

  std::vector< Task* >      extractedTaskPointers;
  std::vector< TaskNumber > extractedTaskNumbers = {firstTaskNumber};

  while (triggerFusion and static_cast<int>(extractedTaskNumbers.size())<instruction.maxTasks) {
    auto [taskNumber, task] = _taskQueue.extractFirstReadyTask(_taskNumber);
    if (task==nullptr) {
      break;
    }
    extractedTaskNumbers.push_back( taskNumber );
    extractedTaskPointers.push_back( task );
  }

  tarch::logging::Statistics::getInstance().log(ProcessFusedTasksStatisticsIdentifier + "(" + std::to_string(_taskQueue.getType()) + ")", extractedTaskNumbers.size(), true);
  processFusedTask(firstTask, extractedTaskPointers, instruction.device);

  _taskQueue.runningTasksFinished( extractedTaskNumbers );
}


void tarch::multicore::taskfusion::ProcessSetOfReadyTasks::processFusedTask(Task* myTask, const std::vector<tarch::multicore::Task*>& tasksOfSameType, int device) {
  myTask->fuse(tasksOfSameType, device);
  for (auto& p: tasksOfSameType) {
    delete p;
  }
  delete myTask;
}


tarch::multicore::TaskNumber tarch::multicore::taskfusion::ProcessSetOfReadyTasks::getNumber() const {
  return _taskNumber;
}
