#include "ProcessSetOfReadyTasks.h"
#include "taskfusion.h"

#include <algorithm>
#include <atomic>
#include <deque>
#include <list>
#include <memory>

#include "tarch/Assertions.h"

#include "tarch/multicore/multicore.h"
#include "tarch/multicore/Lock.h"
#include "tarch/multicore/MultiReadSingleWriteLock.h"
#include "tarch/multicore/MultiReadSingleWriteSemaphore.h"
#include "tarch/multicore/TaskEnumerator.h"

#include "tarch/logging/Statistics.h"
#include "tarch/logging/Log.h"

#include "tarch/la/ScalarOperations.h"

#include "LogReadyTask.h"
#include "FusableTasksQueue.h"
#include "ProcessSetOfReadyTasks.h"
#include "ProcessOneReadyTask.h"



namespace {
  /**
   * Map of task types onto queues
   *
   * See discussion in namespace documentation tarch::multicore::taskfusion
   * about this map and its thread access protection.
   */
  std::map<int, tarch::multicore::taskfusion::FusableTasksQueue*>     fusableTaskQueue;

  /**
   * Semaphore around fusableTaskQueue
   *
   * See discussion in namespace documentation tarch::multicore::taskfusion
   * about this map and its thread access protection.
   */
  tarch::multicore::MultiReadSingleWriteSemaphore  fusableTaskQueueMapSemaphore;

  tarch::logging::Log _log("tarch::multicore::taskfusion");

  using tarch::multicore::Task;
  using tarch::multicore::TaskNumber;
  using tarch::multicore::taskfusion::FusableTasksQueue;

  /**
   * One task which the native tasking does not know, i.e. a fused task which
   * has not finished, or a task parked behind such a task. All fields are
   * guarded by heldBackTasksSemaphore.
   */
  struct HeldBackTask {
    Task*                                         task;
    TaskNumber                                    number;
    std::set<TaskNumber>                          nativeDependencies;
    std::vector< std::shared_ptr<HeldBackTask> >  successors;
    int                                           missingPredecessors = 0;
    FusableTasksQueue*                            queue               = nullptr;
    bool                                          inQueue             = false;
    bool                                          hasHelper           = false;
    bool                                          retired             = false;
  };

  using HeldBackTaskPointer = std::shared_ptr<HeldBackTask>;

  /**
   * Held-back tasks with a number. A number can show up more than once if a
   * task is parked behind the task whose number it reuses. The oldest entry
   * comes first.
   */
  std::map<TaskNumber, std::deque<HeldBackTaskPointer> >  heldBackTasks;

  /**
   * Numbers of parked tasks which we have passed on to the native tasking and
   * which waitForReleasedTasks() has not waited for yet.
   */
  std::set<TaskNumber>  releasedTasks;

  tarch::multicore::BooleanSemaphore  heldBackTasksSemaphore;

  /**
   * Includes parked tasks without a number. Lets codes without fused tasks
   * skip the lock.
   */
  std::atomic<int>  numberOfHeldBackTasks{0};

  void release(HeldBackTaskPointer node);

  HeldBackTaskPointer findHeldBackTask(const Task* task, TaskNumber number) {
    if (number>=0 and numberOfHeldBackTasks>0) {
      tarch::multicore::Lock lock(heldBackTasksSemaphore);
      auto p = heldBackTasks.find(number);
      if (p!=heldBackTasks.end()) {
        for (auto& node: p->second) {
          if (node->task==task) return node;
        }
      }
    }
    return nullptr;
  }

  /**
   * Process a batch of ready fused tasks on the calling thread
   *
   * @return False if no queue holds a ready task with a task number.
   */
  bool processReadyBatch() {
    FusableTasksQueue* queue = nullptr;
    TaskNumber         first = tarch::multicore::NoOutDependencies;
    {
      tarch::multicore::MultiReadSingleWriteSemaphore::Lock lock(fusableTaskQueueMapSemaphore, ::tarch::multicore::MultiReadSingleWriteSemaphore::Lock::Read);
      for (auto& p: fusableTaskQueue) {
        first = p.second->getFirstReadyTaskNumber();
        if (first!=tarch::multicore::NoOutDependencies) {
          queue = p.second;
          break;
        }
      }
    }

    // Run outside of the critical section, as the tasks might spawn tasks
    if (queue!=nullptr) {
      tarch::multicore::taskfusion::ProcessSetOfReadyTasks(first, *queue).run();
    }
    return queue!=nullptr;
  }

  /**
   * Caller has to hold heldBackTasksSemaphore
   *
   * @return Whether the caller has to spawn the helper of node
   */
  bool claimHelper(HeldBackTask& node) {
    const bool wanted =
      not node.successors.empty()
      or
      tarch::multicore::getOrchestration().getFusionImplementation()==tarch::multicore::orchestration::FusionImplementation::ProducerConsumerTaskSequence;

    if (node.inQueue and not node.hasHelper and not node.retired and wanted) {
      node.hasHelper = true;
      return true;
    }
    return false;
  }

  /**
   * Spawn the task which makes sure that the queued task taskNumber runs
   */
  void spawnHelper(TaskNumber taskNumber, FusableTasksQueue& queue) {
    Task* helper = nullptr;
    if (tarch::multicore::getOrchestration().getFusionImplementation()==tarch::multicore::orchestration::FusionImplementation::EagerConsumerTasks) {
      helper = new tarch::multicore::taskfusion::ProcessOneReadyTask(taskNumber, queue);
    }
    else {
      helper = new tarch::multicore::taskfusion::ProcessSetOfReadyTasks(taskNumber, queue);
    }
    tarch::multicore::native::spawnTask(helper, tarch::multicore::NoInDependencies, tarch::multicore::NoOutDependencies);
  }

  /**
   * Remove tasks from the record and release the successors which have no
   * other held-back predecessor
   *
   * @param nativeTaskingKnowsThem The tasks have been passed on to the native
   *   tasking and have not finished, i.e. their successors have to depend on
   *   them natively.
   */
  void retire(const std::vector<HeldBackTaskPointer>& nodes, bool nativeTaskingKnowsThem) {
    std::vector<HeldBackTaskPointer> ready;
    {
      tarch::multicore::Lock lock(heldBackTasksSemaphore);
      for (auto& node: nodes) {
        node->retired = true;
        if (node->number>=0) {
          auto p = heldBackTasks.find(node->number);
          assertion1( p!=heldBackTasks.end(), node->number );
          p->second.erase( std::find(p->second.begin(), p->second.end(), node) );
          if (p->second.empty()) {
            heldBackTasks.erase(p);
          }
          numberOfHeldBackTasks--;
        }
        for (auto& successor: node->successors) {
          if (nativeTaskingKnowsThem) {
            successor->nativeDependencies.insert(node->number);
          }
          if (--successor->missingPredecessors==0) {
            ready.push_back(successor);
          }
        }
        node->successors.clear();
      }
    }

    // Spawn outside of the critical section, as a spawn is a task scheduling point
    for (auto& node: ready) {
      release(node);
    }
  }

  void release(HeldBackTaskPointer node) {
    if (node->number<0) {
      numberOfHeldBackTasks--;
    }

    if (node->task->canFuse()) {
      tarch::multicore::taskfusion::handleFusableTask(node->task, node->nativeDependencies, node->number);
    }
    else {
      tarch::multicore::native::spawnTask(node->task, node->nativeDependencies, node->number);
      if (node->number>=0) {
        {
          tarch::multicore::Lock lock(heldBackTasksSemaphore);
          releasedTasks.insert(node->number);
        }
        retire({node}, true);
      }
    }
  }
}


bool tarch::multicore::taskfusion::parkIfDependingOnHeldBackTask(
  Task*                         task,
  const std::set<TaskNumber>&   inDependencies,
  const TaskNumber&             taskNumber
) {
  if (numberOfHeldBackTasks==0) {
    return false;
  }

  auto node = std::make_shared<HeldBackTask>();
  node->task   = task;
  node->number = taskNumber;

  std::vector< std::pair<TaskNumber, FusableTasksQueue*> > helpers;
  {
    tarch::multicore::Lock lock(heldBackTasksSemaphore);
    for (auto predecessor: inDependencies) {
      auto p = heldBackTasks.find(predecessor);
      if (p==heldBackTasks.end()) {
        node->nativeDependencies.insert(predecessor);
      }
      else {
        HeldBackTask& heldBackPredecessor = *p->second.back();
        heldBackPredecessor.successors.push_back(node);
        node->missingPredecessors++;
        if (claimHelper(heldBackPredecessor)) {
          helpers.push_back( {predecessor, heldBackPredecessor.queue} );
        }
      }
    }
    if (node->missingPredecessors==0) {
      return false;
    }
    if (taskNumber>=0) {
      heldBackTasks[taskNumber].push_back(node);
    }
    numberOfHeldBackTasks++;
  }

  logDebug( "parkIfDependingOnHeldBackTask(...)", "park task " << taskNumber );

  for (auto& [predecessor, queue]: helpers) {
    spawnHelper(predecessor, *queue);
  }
  return true;
}


void tarch::multicore::taskfusion::insertReadyTask(Task* task, const TaskNumber& taskNumber, FusableTasksQueue& queue) {
  const int taskType = queue.getType();

  // Look up first, as the task might be gone once it sits in the queue
  HeldBackTaskPointer node = findHeldBackTask(task, taskNumber);
  queue.insertReadyTask(task, taskNumber);

  bool helper = false;
  if (node!=nullptr) {
    tarch::multicore::Lock lock(heldBackTasksSemaphore);
    node->inQueue = true;
    helper = claimHelper(*node);
  }

  const auto fusionImplementation = tarch::multicore::getOrchestration().getFusionImplementation();
  if (
    (
      fusionImplementation==tarch::multicore::orchestration::FusionImplementation::EagerConsumerTasks
      and
      queue.getNumberOfReadyTasks()>=tarch::multicore::getOrchestration().fuse(taskType).minTasks
    )
    or
    (
      fusionImplementation==tarch::multicore::orchestration::FusionImplementation::ProducerConsumerTaskSequence
      and
      taskNumber<0
    )
  ) {
    native::spawnTask(new ProcessSetOfReadyTasks(FusableTasksQueue::AnyTask, queue), NoInDependencies, NoOutDependencies);
  }

  if (helper) {
    spawnHelper(taskNumber, queue);
  }
}


void tarch::multicore::taskfusion::fusedTasksFinished(const std::vector<TaskNumber>& taskNumbers) {
  std::vector<HeldBackTaskPointer> nodes;
  {
    tarch::multicore::Lock lock(heldBackTasksSemaphore);
    for (auto taskNumber: taskNumbers) {
      auto p = heldBackTasks.find(taskNumber);
      if (p!=heldBackTasks.end()) {
        nodes.push_back( p->second.front() );
      }
    }
  }
  retire(nodes, false);
}


bool tarch::multicore::taskfusion::hasHeldBackTasks() {
  return numberOfHeldBackTasks>0;
}


void tarch::multicore::taskfusion::waitForHeldBackTasks(const std::set<TaskNumber>& taskNumbers) {
  for (auto taskNumber: taskNumbers) {
    while (numberOfHeldBackTasks>0) {
      FusableTasksQueue* queue = nullptr;
      {
        tarch::multicore::Lock lock(heldBackTasksSemaphore);
        auto p = heldBackTasks.find(taskNumber);
        if (p==heldBackTasks.end()) break;
        queue = p->second.front()->queue;
      }

      if (queue!=nullptr and queue->isTaskReady(taskNumber, FusableTasksQueue::LockQueueAndReturnReliableResult)) {
        ProcessSetOfReadyTasks(taskNumber, *queue).run();
      }
      else if (not processReadyBatch()) {
        // Help with whatever is ready first, as our task might wait for it
        #if defined(SharedOMP)
        #pragma omp taskyield
        #endif
      }
    }
  }
}


void tarch::multicore::taskfusion::limitNumberOfHeldBackTasks() {
  if (numberOfHeldBackTasks==0) {
    return;
  }

  const int maxNumberOfHeldBackTasks = tarch::multicore::getOrchestration().getMaxNumberOfHeldBackTasks();
  while (numberOfHeldBackTasks>maxNumberOfHeldBackTasks) {
    if (not processReadyBatch()) {
      // Give the native tasking a chance, but never wait: We might deadlock
      #if defined(SharedOMP)
      #pragma omp taskyield
      #endif
      return;
    }
  }
}


void tarch::multicore::taskfusion::waitForReleasedTasks() {
  std::set<TaskNumber> taskNumbers;
  {
    tarch::multicore::Lock lock(heldBackTasksSemaphore);
    taskNumbers.swap(releasedTasks);
  }
  if (not taskNumbers.empty()) {
    native::waitForTasks(taskNumbers);
  }
}


const std::string tarch::multicore::taskfusion::DirectlyInsertFusedTaskIntoReadyQueueStatisticsIdentifier("tarch::multicore::taskfusion::DirectlyInsertFusedTaskIntoReadyQueueStatisticsIdentifier");
const std::string tarch::multicore::taskfusion::MapFusedTaskOntoNativeTaskStatisticsIdentifier("tarch::multicore::taskfusion::MapFusedTaskOntoNativeTaskStatisticsIdentifier");
const std::string tarch::multicore::taskfusion::ProcessFusedTaskDirectlyStatisticsIdentifier("tarch::multicore::taskfusion::ProcessFusedTaskDirectlyStatisticsIdentifier");



void tarch::multicore::taskfusion::handleFusableTask(
  Task*                  task,
  std::set<TaskNumber>   inDependencies,
  const TaskNumber&      taskNumber
) {
  logDebug( "handleFusableTask(...)", "handle fusable task " << taskNumber << " with " << inDependencies.size() << " in-dependencies" );

  assertion1(task->getTaskType()>=0, task->getTaskType());

  const tarch::multicore::orchestration::Strategy::FuseInstruction instruction = tarch::multicore::getOrchestration().fuse(task->getTaskType());

  assertion1(instruction.device==tarch::multicore::Task::Host or instruction.device>=0, instruction.toString());
  assertion1(instruction.minTasks>=0, instruction.toString());
  assertion1(instruction.maxTasks>=instruction.minTasks, instruction.toString());

  const auto fusionImplementation = tarch::multicore::getOrchestration().getFusionImplementation();

  // Only set if the task has been parked before
  HeldBackTaskPointer node = findHeldBackTask(task, taskNumber);

  if (fusionImplementation==tarch::multicore::orchestration::FusionImplementation::DisableFusionAndProcessImmediately) {
    logDebug( "handleFusableTask(...)", "execute fusable task " << taskNumber << " directly" );
    ::tarch::logging::Statistics::getInstance().inc(ProcessFusedTaskDirectlyStatisticsIdentifier + "(" + std::to_string(task->getTaskType()) + ")", 1, false, true);
    waitForTasks(inDependencies);
    task->run();
    delete task;
    if (node!=nullptr) {
      retire({node}, false);
    }
  }
  else if (
    fusionImplementation==tarch::multicore::orchestration::FusionImplementation::DisableFusionAndMapOntoNativeTask
    or
    instruction.maxTasks<=1
  ) {
    logDebug( "handleFusableTask(...)", "map fusable task " << taskNumber << " onto native task" );
    ::tarch::logging::Statistics::getInstance().inc(MapFusedTaskOntoNativeTaskStatisticsIdentifier + "(" + std::to_string(task->getTaskType()) + ")", 1, false, true);
    native::spawnTask(task, inDependencies, taskNumber);
    if (node!=nullptr) {
      {
        tarch::multicore::Lock lock(heldBackTasksSemaphore);
        releasedTasks.insert(taskNumber);
      }
      retire({node}, true);
    }
  }
  else {
    tarch::multicore::MultiReadSingleWriteSemaphore::Lock lock(fusableTaskQueueMapSemaphore, ::tarch::multicore::MultiReadSingleWriteSemaphore::Lock::Write);
    if (fusableTaskQueue.count(task->getTaskType())==0) {
      fusableTaskQueue.insert(
        std::pair<int, tarch::multicore::taskfusion::FusableTasksQueue*>(
          task->getTaskType(),
          new tarch::multicore::taskfusion::FusableTasksQueue(task->getTaskType())
        )
      );
    }
    FusableTasksQueue* taskQueue = fusableTaskQueue.at( task->getTaskType() );
    lock.free();

    if (taskNumber>=0) {
      tarch::multicore::Lock heldBackLock(heldBackTasksSemaphore);
      if (node==nullptr) {
        node = std::make_shared<HeldBackTask>();
        node->task   = task;
        node->number = taskNumber;
        heldBackTasks[taskNumber].push_back(node);
        numberOfHeldBackTasks++;
      }
      node->queue = taskQueue;
    }

    if (taskNumber==tarch::multicore::NoOutDependencies or inDependencies.empty()) {
      ::tarch::logging::Statistics::getInstance().inc(DirectlyInsertFusedTaskIntoReadyQueueStatisticsIdentifier + "(" + std::to_string(task->getTaskType()) + ")", 1, false, true);
      insertReadyTask(task, taskNumber, *taskQueue);
    }
    else {
      Task* readyTask = new LogReadyTask(task, taskNumber, *taskQueue);
      readyTask->setPriority(task->getPriority());
      native::spawnTask(readyTask, inDependencies, NoOutDependencies);
    }
  }
}


void tarch::multicore::taskfusion::processAllReadyTasks() {
  // Draining can execute tasks on this thread which release parked fused
  // tasks, i.e. need the write lock. We must not hold the lock then. Queues
  // are never destroyed, so their pointers remain valid.
  std::vector<FusableTasksQueue*> queues;
  {
    tarch::multicore::MultiReadSingleWriteSemaphore::Lock lock(fusableTaskQueueMapSemaphore, ::tarch::multicore::MultiReadSingleWriteSemaphore::Lock::Read);
    for (auto& p: fusableTaskQueue) {
      queues.push_back(p.second);
    }
  }
  for (auto* queue: queues) {
    queue->drainReadyTasks();
  }
}


void tarch::multicore::taskfusion::processAndFuseAllReadyTasks() {
  tarch::multicore::TaskNumber pendingReadyTask = tarch::multicore::NoOutDependencies + 1;
  while (pendingReadyTask != tarch::multicore::NoOutDependencies) {
    pendingReadyTask = tarch::multicore::NoOutDependencies;

    tarch::multicore::MultiReadSingleWriteSemaphore::Lock lock(fusableTaskQueueMapSemaphore, ::tarch::multicore::MultiReadSingleWriteSemaphore::Lock::Read);
    for (auto& p: fusableTaskQueue) {
      if (pendingReadyTask==tarch::multicore::NoOutDependencies) {
        pendingReadyTask = p.second->getFirstReadyTaskNumber();
      }
    }
    lock.free();

    if (pendingReadyTask!=tarch::multicore::NoOutDependencies) {
      waitForTask(pendingReadyTask);
    }
  }
}
