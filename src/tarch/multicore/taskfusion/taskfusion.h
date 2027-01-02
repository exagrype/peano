// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once


#include <map>

#include "tarch/multicore/multicore.h"
#include "tarch/multicore/BooleanSemaphore.h"
#include "tarch/timing/GlidingAverageMeasurement.h"


namespace tarch {
  namespace multicore {
    /**
     * Forward declaration
     */
    class Task;

    /**
     * @namespace tarch::multicore::taskfusion
     *
     * Task fusion means that a set of tasks are grabbed and mapped onto one
     * large physical tasks instead of being processed one by one. This can
     * reduce task administration overheads, but it also allows the routine
     * handling a set of tasks to exploit commonalities or the larger intra-task
     * concurrency. Due to the latter argument, task fusion is Peano's favourite
     * technique to keep GPUs busy.
     *
     * There are many ways how task fusion can be implemented. In Peano, the
     * different strategies are controlled through the multicore orchestration.
     * There's the enum tarch::multicore::orchestration::FusionImplementation
     * in there, which also contains all the high-level overviews of how the
     * different strategies work and when they are appropriate.
     * More information on how to use the task fusion and how to tailor it is
     * provided in the context of @ref documentation_tarch_task_fusion_strategies.
     * On this page, we do a deep-dive into the implementation of the various
     * strategies.
     *
     *
     * ## Task queues
     *
     * To ensure that fusion is only applied to tasks of the same type, we store
     * the fusable tasks in a map indexed by the task type. The map maps each
     * task type onto an instance of tarch::multicore::taskfusion::FusableTaskQueue.
     * When you spawn a task through handleFusableTask(),
     * the first thing this routine has to do is to check if there's a task
     * queue in place already. Consult the routine's description for more
     * details.
     *
     * The two variables that are used are therefore
     *
     * - fusableTaskQueue a map of task types onto queue instances on the heap, and
     * - fusableTaskQueueMapSemaphore which is a semaphore to protect access to the heap.
     *
     * The two variables are only found in the implementation file, as they are
     * not visible from outside. As our map works with pointers to the actual
     * queues, it is sufficient to have one semaphore that protects access: Once
     * we have got the pointer from the map, we can always release the semaphore
     * and work against the queue object on the heap. Meanwhile, other routines
     * might add new queues to the map. We don't really care anymore.
     *
     *
     * ## The important routines
     *
     * There are only two important routines from a user's point of view:
     *
     * - handleFusableTask() is the spawn mechanism which is used by
     *   spawnTask() to hand over a task that  can, in theory, be fused.
     * - parkIfDependingOnHeldBackTask() keeps successors of fused tasks back.
     * - waitForHeldBackTasks() is what a wait for a fused task ends up in.
     * - processAllReadyTasks() is a drain mechanism over all queues.
     *
     * Consult the documentation of these routines for details when they
     * are used. The documentation also provides information how the
     * underlying implementations work.
     *
     *
     * ## Realisation of different task fusion strategies
     *
     * The different task fusion strategies are sketched out in
     * tarch::multicore::strategies::FusionImplementation. The text
     * there discusses how the task fusion acts and reacts. At their core,
     * all realisations however build upon the FusableTaskQueue, i.e. the
     * task queue offers a certain set up operations. The different fusion
     * strategies call/use these operations in different ways.
     *
     * ## Why successors of fused tasks are parked
     *
     * A fused task waits in a queue, i.e. the native tasking does not know it.
     * We once spawned native helpers in front of each successor, and the last
     * one polled while a batch held its task. This deadlocked.
     *
     * __Seen in the debugger__ (single black hole, Finite Volumes, OpenMP):
     * All eight threads were inside ProcessOneReadyTask::run(), stacked on
     * each other through `taskyield`, up to about 17 deep. One thread had a
     * batch inside tarch::multicore::Task::fuse() underneath its pollers. We
     * inferred, but did not check, that the pollers waited for members of that
     * batch. We had given the default Task::fuse() a `taskloop` then; without
     * it, the runs completed.
     *
     * We have dropped this `taskloop` again, as it did not pay off: Single black
     * hole with one AMR level, Finite Volumes, four trees, 8 threads, 11 time
     * steps, medians of three runs. Over the seven configurations which fuse
     * and finish, the time per step with minus without the `taskloop` lies
     * between -0.15s and +0.15s (median +0.04s, some 3.3s per step). Runs which
     * never call fuse() differ by up to 0.24s.
     *
     * A thread does not set a task aside when it picks up another one. It runs
     * the new task on top, and the old one can only continue once the new one
     * has returned:
     *
     * @dot
     * digraph one_thread {
     *   node [shape=box, fontname=Helvetica, fontsize=10, width=4];
     *   edge [fontname=Helvetica, fontsize=10];
     *   subgraph cluster_stack {
     *     label="call stack of one thread (grows upwards)"; fontname=Helvetica; fontsize=10;
     *     poll  [label="ProcessOne(m): while m not finished: taskyield\n(polls, never returns)", style=filled, fillcolor="#ffe680"];
     *     loop  [label="scheduling point in fuse(), here a taskloop:\nthe thread picks up other tasks"];
     *     batch [label="ProcessSet: batch = { n, m, o, ... }\n(would finish m, but is buried)", style=filled, fillcolor="#37abd4"];
     *     poll -> loop -> batch [style=invis];
     *   }
     *   poll:e  -> batch:e [label="waits for the batch\nto finish m", constraint=false];
     *   batch:w -> poll:w  [label="continues only once\nthe poller has returned", constraint=false];
     * }
     * @enddot
     *
     * The other threads pick up pollers, too. Nothing below a poller can run,
     * including the mesh traversal, so no further tasks are spawned:
     *
     * @dot
     * digraph all_threads {
     *   node [shape=record, fontname=Helvetica, fontsize=10];
     *   a [label="{thread A|One(x) polls|One(r) polls|One(m) polls|fuse()|batch \{n,m,o\}}"];
     *   b [label="{thread B|One(q) polls|One(s) polls|One(t) polls|...}"];
     *   c [label="{thread C (mesh traversal)|One(y) polls|One(z) polls|spawnTask()|enterCell()|traverse()}"];
     * }
     * @enddot
     *
     * The tasks are `untied`, i.e. OpenMP does not restrict what a waiting
     * thread may pick up. Therefore, no task of ours waits for another one.
     *
     *
     * ## Parked successors
     *
     * A parked successor is a task which has been spawned but which we keep
     * back, as a task it depends on is not known to the native tasking. Take a
     * fused update n, a fused eigenvalue task A which needs it, and a native
     * reduction B which needs A. Nothing behind n reaches the backend:
     *
     * @dot
     * digraph spawn {
     *   rankdir=TB;
     *   node [shape=box, fontname=Helvetica, fontsize=10];
     *   edge [fontname=Helvetica, fontsize=10];
     *   n [label="spawnTask(n)\nupdate, fused"];
     *   a [label="spawnTask(A, {n})\neigenvalue, fused"];
     *   b [label="spawnTask(B, {A})\nreduction, native"];
     *   subgraph cluster_fusion {
     *     label="taskfusion"; fontname=Helvetica; fontsize=10;
     *     queue  [shape=record, label="{queue \"update\"|{n|m|o|p|...}}"];
     *     record [shape=record, label="{held-back numbers|n: successors [A]|A: successors [B], missing 1 (n)|B: successors [], missing 1 (A)}"];
     *   }
     *   helper [label="backend: helper \"run a batch containing n\"\nno number, no dependencies", style=filled, fillcolor="#37abd4"];
     *   n -> queue; a -> record; b -> record;
     *   n -> a -> b [style=invis]; { rank=same; n; a; b; }
     *   queue -> helper [label="n is queued and has a successor"];
     * }
     * @enddot
     *
     * The helper takes n and up to maxTasks-1 further tasks. If someone else
     * has taken n, it returns. Once n has finished, its successors are
     * released:
     *
     * @dot
     * digraph release {
     *   node [shape=box, fontname=Helvetica, fontsize=10];
     *   edge [fontname=Helvetica, fontsize=10];
     *   done    [label="batch has finished n"];
     *   readyA  [label="record: A misses nothing anymore.\nA is fused: put it into queue \"eigenvalue\".\nB is parked behind it: spawn a helper for A"];
     *   batchA  [label="helper runs a batch containing A", style=filled, fillcolor="#37abd4"];
     *   readyB  [label="record: B misses nothing anymore.\nB is native: native::spawnTask(B)"];
     *   done -> readyA -> batchA -> readyB;
     * }
     * @enddot
     *
     * A helper must not be spawned before its task is in the queue: The task
     * might still wait for a native predecessor, the helper would find nothing
     * and nobody would ever run the task. The helper is hence spawned by
     * whichever of these two events happens second:
     *
     * @dot
     * digraph helper {
     *   rankdir=LR;
     *   node [shape=box, fontname=Helvetica, fontsize=10];
     *   first  [label="n gets its first\nparked successor"];
     *   queued [label="n is inserted\ninto the queue"];
     *   spawn  [label="the second of the two\nspawns the helper"];
     *   first -> spawn; queued -> spawn;
     * }
     * @enddot
     *
     * With ProducerConsumerTaskSequence, each task wants a helper, i.e. the
     * second event alone triggers it. The rules which keep this correct:
     *
     * - Parking a successor and removing a finished task from the record
     *   happen under one lock.
     * - A task may depend on held-back and on native tasks. We count the former
     *   only, and hand the latter to native::spawnTask() once the task is
     *   released. A held-back predecessor which is released as native task
     *   joins these native dependencies.
     * - waitForTasks() is the only place which still polls. It first runs
     *   ready fused tasks itself. If a fused task reaches a scheduling point
     *   and the thread picks up a task which waits for a member of the very
     *   same batch, this still deadlocks.
     *
     * With the OpenMP 6 backend, `depend` clauses only order sibling tasks. A
     * released task is spawned by another task than the one which has
     * requested it, i.e. its native dependencies might get lost. We have not
     * tried this.
     *
     */
    namespace taskfusion {
      /**
       * Track how many tasks are directly inserted into ready queue
       *
       * The counter tracks
       * those tasks where the runtime things they should be fused. As the
       * tasks are already ready, it would be harakiri to run through instances
       * of LogReadyTask. Instead, we can insert those tasks directly into the
       * queue of fusable tasks.
       *
       * This counter is the direct counterpart to
       * @ref tarch::multicore::taskfusion::LogReadyTask::SubmitFusedTasksStatisticsIdentifier.
       * Please study this flag for further information including hints how to
       * visualise the outcome.
       */
      extern const std::string DirectlyInsertFusedTaskIntoReadyQueueStatisticsIdentifier;

      /**
       * Track number of fused tasks that are mapped directly onto native tasks
       *
       * The orchestration might decide to map fusable tasks onto native tasks
       * for various reasons. All of them are discussed in the documentation of
       * handleFusableTask(). If we assess the task fusion, it is a problem if
       * the task fusion actually never kicks in, i.e. if all tasks end up as
       * native tasks.
       *
       * @image html documentation/tarch/statistics-flawed-handling-of-tasks.png
       *
       * Visualising this counter flags the underlying problem. There's also a
       * longer discussion on @ref documentation_tarch_task_fusion_strategies
       * which refers to the pic above (where we have lots of fusable tasks, but
       * all of them end up being mapped onto native ones).
       */
      extern const std::string MapFusedTaskOntoNativeTaskStatisticsIdentifier;

      /**
       * Track number of tasks that are executed directly
       *
       * This is an even stronger flavour of MapFusedTaskOntoNativeTaskStatisticsIdentifier,
       * where tasks are not even mapped onto native tasks but actually
       * executed straightaway.
       *
       * Consult
       * @ref tarch::multicore::orchestration::FusionImplementation::DisableFusionAndProcessImmediately
       * as well as the documentation handleFusableTask(). This counter/task
       * processing scheme should be used with uttermost care, as it potentially
       * breaks the tasking semantics.
       */
      extern const std::string ProcessFusedTaskDirectlyStatisticsIdentifier;

      struct FusableTasksQueue;

      /**
       * Handle one fusable task
       *
       * This operation handles one fusable task in the sense that it first
       * ensures that all infrastructure for the fusion is in place and that
       * we can, in principle, fuse. After
       * that, it delegates to implementation selected by the orchestration:
       *
       * 1. Incoming dependencies are native ones only:
       *    tarch::multicore::spawnTask() parks tasks which depend on a
       *    held-back task, see parkIfDependingOnHeldBackTask().
       * 2. Find out if task fusion is active. If not, ensure that the task
       *    is either executed directly or spawned into a native task.
       * 3. Ensure that a queue does exist for the particular task type, and
       *    record the task as held back if it has a number.
       * 4. A task without in-dependencies goes into the queue straightaway
       *    through insertReadyTask(). Otherwise, a LogReadyTask does so once
       *    it is ready. All fusion strategies share these steps and only
       *    differ in the helpers which are spawned, see
       *    tarch::multicore::orchestration::FusionImplementation.
       *
       * A task without a number cannot have in-dependencies here: It is
       * inserted into the queue straightaway.
       *
       * @see Page @ref documentation_tarch_task_fusion_strategies provides a high-level overview
       * @see tarch::multicore::orchestration::FusionImplementation enlists the different implementation variants
       */
      void handleFusableTask(
        Task*                  task,
        std::set<TaskNumber>   inDependencies,
        const TaskNumber&      taskNumber
      );

      /**
       * Run over all known queues and invoke drainReadyTasks() on each one.
       *
       * Once we know that all fusion queues are drained, we know that they
       * are either complete or mapped successfully onto native tasks. That
       * is, we can invoke a task barrier.
       *
       * This routine is used by the global synchronisation, i.e. by
       * tarch::multicore::waitForAllTasks(), but we also have to invoke it
       * before we yield: The whole idea behind a yield() is that we give
       * the runtime the opportunity to bring in some other tasks, i.e. to
       * disrupt the calculation. However, the runtime cannot bring in other
       * tasks if the tasks are hidden away in a queue.
       *
       * This routine invokes tarch::multicore::taskfusion::FusableTasksQueue::drainReadyTasks().
       * That is, this routine does not(!) issue any task fusion.
       */
      void processAllReadyTasks();

      /**
       * Keep a task back if it depends on a task which the native tasking
       * does not know
       *
       * Such predecessors are unfinished fused tasks and parked tasks. The
       * namespace documentation explains the mechanism.
       * tarch::multicore::spawnTask() calls this routine.
       *
       * @param inDependencies Without negative numbers.
       * @return Whether the task has been parked. The routine then takes care
       *   of it, and the caller must not touch it anymore.
       */
      bool parkIfDependingOnHeldBackTask(
        Task*                         task,
        const std::set<TaskNumber>&   inDependencies,
        const TaskNumber&             taskNumber
      );

      /**
       * Put a ready task into its queue and spawn the helpers which are due
       */
      void insertReadyTask(Task* task, const TaskNumber& taskNumber, FusableTasksQueue& queue);

      /**
       * Remove finished fused tasks from the record and release their
       * successors
       *
       * FusableTasksQueue::runningTasksFinished() calls this routine.
       */
      void fusedTasksFinished(const std::vector<TaskNumber>& taskNumbers);

      /**
       * @return Whether any task is in a fusion queue, running as fused task
       *   or parked.
       */
      bool hasHeldBackTasks();

      /**
       * Return once none of the tasks is held back anymore
       *
       * Fused tasks have then finished. Parked native tasks have been passed
       * on to the native tasking, i.e. the caller has to wait for them there.
       * While it waits, the routine runs ready fused tasks itself.
       */
      void waitForHeldBackTasks(const std::set<TaskNumber>& taskNumbers);

      /**
       * Process ready fused tasks while too many tasks are held back
       *
       * See tarch::multicore::orchestration::Strategy::getMaxNumberOfHeldBackTasks().
       * tarch::multicore::spawnTask() calls this routine after each spawn.
       */
      void limitNumberOfHeldBackTasks();

      /**
       * Wait for the parked native tasks which have been released
       *
       * They may have been spawned by a helper, and the native wait for all
       * tasks of some backends only covers direct children.
       */
      void waitForReleasedTasks();

      /**
       * Drain the queues but use task fusion where possible
       *
       * This is the cousin to processAllReadyTasks(). It ensures that the task
       * queues are drained eventually, but it relies on task fusion rather
       * than a manual drain. Different to processAllReadyTasks(), you do not
       * have to issue a manual barrier afterward this routine has returned.
       * You may assume that all tasks are literally complete.
       *
       * This blocking behaviour implies that you stop your program execution.
       * However, nothing stops you, subject to the correct dependency
       * management, to deploy the call to processAndFuseAllReadyTasks() to yet
       * another task of its own.
       *
       * The routine can be used to set off timed execution as discussed in
       * tarch::multicore::orchestration::FusionImplementation.
       *
       * ## Implementation
       *
       * Calling waitForTask() leads to waitForHeldBackTasks(), which runs a
       * batch containing the task.
       */
      void processAndFuseAllReadyTasks();
    } // namespace taskfusion
  }
}
