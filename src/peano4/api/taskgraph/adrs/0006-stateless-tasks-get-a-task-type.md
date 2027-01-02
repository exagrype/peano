# ADR 0006: Spawned tasks which can use stateless PDE terms get a task type

Status: proposed
Date: 2027-01-01

## Context

All task graph compilers spawned their tasks with `tarch::multicore::Task::DontFuse`, i.e.
Peano could not fuse them (@ref documentation_tarch_task_fusion_strategies). Fusion is of
use for tasks which run without the state of the solver.

## Decision

- An action set states through `ActionSet.get_stateless_task_condition()` under which C++
  condition its cell events get along with stateless PDE terms. The default is None, i.e.
  never. The ExaHyPE action sets list the kinds of terms they call (`PDE_TERMS`) and
  return a call of `cellCanUseStatelessPDETerms()` if the solver holds a stateless variant
  of every one of these kinds which it holds at all.
- Each place at which a compiler spawns the task of a cell event asks for this condition
  (`peano4.api.taskgraph.compiler.TaskType`). With a condition, the task gets a type of
  its own (one per spawn statement) whenever the condition holds for the cell, and
  `DontFuse` otherwise.
- The tasks of faces and vertices (task graph assembly) and empty tasks are never fused,
  as the condition is a statement about a cell.
- The native tasking does not know fused tasks which are held back.
  `tarch::multicore::spawnTask()` therefore parks a task which depends on one, and spawns it
  once its fused predecessors have finished
  (`tarch::multicore::taskfusion::parkIfDependingOnHeldBackTask()`). All other dependencies are
  left to the native tasking.

## Consequences

- No task waits within another one for a fused task, apart from explicit waits.
- Failed attempts: First, a `ProcessOneReadyTask` per fused predecessor ran it on its own, i.e.
  no cell update was ever fused (single black hole, Finite Volumes, one AMR level: 92 % of the
  eigenvalue tasks in batches of 16, no update). Second, a `ProcessSetOfReadyTasks` in front of
  it fused the updates, but the `ProcessOneReadyTask` polled while a batch held its task. With
  `untied` tasks, a thread can stack such polls on top of the batch they wait for, and the
  run deadlocked.
- The refinement and the initial conditions are only fused if their terms are stateless,
  too.
- A solver with state in one term which a task calls keeps this task unfused, even for
  cells for which the other terms are stateless.
