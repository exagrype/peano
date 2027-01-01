# ADR 0004: The dynamic mesh refinement stays within one mesh sweep

Status: accepted
Date: 2026-12-31

## Context

The task `Dynamic mesh refinement and load balancing` depends on the solution update only
(`exahype2.api.Solver`), i.e. the task graph allows it to run parallel to the computation of the
maximum eigenvalue. Its action set
`exahype2.api.blockstructured.DynamicMeshRefinement` collects the refine and erase requests of all
cells in its member `_localRefinementControl`. This state is global from the point of view of a
cell: All cells of a tree write into it, `endTraversal()` merges it into the
`::exahype2::RefinementControlService`, and `unprepareTraversal()` commits the outcome. It lives as
long as the observer, i.e. for one tree and one mesh traversal.

## Decision

The dependency on `_localRefinementControl` ties the refinement analysis to one mesh sweep:

- Chaining and the producer-consumer pattern must not split the analysis over two sweeps, i.e.
  spawn it in one sweep and wait for it in a later one. The tasks would write into an object which
  has been destroyed, and the requests would not reach the service.
- The sweep which hosts the refinement may spawn all of its AMR tasks, provided it waits for all
  of them in `endTraversal()`, before the requests are merged into the service.

In the explicit Finite Volume time step, the hosting sweep is the second one, which waits for the
cell update.

## Realisation

The refinement task carries `Task.may_spawn_tasks_within_traversal_but_has_to_wait_in_endTraversal`.

- The producer-consumer compilers never split it. Where the sweep which hosts it also waits for
  the tasks of an action set it depends on, `SpawnWithinTraversalAndThenWaitActionSet` replaces the action
  set and moves in front of this wait: `touchCellFirstTime()` spawns the criterion with a
  dependency on the cell's task, and `endTraversal()` waits for the numbers it has spawned, before
  the requests are merged. The criterion depends on the cell update only, i.e. it remains parallel
  to the maximum eigenvalue, also if both are one chain.
- The task numbers come from the enumerator of the task labels. The numbers of two
  `tarch::multicore::TaskEnumerator` instances are not disjoint (see its class documentation),
  and dependencies refer to numbers only.
- The task graph assembly without concatenation does not split the task. With concatenation, the
  split remains, as the consumer disappears and `SpawnTaskActionSet` waits in `endTraversal()` of
  the same sweep. It waits for all tasks.

## Consequences

- The rules of the producer-consumer compilers which keep the refinement from being split or
  chained stay: A task with code in `endTraversal()` or `unprepareTraversal()` is not split, and
  only CELL tasks are merged into chains (the refinement is CELL|GLOBAL).
  `may_spawn_background_tasks=True` on the refinement task would override the first rule. Do not
  set it.
- The criterion may run as early as the first touch of a cell, not in the last one.
- Where the hosting sweep waits for nothing the refinement depends on, such as the sequential
  compilers and the Runge-Kutta scheme (from reading its compiled steps), the criterion runs
  within the traversal as before.

## How the change was validated

- Euler point source with AMR (2d, two levels, release, one tree and spread-out, 8 threads, 140
  time steps in which the mesh goes from 6561 to 1697 and back up to 2017 cells): the eleven
  snapshots of `producer-consumer-fusion`, `producer-consumer-chains-fusion`,
  `producer-consumer-chains-sequential`, `assembly-fusion` and `assembly-concatenation-fusion` are
  identical to the ones of `fusion`.
- Single black hole (finite volumes, 54^3 volumes, end time 1.0): the three snapshots of
  `producer-consumer-chains-fusion` are identical to the ones of `fusion`.
- Not run: MPI, 3d refinement, GPUs. The runtimes have not been measured.
