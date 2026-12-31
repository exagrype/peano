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

## Consequences

- The rules of the producer-consumer compilers which keep the refinement from being split or
  chained are correct and stay: A task with code in `endTraversal()` or `unprepareTraversal()` is
  not split, and only CELL tasks are merged into chains (the refinement is CELL|GLOBAL).
  `may_spawn_background_tasks=True` on the refinement task would override the first rule. Do not
  set it.
- The producer-consumer compilers do not spawn any AMR task, i.e. the criterion runs within the
  mesh traversal. Spawning and waiting within that sweep is allowed, but not implemented.
- The task graph assembly with concatenation conforms: It spawns the criterion and waits in
  `endTraversal()` of the same sweep, before the wrapped action set merges the requests
  (`SpawnTaskActionSet`).
- The task graph assembly without concatenation (`assembly-fusion`) does not conform: It splits
  the refinement into producer and consumer
  (`src/peano4/api/taskgraph/adrs/0004-concatenation-realises-data-dependencies-in-one-traversal.md`).
  This has not been changed along with this decision.
