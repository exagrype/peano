# ADR 0004: The dynamic mesh refinement is neither chained nor spawned as a task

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

A task spawned per cell may run after this traversal. It would write into an object which is
destroyed, and the requests would not reach the service.

## Decision

The dependency on `_localRefinementControl` blocks any chaining of the refinement with other tasks
and any spawning of it as a separate task. The rules of the producer-consumer compilers which
yield this result are correct and stay as they are:

- A task with code in `endTraversal()` or `unprepareTraversal()` is not split into producer and
  consumer.
- Only CELL tasks are merged into chains. The refinement task is CELL|GLOBAL.

## Rejected alternatives

- Move `endTraversal()` and `unprepareTraversal()` to the consumer. On its own, this loses the
  requests, as the consumer's action set has a list of its own.
- Let each task merge its requests straight into the `RefinementControlService`.
- Let chains branch, so the refinement runs parallel to the maximum eigenvalue.

## Consequences

- The criterion runs within the mesh traversal. With the producer-consumer compilers, the
  refinement of the explicit Finite Volumes shares the traversal which waits for the cell update.
- `may_spawn_background_tasks=True` on the refinement task would override the first rule. Do not
  set it.
- Not yet in line with this decision, and not changed along with it:
  the task graph assembly with concatenation runs the criterion in background tasks and relies on
  a wait in `endTraversal()`
  (`src/peano4/api/taskgraph/adrs/0004-concatenation-realises-data-dependencies-in-one-traversal.md`,
  proposed), and a comment in `exahype2.api.Solver` states that the criterion may run in
  background tasks.
