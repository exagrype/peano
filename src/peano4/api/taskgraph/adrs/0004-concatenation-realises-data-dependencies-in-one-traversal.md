# ADR 0004: Concatenation realises data dependencies within one traversal

Status: proposed
Date: 2026-12-02

## Context

The task graph assembly with concatenation (`TaskGraphAssembly.translate_with_concatenation_and_fusion`)
splits each task into a producer, which spawns the touch events as tasks, and a consumer, which
waits for them in a traversal of its own. Concatenation removes a consumer if its wait can become a
task dependency. The remaining producers and consumers are handed over to `FuseSteps`, which knows
nothing about the tasks that the producers spawn. It applies the rules of the sequential execution
of the events: the event order of ADR 0002 and the conflicts on face and vertex data.

For the explicit Finite Volume time step of the single black hole, this yields seven mesh
traversals per time step, while `fusion` needs three. Concatenation removed one consumer only:

- A consumer was removed only if its task had exactly one follower. The cell update has two
  (eigenvalue, projection).
- A consumer was kept if any later task used face or vertex data in conflict with the task, e.g.
  the reconstruction reads `QCurrentTimeStep`, which the roll over of the projection writes.
- A consumer was kept if the follower held an action set which runs on the main thread, e.g. the
  restriction of the hanging faces within the projection.
- `FuseSteps` refused to fuse what concatenation linked: the projection starts with the clearing
  of the face projections in `touchFaceFirstTime()`, i.e. it cannot follow the cell update
  in `touchCellFirstTime()` (ADR 0002). The dynamic mesh refinement acts in `beginTraversal()`, i.e.
  it can never follow a task that it depends on.

Event order and data conflicts describe when the sequential execution of the events yields the result
of the task graph. Once the producer of B spawns tasks which depend on the tasks of A, many of
these constraints are met by the task dependencies, not by the order of the events.

## Decision

All changes are part of the task graph assembly. `FuseSteps`, `Sequential` and the other compilers
stay as they are.

### Footprint of an event

The footprint of an event of an action set is the set of submodels whose accessors
(`fineGridCellX`, `fineGridFace(s)X`, `fineGridVertex/VerticesX`, `coarseGrid...X`) the body
of the event names, out of the data which the task declares. A body which names none
of them although the task declares data uses all of them. The access (read, write) is the one
the task declares. An event runs in a task if the action set is spawnable and the event is one of
the six touch events; otherwise, it runs on the main thread.

### Compatible pairs

Let X be an ancestor of Y. The pair is compatible if Y may share a traversal with X, i.e.
if all dependencies between them can be realised by task dependencies within one traversal.
For each event of X and each event of Y whose footprints conflict (one of them writes a submodel
which the other one uses), with eX and eY the positions of the events in the event order of ADR 0002:

| X acts on | Y acts on | data of | condition |
|---|---|---|---|
| any entity, main thread | any | any | eX < eY: X has finished before Y's event is invoked |
| entity e | entity e | e | eX < eY, or eX = eY for a first event: the tasks of an entity follow each other. Peano invokes the action sets in reverse order in the last events, i.e. there the later task is spawned first |
| face/vertex, first touch | cell | face/vertex | the first task of a cell depends on the first tasks of its faces and vertices |
| vertex, first touch | face | vertex | the same for the vertices of a face |
| cell | face/vertex, last touch | face/vertex | the cell announces its tasks to the faces and vertices around it (`around`) |
| anything else, e.g. two cells sharing face data, coarse data, Y on the main thread after a task of X | | | incompatible |

Events which act on the traversal as a whole (`prepareTraversal`, `beginTraversal`, `endTraversal`,
`unprepareTraversal`) have no footprint. The end events wait for all tasks before they run. Begin
events of Y run before the mesh events of X. We assume that they do not read what the mesh events
of the tasks in front produce. The only begin event of the schemes so far resets data of its own
action set (dynamic mesh refinement).

### Removal of consumers

The consumer of a split task A disappears unless a follower of A is a mesh task which is not split
(it runs on the main thread and would not wait for the tasks of A). Several followers are allowed.
Each inherits the wrappers of A, i.e. its tasks depend on the numbers of A.

If a later task has an event on the main thread whose footprint conflicts with A (e.g. the
interpolation of the hanging faces of the next Runge-Kutta stage, which writes the face data that the
reconstruction of this stage reads in a task), the two form a non-fusable pair, and the traversal of A
ends with a barrier. No consumer traversal is needed.

### What FuseSteps sees

The rules of FuseSteps describe the sequential execution of the events. They do not hold for
producers, whose events spawn asynchronous tasks: Either the task dependencies realise all data
dependencies of a pair of producers within one traversal (compatible pair), or the event order cannot
make the pair safe either. Concatenation therefore hands FuseSteps a view of the producers:

- A producer without consumers among its ancestors has no first event, one without consumers among
  its descendants has no last event.
- Every incompatible ancestor-descendant pair of producers is non-fusable.
- A face or vertex submodel which no global task uses is hidden if this lets at least one compatible
  pair share a traversal. Every other pair which FuseSteps would have seen conflicting on it (including
  independent tasks, without the face/vertex-only exception for related pairs) becomes non-fusable,
  i.e. the fusion keeps it apart as it did before.

Once `FuseSteps` has fused, the steps get back the original data: each submodel which was
hidden is declared with the merged access of the tasks of the step in their order.

### Within one traversal

The wrappers learn after the fusion which wrappers share their traversal. A task never depends on the
number of a task of the same traversal whose event comes later. Such a dependency cannot be met.
The pair is compatible, i.e. it has no data dependency on this event. The face and vertex last tasks
of Y depend on the `around` numbers of the cell tasks of their compatible ancestors.

### Order of the action sets within a traversal

Peano invokes the action sets of a traversal in their order in the first events and in reverse order
in the last events. If Y follows X in the same last event, the producer of Y spawns its task before
the one of X, and a dependency on a number which does not exist yet is silently dropped. The verdict
of a pair therefore records the order it needs: forward if the conflict lies in a shared first event,
backward if it lies in a shared last event. A pair which needs both is incompatible. After the fusion,
the assembly reorders the action sets of each traversal by task (the action sets of one task stay
together and in their order), keeping the order of the fusion where it is free. The wrappers decide
from their positions which tasks of their traversal have been spawned.

### Barriers

The producers no longer leave the waiting to consumers. A barrier action set waits for all tasks in
`endTraversal()`:

- in the last traversal of the graph, which also hands all task numbers back
  (`TaskEnumerator::reset()` in `unprepareTraversal()`),
- in a traversal holding a producer whose consumer is gone and which spawns face or vertex tasks,
  which uses face or vertex data in conflict with a later traversal, whose data a main-thread event of
  a later task uses, or which is followed by a global task.

The task labels of a traversal are loaded only if a producer depends on carried numbers or a consumer
waits for them, and stored only if a later traversal of the graph loads them. Otherwise, they are
`TEMPORARY`: Peano relays stored data strictly from one traversal to the next, i.e. labels which nobody
loads must not be stored.

A barrier never costs a mesh traversal. Peano exchanges face and vertex data between trees when
it stores them. The tasks of entities along a tree boundary or a resolution transition are
waited for right after their spawn (enclave tasking, `SpawnTaskActionSet._wait_if_skeleton()`),
i.e. the data are final when they are sent.

### Changes of the solvers

The dynamic mesh refinement acted in `touchCellFirstTime()` although it follows the projection onto
the faces, which acts in `touchCellLastTime()` and declares that it reads and writes the patch. It now
evaluates its criterion in `touchCellLastTime()` (`DynamicMeshRefinement.CRITERION_OPERATION`) and may
run in background tasks (`RefinementControl::addCommand()` locks). Its member
`_localRefinementControl`, which the tasks then use, is covered by the wait in `endTraversal()` of
each wrapper that uses non-static attributes. Within the traversal, its action set precedes the
projection (see above).

We tried the same for the maximum eigenvalue of the Runge-Kutta schemes and reverted it: The kernel
and the reduction then share `touchCellLastTime()`, and `fusion`, which knows nothing about the reverse
order, let the reduction read the eigenvalue before the kernel had written it.

## Consequences

- Mesh traversals per time step of the single black hole (`benchmarks/exagrype/single-black-hole`):

  | compiler | FV | RK4 FD4 |
  |---|---|---|
  | `fusion` | 3 | 10 |
  | `producer-consumer-fusion` | 4 | 19 |
  | `assembly-concatenation-fusion` before | 7 | 22 |
  | `assembly-concatenation-fusion` | 1 | 5 |

  The Runge-Kutta scheme needs one traversal per stage: the reconstruction of a stage reads the
  faces which the neighbouring cells project onto in the stage before. The fifth traversal
  computes the maximum eigenvalue, which follows the projection of the solution (rkfd4 ADR 0002).
- `FuseSteps` treats the same event of two dependent tasks as ordered (`events_are_in_order`). In the
  last events, this does not hold. It is harmless as long as no two dependent tasks share a last
  event, which holds for the schemes so far. We did not change `FuseSteps`.
- `assembly-fusion` (no concatenation) needs one more traversal (FV 8, RK4 28), as the dynamic mesh
  refinement is now split into producer and consumer. `fusion` and the producer-consumer compilers
  are unchanged.
  Update 2026-12-31: without concatenation, the refinement is not split anymore
  (`src/exahype2/api/adrs/0004-dynamic-mesh-refinement-stays-within-one-mesh-sweep.md`). We have
  not counted the traversals again.
- Runtimes: see the measurements below (to be filled in).
- A task fused behind other tasks no longer sees their results through the event order, but
  through the task dependencies. The footprints are found by searching for names in the source.
  An action set that reaches data through other names (helper functions, global variables) is
  not covered.
- `waitForAllTasks()` in `endTraversal()` waits for the tasks of all trees of the rank, not only
  for the tree's own tasks.
