# ADR 0007: Tasks for one kind of entity hold loop bodies, and can process sets of entities

Status: proposed
Date: 2027-01-01

## Context

A `Task` holds action sets, i.e. code for any event of the mesh traversal. The compilers
can only spawn the touch events as tasks, and Peano can only fuse the spawned tasks.
Fusion runs the tasks of a set one after another (`tarch::multicore::Task::fuse()`),
which buys nothing for a kernel which could process many patches in one call.

## Decision

- `CellTask`, `FaceTask` and `VertexTask` are tasks for one kind of entity. They hold no
  action sets but at most two loop bodies (`LoopBody`: code, guard, includes), one for the
  first and one for the last touch of an entity.
- A `LoopBodyActionSet` presents the bodies to the compilers, i.e. the compilers do not
  know these classes. A compiler which copies such a task gets a plain `Task`.
- Each body can have a `FusedLoopBody`: a C++ argument struct per task, the code which
  fills it when the task is spawned, and the code which processes all arguments of a set.
  `tarch::multicore::TaskWithCopyOfFunctor` takes the argument and this functor, and
  overrides `fuse()`. Without a fused body, Peano runs the tasks one by one as before.
- The cell update and the maximum eigenvalue of the Finite Volumes and of Runge-Kutta
  Finite Differences (eigenvalue only) are `CellTask`s. For the explicit Finite Volumes, a
  `KernelFusion.StatelessTasks` configuration, i.e. a stateless tasks kernel, gives the update a
  fused body. By default there is none, i.e. Peano loops over the single task kernel
  (exahype2 ADR 0005).

## Consequences

- A task whose code needs other events, such as the traversal events, remains a `Task`.
- All tasks of one task type have to share one fused body, as one of them processes the
  arguments of all.
- The argument struct is filled by the traversal thread. The data it points to have to
  live as long as the task: the lambda of the task holds the entity data.
- Code which collects action sets by their class sees `LoopBodyActionSet`; the classes of
  the bodies are in its `loop_bodies`.
- The generated code of schemes without a fused body is the same as before. We have
  compared it for Finite Volumes and `rk4fd4` with all task graph compilers.
