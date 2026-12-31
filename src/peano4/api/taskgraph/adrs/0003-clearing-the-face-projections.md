# ADR 0003: The clearing of the face projections is part of the projection task

Status: accepted. The decision of 2026-11-28 below replaces the one of 2026-11-24, which made
the clearing a task of its own.
Date: 2026-11-24, revised 2026-11-28

## Decision (2026-11-28)

`add_clearing_action_sets()` adds `ClearFaceProjections` as an action set to each task which
restricts with averaging. No clearing task exists anymore.

The separate task relied on every compiler to put it into the traversal of the projection, as
the update patch is `TEMPORARY`. Only fusing compilers did. `sequential` split the two tasks in
the time step and in the mesh adaptation, and so did `producer-consumer-sequential` and
`producer-consumer-chains-sequential`; `producer-consumer-fusion` and `producer-consumer-chains-fusion`
split them in the time step. The restriction then accumulated onto uninitialised memory.

We found this with the Euler point source with AMR (Finite Volumes, one tree). After the
first coarsening, two coarse cells received NaN energies from the faces they share with fine
cells (970 cell updates with unphysical data over the run). The refinement criterion never asks
to erase a cell with NaNs, so these compilers refined back to the full grid, while `fusion` and
the assembly compilers, which merge tasks sharing `TEMPORARY` data, ended with a coarser
mesh. Moving the clearing into the projection task, as the only change, made `sequential`
match `fusion`: same cells and refinement decisions in all 22 evaluations of the criterion,
bit-identical data fingerprints, no unphysical data.

The cost which the decision of 2026-11-24 wanted to avoid has not shown up. We compared the
number of mesh traversals per time step, mesh adaptation and setup for all compilers, for the
point source (Finite Volumes) and the entropy wave (`rk4fd4`): no compiler needs more
traversals. `fusion` and the assembly compilers need as many as before. `sequential` and some
`producer-consumer*` compilers need fewer, as there is one task less.

## Context

`RestrictHangingFaces` with averaging accumulates the fine data onto the coarse faces. The faces
have to be cleared before the projection writes them. `RestrictHangingFaces` did this in `touchFaceFirstTime()`
itself. With ADR 0002 (fusion follows the first and the last event), a task with a `touchFaceFirstTime()`
cannot follow a task with a `touchCellFirstTime()` in the same traversal, i.e. the projection could not follow the cell update.

## Former decision (2026-11-24)

`ClearFaceProjections` (`toolbox.blockstructured.api.ClearFaceProjections`) clears the faces in a task of
its own, which `add_clearing_tasks()` adds in front of each projection with averaging. It runs before the compilation
(`exahype2.api.Project.generate_Peano4_project`), i.e. no scheme has to model it. The task waits for the same tasks
as the projection, and the projection waits for it.

The update patch which the projection writes is `TEMPORARY`: it lives within one mesh traversal.
Clearing and projection thus have to share a traversal.

## Failed attempts

- The clearing task as sibling of the projection's dependencies (waiting for their dependencies), to fuse
  it into the traversal of the cell update. In Runge-Kutta, the task between them is split into producer and consumer
  by the producer-consumer compiler: clearing ended up in the traversal of the producer, the projection after the consumer,
  and the projection accumulated onto uninitialised memory (`dt=inf` after the first step).
- (2026-11-24, revised above) Merging clearing and projection into the same task would have worked, but the clearing acts in `touchFaceFirstTime()`
  and the projection in `touchCellFirstTime()`: it would force each task which acts in a face event to lead
  its traversal.

## Consequences

The list dates from 2026-11-24. The first point still holds, apart from the clearing, which is
an action set of the projection now. The second one is subject to the measurements above.

- The compiler does not detect that a `TEMPORARY` patch is used in two traversals. Whoever adds a task which uses the
  update patch has to make sure that the compiler cannot separate it from the projection. All tasks which write or
  read the patch are action sets of the projection (projection, restriction, roll over) or wait for the same tasks
  (clearing).
- Tasks which are independent of the projection (the reduction of the eigenvalue) fuse with it whatever their events
  (ADR 0002), i.e. the explicit Finite Volume step needs two traversals.
