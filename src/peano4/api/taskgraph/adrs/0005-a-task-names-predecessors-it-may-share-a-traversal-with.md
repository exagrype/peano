# ADR 0005: A task names predecessors it may share a mesh traversal with

Status: proposed
Date: 2026-12-23

## Context

`FuseSteps` keeps two tasks in separate mesh traversals if the last event of the first is after
the first event of the second one, which depends on it (ADR 0002), or if their face or vertex data
are in conflict. Both rules judge whole tasks and their declared data, not single events.

For the explicit Finite Volume time step, this costs a traversal. The projection onto the faces,
which restricts and rolls over, too, cannot join the reconstruction and the update:

- It writes the face data of the current time step, which the reconstruction reads.
- It clears the coarse faces in `touchFaceFirstTime()` (ADR 0003), i.e. before the cell update in
  `touchCellFirstTime()`.

Neither is a data dependency. The roll over writes a face in `touchFaceLastTime()`, after both
adjacent cells have read the old values, and the clearing needs nothing from the update.

![The events at a face between two cells within one mesh traversal](explicit-fv-one-traversal.png)

## Decision

`Task.may_share_traversal_with(*predecessors)` marks a task. `FuseSteps` applies neither the event
order nor the face and vertex conflicts to the named pairs. All other constraints still hold, such as
`non_fusable_task_pairs`. `exahype2.api.fv.RusanovWithExplicitEuler` marks the projection with the
reconstruction, the reconstructions of the auxiliary variables and the update.

The mark names tasks. A flag "may always be fused" would also lift the rules for tasks which
someone adds later, e.g. a coupled solver which reads the faces. Letting the compiler judge each
event, as the assembly with concatenation does with footprints (ADR 0004), is a much bigger change.

Why this is safe for the Finite Volumes:

- The reconstruction reads the faces in `touchCellFirstTime()`, the roll over writes them in
  `touchFaceLastTime()`.
- A hanging face is interpolated in `createHangingFace()` from the coarse face it lies on, while the
  coarse cell is still open, i.e. before the last touch of that coarse face.
- Sommerfeld boundary conditions read the old values of their own face in the roll over, before the
  copy. The time step size changes in `unprepareTraversal()` only.
- The fused step loads and stores the face data of the current time step.

## Consequences

- The explicit Finite Volume time step needs one instead of two traversals with `FuseSteps`, with
  and without a refinement criterion.
- The compiler cannot check the promise. Whoever changes an action set of the reconstruction, the
  update or the projection has to check it, e.g. a projection which writes face data in a cell
  event. If it is wrong, the code computes with wrong halos and nothing reports it.
- A task which `Graph.insert_after()` puts between the update and the projection is not named, i.e.
  the solver keeps two traversals unless whoever inserts the task passes the mark on. CCZ4 does so
  for its constraint enforcement (`CCZ4SolverBase._insert_constraint_enforcement()`), which changes
  cell data only, in `touchCellFirstTime()`. `insert_after()` can not do it itself, as other
  inserted tasks may read the faces.
- The marks refer to the tasks of the original graph. The assembly compilers work on copies, and
  their numbers of traversals do not change. The producer-consumer compilers translate the marks
  onto their copies: A mark on a split task names its consumer. Merged chains take over the mark
  if the marked task names each part it depends on. For the explicit Finite Volume time step of
  CCZ4, `producer-consumer-chains-fusion` thus needs two instead of three traversals, together
  with merging a task into its predecessor even if that has further successors.
- Finite Volumes and Runge-Kutta Finite Differences mirror each other (exahype2 ADR 0002), but we
  have not marked the latter: each stage needs a check of its own, which we have not done. The
  optimistic Finite Volumes are not marked either, as they cannot generate code at the moment
  (exahype2 ADR 0003).

## How the change was validated

- Task graphs with a refinement criterion: `FuseSteps` compiles the Finite Volume time step to one
  step instead of two. The numbers of steps of the other compilers (all but the one with persistent
  GPU data) and of `rk2fd4` are unchanged.
- Euler point source with AMR (two levels, Dirichlet boundaries), with and without the mark, one tree
  and eight trees: all snapshots hold the same time stamps, meshes and values. This includes a run of
  719 time steps in which the mesh coarsens and refines again (729, 409, 697, 729 cells). The order
  of the patches within the plot files differs.
- Not run: periodic and Sommerfeld boundary conditions, CCZ4, auxiliary variables, MPI, 3d.
- Translation of the marks onto the copies (`producer-consumer-chains-fusion` against `fusion`):
  same time stamps, meshes and values for the CCZ4 gauge wave with constraint enforcement (Finite
  Volumes and `rk4fd4`, periodic, one tree and eight trees), the single black hole with Sommerfeld
  boundaries (Finite Volumes, regular grid) and the Euler point source with AMR (mesh coarsening
  from 729 to 505 cells, one tree and eight trees). Not run: MPI, auxiliary variables, refined 3d
  meshes.
