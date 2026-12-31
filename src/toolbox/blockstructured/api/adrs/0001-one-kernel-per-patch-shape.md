# ADR 0001: Patches and face overlaps are copied by one generated kernel per patch shape

Status: accepted
Date: 2026-12-23

## Context

`ReconstructPatchWithHalo` and `ProjectPatchOntoFaces` copy data between a patch and the
overlaps on its faces. They held C++ loops of their own. To run these copies on GPUs,
they were replaced by kernels written in DSLHyPE which the explicit Finite Volume scheme
generated per solver. All other users of the two action sets (Runge-Kutta Finite
Differences, the optimistic Finite Volumes, FOSO, auxiliary variables, checkpoints,
couplings, plain `peano4` projects) had no such kernel and did not generate anymore.
The kernels also expected the faces in one contiguous buffer, which each cell allocated,
filled and, in the reconstruction, never released.

The loops cannot be shared with a generator per solver: auxiliary variables, derivatives
and copies of variables have other numbers of values per volume than the solver, and a
`peano4` project has no solver at all.

## Decision

- A kernel depends on the shape of the data only: values per volume, volumes per patch
  and axis, and halo width (`toolbox.blockstructured.api.PatchKernels`). All action sets
  with data of one shape call the same kernel.
- The action sets declare the kernels which they call through
  `ActionSet.construct_kernels()`, which `Step.construct_output()` invokes. No scheme or
  script has to know about them. Action sets which wrap another one forward the call.

  ![How the kernel of an action set reaches the generated project](kernel-declaration.png)

- The kernels take one pointer per face, i.e. the host copies directly from and into the
  face data. Only the persistent GPU variant copies the faces to the device and back.
- The action sets have no copy loops of their own anymore. The checks for NaNs, which
  the kernels do not offer, stay in the action sets (debug builds).
- On the host, the action sets allocate no memory. The persistent GPU variant takes its
  device buffers from `tarch::memory::MemoryManager`.

## Alternatives

- Keep the plain loops for callers without a kernel. This was the first repair, but it
  maintains the same copy twice.
- C++ templates in `toolbox/blockstructured` instead of generated kernels: one
  implementation for every shape without a generation step. The GPU variant would then
  need work of its own, whereas DSLHyPE already prints it.

## Consequences

- A new user of the two action sets generates its kernels without further steps.
- The kernels are generated into the `kernels/` directory of each project, one header
  and implementation file per operation and shape, with a 2d and a 3d version. The
  accelerator version is only generated for the persistent GPU variant.
- A wrapper action set which does not forward `construct_kernels()` yields code which
  does not compile.
- `ReconstructPatchWithHalo` and `ProjectPatchOntoFaces` depend on the DSL of
  `exahype2.api` when a project is generated (the import is lazy).
- The persistent GPU variant compiles, but it has not been run on a GPU.
- `tests/unit/test_patch_kernels.py` checks the declaration of the kernels. That they
  copy the right values is only seen when the generated code runs.

## How the change was validated

- The kernels for six patch shapes (2d and 3d, host and device version) were compared
  with a plain C++ implementation of the copy on random data. They agree bit by bit,
  edges and corners of the halo stay untouched.
- The single black hole (`fd4` and `fv`, one AMR level), the second-order gauge wave, the
  gauge wave with a scalar field (`rk4fd4` and `fv`) and the Euler point source with AMR
  were run on one thread before and after the change. All values are bit-identical, with
  one exception: in the FV checkpoints of the black hole, the edges and corners of the
  patch with halo differ. Neither the loops nor the kernels write them, i.e. they hold
  whatever the memory held before.
- Assertion builds of the Euler point source (2d and 3d) and of the second-order gauge
  wave run through. For the former, a `logTraceOut()` without `logTraceIn()` in the
  generated FV initial condition had to be removed by hand; this bug is older.
