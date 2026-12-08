# ADR 0002: Finite Volumes and Runge-Kutta Finite Differences mirror each other

Status: accepted
Date: 2026-12-05

## Context

`exahype2.api.fv` and `exahype2.api.rkfd4` hold many action sets and helpers with the
same name and nearly the same body, e.g. `ComputeMaxEigenvalue`, `ReduceMaxEigenvalue`,
`ApplyDirichletBoundaryConditions`, `RollOverUpdatedFace`,
`RollOverUpdatedFaceWithSommerfeldBoundaryConditions`, `ProjectPatchOntoFaces`,
`InitialCondition`, `WriteCheckpoint`, `PlotAsVTKFile` and
`SetupSimulationOverRegularGrid`. They differ in their base class, in naming (volume
vs. grid cell) and wherever the discretisation differs. Code audits, such as the skill
`peano:cpp-outsourcing-audit`, flag these pairs as Python-side duplication and propose
a shared base class.

## Decision

The duplication is on purpose. `rkfd4` lives parallel to `fv` and does not depend on
it (see the package documentation of `exahype2.api.rkfd4`): it neither imports nor
inherits from `fv`, and the reverse holds, too. A scheme can then change its action
sets (task graph, data layout, kernels) without breaking the other one.

The two packages keep a parallel construction:

- A concept which both schemes have is realised by classes of the same name, with the
  same responsibilities, the same task names and the same position in the task graph
  (ADRs of `fv` and `rkfd4` with the same topic, e.g. the roll over within the
  projection, document both sides).
- What both share goes into common code below both packages: C++ in the `exahype2`
  library (e.g. `exahype2::blockstructured`) or Python in `exahype2.api.blockstructured`,
  `exahype2.api.rungekutta`, `toolbox.blockstructured.api` and so forth. Each package
  keeps its own thin wrapper which calls it.
- A change to one of the mirrored classes is checked against its twin and carried over
  where the concept is the same. Where the twin deliberately differs, its documentation
  says why.

## Consequences

- Audits do not report the mirrored pairs as duplication and do not propose a common
  base class or imports between `fv` and `rkfd4`. They may propose to move logic which
  both copies hold into shared C++ or into a package below both schemes.
- Fixes have to be applied twice. Whoever changes one twin checks the other one in the
  same change, and reviewers look for the twin when one of these files is touched.
- Some code is held twice in Python. This is the price for the independence of the
  schemes; shared C++ functions keep the copies thin.
