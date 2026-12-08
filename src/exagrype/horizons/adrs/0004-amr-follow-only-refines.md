# ADR 0004: The refinement which follows the punctures only refines

Status: proposed
Date: 2026-12-01

## Context

The single black hole benchmark refines a sphere of radius `--amr-radius` around the
origin. A black hole with momentum (`--boost`) or a binary leaves that sphere. The
in-memory horizon finder tracks the punctures anyway, so a refinement criterion can read
them (`RegionBuffer::refinementPoint()`) and refine around them instead.

Erasing the fine mesh behind a moving black hole does not work in Peano as it is:

- Peano erases a parent cell only if all children of its whole neighbourhood ask to be
  erased (`exahype2::RefinementControlService::keepOnlyCompleteSiblingEraseEvents()`).
  The trail behind a black hole is too thin for that, so the requests never take effect.
- Every request still makes the time stepping run the mesh adaptation. In our runs of the
  boosted black hole, the repeated requests ended in a crash of the mesh adaptation.

## Decision

- `--amr-follow` refines within `--amr-radius` of the refinement points, i.e. of the
  punctures of the last search, plus the initial positions of the black holes. It never
  asks for an erase.
- The initial positions are part of the criterion because the grid construction runs
  before the first search, when there are no refinement points yet.

## Consequences

- A black hole which moves far leaves a refined trail behind, and the cost of a time step
  grows with the trail.
- Coarsening behind the black hole needs an erase which Peano accepts for a thin region.
  That is a change of Peano's mesh management.
