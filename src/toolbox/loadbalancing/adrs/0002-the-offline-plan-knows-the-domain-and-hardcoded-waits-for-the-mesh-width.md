# ADR 0002: The offline plan knows the domain, and Hardcoded waits for the mesh width without blocking the setup

Status: proposed
Date: 2026-12-06

## Context

`Hardcoded` takes the width of the finest cells of the plan as maximum mesh width of each
split (`Split::isMeshReady()`: `minH <= maxMeshWidth`). The Python API computed this width
as `domain_size / 3^max_level` of the offline tree. Three defects made it wrong or
unreachable, and the real run of the single black hole (profile variant, 12 trees, `fd4`,
27^3 regular grid) never split:

- `RegularGridGenerator` created a tree with a placeholder unit domain. The width was
  1/27 instead of 172/27, and `minH` of Peano is absolute.
- The readers of patch files derive the domain from the files, which hold coordinates with
  seven digits. The width was 6e-8 (relative) too small, against a tolerance of 1e-10
  in `isMeshReady()`. Both readings print as 6.37037.
- `Hardcoded::hasStagnated()` was true only if the next split could not be served by the
  number of cells. A stationary mesh which was still too coarse for the width did not
  count. The first setup phase (regular grid) repeats until the load balancing has
  stagnated, and only the later adaptation refines the mesh. With a plan for an adaptive
  mesh (AMR 1), the first phase hence repeated forever on 19683 cells (852 sweeps in four
  minutes), i.e. the deadlock of ADR 0001 for the width criterion.

## Decision

- Whoever hands a mesh to the offline strategies hands over its domain:
  `RegularGridGenerator(domain_offset=..., domain_size=...)` requires both, with one entry
  per dimension and a positive size (no placeholder). `GridPatchFileReader()` and
  `GridPatchIndexFileReader()` accept both optionally and use them instead of the derived
  values. They reject a domain which differs from the files by more than a thousandth of
  the domain size. `OfflineDecomposition.py` has `--domain-offset` and `--domain-size`.
  The single black hole passes `[-L/2]^3` and `[L]^3` on both paths.
- `Hardcoded::hasStagnated()` is true as soon as no split has happened recently: a split which
  waits for a finer mesh is no activity (revised 2026-12-07; it used to test the next split
  explicitly). Hardcoded switches itself off when its last split has been issued, and never
  before. With an adaptivity criterion, the setup keeps the load balancing on through the
  mesh adaptation and switches it off behind the last task of the setup. The initial mesh
  construction repeats until the mesh is stationary and no split happens, i.e. the phase
  ends on a mesh which is too coarse for the next split, and the mesh adaptation hands out
  the split once the criterion has refined the mesh.

## Consequences

- Scripts which call `RegularGridGenerator` have to pass the domain. All of the repository do
  (tests, tutorial 35, its illustrations, the benchmark).
- The tolerance of `isMeshReady()` stays at 1e-10. A caller who hands over a rounded
  domain does not get a split, rather than a wrong one.
- A plan whose mesh is never reached still ends in `finishMeshConstruction()` with an
  error, not in an endless loop.

## How the change was validated

Real runs of `benchmarks/exagrype/single-black-hole` (profile, 12 trees, `fd4`, equidistant,
bottom-up), against `inspect-decomposition.py` on the stored meshes:

| mesh | predicted (leaf cells per tree) | real run |
| --- | --- | --- |
| AMR 0 | 1641, 1641, 1641, 9 x 1640 | identical |
| AMR 1 | 2237, 11 x 2236 | tree 0: 3756, tree 8: 717, nine more trees: 2236 (max/optimum 1.68) |

Both have the same total (19683 and 26833 cells). Before the changes, AMR 0 never split
(width 1/27) and AMR 1 never refined.

## Open: the plan of an adaptive mesh is not balanced

The run executes the plan faithfully, i.e. the imbalance sits in the plan.
`extract_split_instructions()` emits one split per subtree at its finest introduction level
for BottomUp. Tree 8 holds fine cells (717 root cells at the finest level) and 1519 coarse
leaves in other parts of the mesh. The coarse leaves are no ancestors of the fine cells, so
the upward propagation does not hand them over: they remain on tree 0.
`inspect-decomposition.py` prints the requested pattern (`_split_pattern`), not the sizes of
the instructions, i.e. it does not show this. It should print the instructions as well.
Fixing the extraction is not part of this decision.
