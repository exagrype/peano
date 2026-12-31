# ADR 0007: The multiscale quantised splitting moves cuts out of coarse cells

Status: proposed (implemented 2026-12-12)
Date: 2026-12-12

## Context

A cell whose leaves belong to several trees cannot be handed over as a whole: it stays with one tree, and
the others hold virtual copies. The former `Decomposition.multiscale_quantised_splitting()` did not look at
the cells. It moved cuts onto resolution transitions, and, between these, onto multiples of @f$ 3^{kd} @f$
leaves. Behind a refined region, such a multiple is not the face of any cell (ADR 0003).

## Decision

The routine works on the cells themselves:

- Cut the leaves along the curve equidistantly, between atoms. Each leaf has a marker, its tree number.
- A cell has all markers of its children.
- Run through the levels top down. In a cell with two or more markers, move the cuts inside the cell onto
  its edges if this leaves fewer markers. All chunks next to a moved cut have to stay within
  `(1 +- maximum_imbalance)` times the optimum.

The leaves of a cell follow each other along the curve. The markers of a cell are hence the trees whose
chunks overlap this interval, and we do not have to store them. Only the first and the last cut inside a
cell can reach an edge of it without passing another cut, i.e. a cell can lose at most the tree in front and
the tree behind.

A moved cut sits on an edge of its cell. It is not inside any finer cell anymore, and it never leaves a
coarser cell's closure, i.e. no later step can undo what an earlier one has achieved.

## Consequences

- Coarse cells have priority over fine ones, as they come first. The balance which a move uses up is not
  available for finer cells anymore.
- Greedy: each cell is visited once, and only the cuts inside the cell move. We do not shift neighbouring
  cuts to make room for a move which the window forbids.
- Resolution transitions and multiples of @f$ 3^{kd} @f$ play no role anymore. `quantised_splitting()`,
  which still snapped to such multiples, has been removed on 2026-12-12 (ADR 0003).

## Results

Single black hole, `--multiscale-tree-topology`, `illustrations/mesh-amr1`. "Shared" counts the cells on levels 0/1
with the leaves of more than one tree after all passes of `split_tree()`; level 0 is the coarsest.

| trees | tolerance | max/optimum before / now | shared before | shared now |
|---|---|---|---|---|
| 8 | 0.1 | 1.087 / 1.087 | 4/5 | 3/1 |
| 8 | 0.5 | 1.256 / 1.283 | 3/5 | 1/0 |
| 12 | 0.1 | 1.087 / 1.073 | 5/7 | 1/1 |
| 12 | 0.5 | 1.304 / 1.178 | 4/8 | 1/0 |
| 27 | 0.1 | 1.087 / 1.060 | 17/17 | 15/4 |
| 27 | 0.5 | 1.488 / 1.467 | 10/17 | 1/0 |

On the regular mesh (`mesh-amr0`), the numbers of shared cells are the same as before; with 8 trees and
tolerance 0.1, max/optimum drops from 1.075 to 1.064.

Offline figures only. No run has measured virtual cells, setup or step times.
