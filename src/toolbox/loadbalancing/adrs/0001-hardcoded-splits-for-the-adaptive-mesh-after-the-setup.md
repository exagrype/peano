# ADR 0001: The hardcoded splits for an adaptive mesh fire after the setup has refined it

Status: accepted
Date: 2026-12-06

## Context

The offline load balancing computes the splits for a mesh. For a regular mesh, the
splits fire in the first setup phase, which builds the regular grid. A plan which is
computed for the adaptive mesh (the benchmark `single-black-hole --mesh-file`, see
the tutorial 35) asks for more cells than this grid holds: 182 cells for a split of a
tree which holds 27.

The setup builds the adaptive mesh later (`exahype2.api.fv` and `exahype2.api.rkfd4`,
`SetupSimulationWithUserCodedRefinementCriterion`): regular grid with load balancing,
consolidation (which switches the load balancing off), initial condition, adaptation.
The criterion needs the initial condition, as it evaluates the solution, and
`InitialiseNewCells` sets the initial condition again within each cell which the
refinement creates. The adaptation had no load balancing. The first phase repeats until
the load balancing has stagnated, and `Hardcoded` stagnated only after it had issued all
splits. With the plan of the adaptive mesh, the first phase therefore repeated forever
on 27 cells and never reached the adaptation.

Two further defects hid behind it:

- `Hardcoded` never told the statistics of the load balancing about its splits
  (`incLocalNumberOfSplits()`, which every other strategy calls). `hasSplitRecently()`
  and `hasMeshBeenStationary()` hence did not hold after a hardcoded split, and a
  repeating setup task ended right after the sweep which issued the split, while the new
  trees were still empty.
- Nothing reported a plan which does not fit the mesh.

## Decision

- `Hardcoded` ignores `enable(false)` as long as it holds splits. The setup and the
  time step switch the load balancing off; the plan of an adaptive mesh waits.
- `Hardcoded::hasStagnated()` also holds if the mesh is stationary and the tree of the
  next split exists on this rank but holds no more cells than the split hands out. The
  first phase ends, and the splits stay queued.
- The adaptation task of both setups hosts the load balancing action set and repeats
  until the load balancing has stagnated and the mesh has been stationary, i.e. with the
  repeat condition of the first phase. Strategies which the setup has switched off do not
  split there. Their statistics saturate, so the condition holds at once.
- `Hardcoded` counts its splits in the statistics.
- `AbstractLoadBalancing::finishMeshConstruction()` is called by `exahype2::runSimulation()`
  after the setup. `Hardcoded` writes an error and aborts if splits are left over: the plan
  does not fit the mesh the code constructs.

The check cannot sit in `hasStagnated()` or in a sweep: A stationary mesh which is too small
for a split is the normal state between two phases of the setup.

## Consequences

- A mesh file which does not belong to the run (other domain, volume size, patch size or
  AMR levels) ends the run within the setup with a message naming the first split and the
  tree's cell count, instead of repeating forever or starting with empty trees.
- The splits of the regular mesh and of the adaptive mesh fire in different phases; the
  regular case does not change (same trees after the first sweep of the setup).
- With the plan of the adaptive mesh, the trees are created after the adaptation, i.e. the
  adaptation runs on one tree and the new trees receive their cells in further sweeps of
  the adaptation task.
- With MPI, only the global master runs the setup, and the check covers the splits it holds.
- `Hardcoded` stays enabled throughout the time stepping until it has no splits left.
  Splits left over after the setup are an error, i.e. this does not matter.

## How the change was validated

Single black hole, `rk4fd4`, debug build, 4 trees, one extra AMR level (27 cells, 729 after
the adaptation):

- Plan of the adaptive mesh (`--mesh-file`): the setup adapts to 729 cells, the splits fire,
  the trees hold 183/182/182/182 cells, and the first time steps run. Before the change, the
  first phase repeated on 27 cells (5 minutes, stopped), and with the statistics fixed only,
  the first time step failed on uninitialised face data.
- Plan of the adaptive mesh, run without the AMR level: the run ends 2 s into the setup with
  "Tree 0 holds only 27 unrefined cells, but a split needs more than 182".
- Plan of the regular mesh (no `--mesh-file`): splits at 27 cells (7, 7, 6), 729 cells
  afterwards, as before.
