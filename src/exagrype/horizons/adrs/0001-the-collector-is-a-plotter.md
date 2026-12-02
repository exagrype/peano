# ADR 0001: The collector of the in-memory horizon finder is a plotter

Status: proposed
Date: 2026-12-01

## Context

The apparent-horizon finder of `src/exagrype/ahf` reads snapshots: the simulation writes
the whole mesh to disk, and `ahf-postprocess` reads it back. To find horizons while the
code runs, the finder needs the fourteen fields it works on (`G`, `K`, `Kex`, `phi`) of the
cells around the black holes, at regular times. This is what a plotter does already, except
for the destination: `exahype2.api.Solver.Plotter` gives a plotter an `is<Name>Active()`
predicate, a plot phase in which it may read the patches, and `finish<Name>()` to move on
to the next output time (`_add_time_interval_bookkeeping_to_solver()`).

The region the finder needs moves with the black holes and changes its size with the
horizons. The plot filters of `PlotAsVTKFile` are baked into the generated guard, so they
cannot follow.

## Decision

- `exagrype.api.CollectRegion` is a `Solver.Plotter`. Its action set copies the fourteen
  fields of every cell which overlaps a box into `exagrype::horizons::RegionBuffer`, and
  calls `exagrype::horizons::HorizonTracker::collect()` in the `unprepareTraversal()` of
  its task, i.e. at the end of the plot sweep.
- The guard asks the box at runtime (`RegionBuffer::overlaps()`). The tracker moves and
  resizes the box between two collections, without regenerating the code.
- The patches go to the finder through `exahype2::ccz4::ahf::ReadGridFromPeano()`
  (`ahf/peano-input.*`), which the finder had left as a stub for this purpose. The finder
  itself does not know about Peano.
- With MPI, the tracker gathers the region on the global master, which runs the finder,
  and broadcasts the new box and the punctures to all ranks. The collectives use a copy of
  Peano's communicator (`tarch::mpi::Rank::getCommunicator()`), so they never mix with
  Peano's own messages.
- The box and the tracking state live in a singleton, so a project can have one
  `CollectRegion` only. `CollectRegion.construct_output()` checks this.

## Consequences

- No snapshot is written: a collection of the single black hole benchmark copies a few MB
  instead of the whole mesh.
- The collection runs in the plot phase, i.e. in the sweeps ExaHyPE reserves for output.
  `exahype2::runSimulation()` never runs two plot phases in a row. The retry (ADR 0003)
  builds on this.
- The output files follow the plotter conventions (`output_path`, `filename`,
  `output_file_prefix()`), so `Solver.add_plotter()` refuses two plotters which write into
  the same files.
