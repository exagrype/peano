---
name: exahype2:integration-test
description: Re-run the ExaHyPE 2 / ExaGRyPE integration test, i.e. the convergence study of the gauge wave benchmark (benchmarks/exagrype/gauge-wave) over the schemes fv, rk1fd4, rk2fd4, rk3fd4 and rk4fd4 and over several mesh sizes, plus the Euler entropy wave convergence study of the Finite Differences schemes rk1fd4 to rk4fd4 with adaptive time stepping (benchmarks/exahype2/euler/smooth-convergence-test), plus the AMR check of the Euler point source (benchmarks/exahype2/euler/point-source) and the single black hole (benchmarks/exagrype/single-black-hole) with fv and rk4fd4 on zero to three AMR levels. Use when the user asks to run/re-run the integration test or the gauge wave convergence study, or to check that changes to the numerical schemes, task graph, kernels or code generation have not broken the numerical correctness. All studies run first with a single tree and then with the load balancing SpreadOut, each with all task graph compilers. Runtimes are recorded, but they are not an acceptance criterion (that is the job of exahype2:performance-test).
allowed-tools: [Bash, Read]
---

# Integration test: convergence studies

The integration test consists of four parts: the convergence studies of the gauge wave
(ExaGRyPE, CCZ4) and of the Euler entropy wave (ExaHyPE 2), the AMR check of the Euler
point source, and the single black hole (ExaGRyPE, CCZ4 with AMR). Run all four.

## Run all four studies

Use the script `tests/integration/run-integration-tests.sh`. Do not write a runner of your
own. From the repository root, run it in the background on an otherwise idle machine, with
a work directory outside of the repository:

```sh
tests/integration/run-integration-tests.sh <work directory>
```

It sets up `PATH` and `PYTHONPATH`, runs the point source check, the entropy wave, the
gauge wave and the single black hole one after another, writes `<work directory>/<study>.log` for each, and exits
non-zero if any study fails. Its watchdog sends `SIGTERM` to simulations which run longer
than `RUN_TIMEOUT` seconds (default 900) and notes them in `watchdog.log`; check that file
before you report. pytest does not collect the script. You still need a built Peano, see
the prerequisites below. The sections on the individual studies explain how to restrict or
debug one of them; call its Python script directly for this.

## Delete the patch files of every study that has passed

Once a study has completed successfully, delete all Peano patch files (`*.peano-patch-file*`,
including the `.bak` and merged meta files) which it has written into its work directory.
They are only needed to compute the study's verdicts, but they take up most of the disk space.
`run-integration-tests.sh` does this after each study which exits with status zero, and
notes the number and size of the deleted files in its output. Keep the patch files of a study
which fails, so the failure can be analysed. If you run a study's Python script directly
(restricted runs, safety guard), delete its patch files yourself once it has passed, with
`find <work directory of the study> -type f -name '*.peano-patch-file*' -delete`.

Delete per study, never per run or set while the study is still running: the studies read
the patch files of earlier runs (the references of the point source check and of the single
black hole, and the test of the entropy wave whether a run is finished). For the same reason,
a study which has passed and was cleaned up is not reused: rerun it in a new work directory.

The script uses **short end times**, such that no run, apart from the ones of the single black
hole (see its section), takes more than 20 time steps: 0.009
(point source), 0.00158 (entropy wave, 18/6/2 steps on 243/81/27 grid cells per axis) and
0.0185 (gauge wave, 18/6/2 steps for the Finite Differences on 81/27/9 volumes per axis,
fewer for `fv`). Check the step counts in the run logs if you change the time step sizes
(lines `new dt=` hold one line before the first step, and may repeat a time stamp when
the mesh changes).

The expected values, errors and minimum orders below stem from the long default end times of
the Python scripts. They do not apply to the short runs. To judge the short runs, compare
the compilers and load balancings with each other. A missed convergence order triggers the
safety guard below. Report a missed tolerance of the point source check as such, not as
proof of a regression. Observed on 2026-11-28 (incomplete run, the gauge
wave not run):

- point source: with one tree, `fusion`, `assembly-fusion` and
  `assembly-concatenation-fusion` yield identical results which miss the 2% tolerance
  (density 1.7e-2, energy 4.5e-2 at t=0.009). Not analysed.
- point source with `spread-out`: the grid construction stops at 9 instead of 6561 mesh
  cells, before the first time step. Not analysed.
- entropy wave, `fusion`, one tree, with half the end time (0.00079): rk1fd4 (order 1.00)
  and rk3fd4 (3.42) pass, rk2fd4 misses its minimum order (1.71 < 1.8).

## Stop a set at its first failure

A set is one task graph compiler with one numerical scheme (the point source check has one
scheme only, i.e. there a set is a compiler). The scripts stop a set at its first failed
build, run or check, including a missed convergence order: They skip its remaining meshes
(and formulations), and they do not run it with the load balancings that follow. All other
sets continue. Do not rerun skipped parts unless the user asks for it or the safety guard
below requires it. Each script ends
with a table of the verdicts per set and load balancing (`PASSED`, `FAILED: <reason>` or
`not run`). Report these tables.

As the load balancing `none` runs first, a set which fails there tells you nothing about
`spread-out`.

All four scripts accept `--end-time`. The expected values and minimum orders below stem
from the default end times. With a different end time, use new work directories, as
finished runs are reused.

## Safety guard: rerun a missed convergence order with ten times the end time

By default, run the short experiments only. Short runs can miss a convergence order although
the scheme is fine, as the error is not yet dominated by the term which determines the order.
The entropy wave with rk2fd4 (minimum order 1.8, `sequential`, one tree, order of the maximum
error between 81 and 243 grid cells per axis) showed this on 2026-11-29:

| End time              | 0.00158 | 0.00316 | 0.01264 | 0.0158 | 0.05 |
|-----------------------|---------|---------|---------|--------|------|
| Order (maximum error) | 1.54    | 1.58    | 1.88    | 1.89   | 1.92 |

Therefore, after the script has finished, rerun each set whose convergence order is too low
with **ten times** the end time, and check its order again.

### Which failures trigger the guard

Only a missed order does, i.e. a verdict `FAILED: <size>: order <o> is below <minimum>`
(entropy wave), or `FAILED: <scheme> <formulation>: order <o> < <minimum>` (gauge wave) in
which all reasons are of this kind. Nothing else does: failed builds or runs, crashes,
hangs, a last snapshot before the end time, a wrong number of trees, runs skipped for lack
of memory, or fewer than two meshes. These stay `FAILED`. The point source check
has no convergence order, i.e. the guard never applies to it.

### What to rerun

Rerun exactly the one set which has missed its order, with the one load balancing under
which it has done so. Call the Python script of the study directly, with `PATH` and
`PYTHONPATH` set as in the prerequisites. Use a work directory of its own for the long runs,
as finished runs are reused. The end times are ten times the ones in
`run-integration-tests.sh`:

```sh
# entropy wave: end time 10 * 0.00158
python3 benchmarks/exahype2/euler/smooth-convergence-test/convergence-study.py \
    --work-directory <work directory>/guard/long/entropy-wave --end-time 0.0158 \
    --load-balancing <load balancing> --compilers <compiler> --schemes <scheme>

# gauge wave: end time 10 * 0.0185
python3 benchmarks/exagrype/gauge-wave/convergence-study.py \
    --work-directory <work directory>/guard/long/gauge-wave \
    --output-directory <work directory>/guard/long/gauge-wave/out --end-time 0.185 \
    --load-balancing <load balancing> --compilers <compiler> --schemes <scheme>
```

If several sets have missed their order, rerun them one after another. A script accepts
several values per option but runs all their combinations, so combine sets in one call only
if every combination has missed its order. The long runs take about ten times as long as the
short ones, and the watchdog of `run-integration-tests.sh` does not cover them: watch for
hanging runs.

### Verdict

- The long run reaches the minimum order: the set passes. The minimum orders stay as they
  are. Do not lower them, and do not extend the end time any further.
- The long run misses the order, too, or fails for any other reason: the set is `FAILED`.
  Do not rerun it again.

If the set passes, the load balancings after the failed one are still missing, as the script
has not run them (`not run`). Run them for this set with the short end time of
`run-integration-tests.sh` (pass `--end-time`, as the default of the scripts is long) in
`<work directory>/guard/short/<study>`. The guard applies to these runs in the same way.

Report the guard separately from the script's tables, which only know the short runs: For
each set which has triggered it, give both end times, both orders, the minimum order and the
final verdict. A script which exits non-zero only because of sets which pass the guard does
not make the integration test fail.

## Load balancing

Every study runs everything first with only one tree (`none`), and then again with the load
balancing `toolbox::loadbalancing::strategies::SpreadOut` (`spread-out`). The one-tree runs
validate the numerics and the task graph compilers; the spread-out runs show that the domain
decomposition does not introduce errors. Both have to pass with the same criteria. Never run
spread-out only, and do not drop either unless the user asks for it. `--load-balancing`
restricts or reorders the list. The comparison tells where to look: a configuration which
passes with `none` but fails with `spread-out` for the same compiler points to the load
balancing or to the domain boundaries (data exchange between trees, task dependencies).

The scripts read the number of trees from the lines `N tree(s): ...` of each run's log, and
fail a run with more than one tree for `none`, or which never splits for `spread-out`. The
latter would test nothing. The load balancing never splits on a single thread, i.e. the coarse
gauge wave runs get four threads with `spread-out`. `SpreadOut` does not limit the number of
trees to the number of threads once the mesh is stable (see `SpreadOut.h`), so runs might
use many more trees than threads. Report the trees (a column of the gauge wave table, printed
per run by the other studies). `SpreadOutOnceGridStagnates`, which does limit them, is
available as `--load-balancing none spread-out-once-grid-stagnates`, but it is not a
replacement for the `spread-out` runs.

## Task graph compilers

All four scripts repeat their study with all compilers of the registry in
`src/peano4/api/taskgraph/compiler/Compilers.py`, and each compiler has to pass with the
same criteria. `fusion` is the default of the benchmarks. The `producer-consumer*` compilers
spawn cell tasks as background tasks (`CellTaskProducerConsumer`); mind that
`producer-consumer-sequential` is the sequential variant, whereas `producer-consumer-chains-fusion` fuses.
The `assembly*` compilers (`TaskGraphAssembly`) spawn the touch events as tasks and assemble
the task graph while they traverse the mesh; with `concatenation`, task dependencies replace
consumers, i.e. the task graph spans several mesh traversals.

Do not drop a compiler from the integration test unless the user asks for it. `--compilers`
restricts the list, e.g. `--compilers assembly-fusion`. Report one verdict per load balancing and compiler.
If only the assembly compilers fail, the problem is in the assembly; if `fusion` fails, too,
it is more likely in a part which all compilers share.

Each combination has a subdirectory `<load balancing>/<compiler>` of its own in the work (and
output) directory. The combinations (two load balancings times all compilers) run one
after another, i.e. multiply the
runtimes given below, which refer to one combination (not measured yet), accordingly. The expected values below stem from `fusion` (the gauge wave
with one tree, the Euler studies with `SpreadOutOnceGridStagnates`); they have not been
measured with the assembly compilers on all studies, nor with `SpreadOut`.

A hanging run blocks its study, as the scripts have no timeout. Terminate the executable
with `kill <pid>` (SIGTERM), so the study records a failure and continues. Do not use
`kill -9`: the gauge wave study takes it for a run that ran out of memory.

## Gauge wave convergence study

The gauge wave has a known exact solution. `benchmarks/exagrype/gauge-wave/convergence-study.py`
builds and runs `gauge-wave.py` for every load balancing, compiler, scheme, both CCZ4 formulations and every mesh. The
formulations are first-order (`fo`, `FOCCZ4Solver`) and first-order second-order (`so`,
`FOSOSolver`); both have to pass, with the same minimum order per scheme. The study measures
the maximum error of the lapse along the line y=z=0.5 at the end time against the exact
solution, estimates the convergence orders, writes a plot and a table, and exits non-zero if
the order of any scheme between its two finest meshes falls below `ExpectedOrders` in the
script, or if any build or run fails (the other runs continue). The results of the last
reference run are documented in the page on top of `gauge-wave.py`.

## Single black hole

`benchmarks/exagrype/single-black-hole/integration-study.py` generates, builds and runs the
single black hole with `fv` and `rk4fd4` (no other schemes), all task graph compilers and the
load balancing `spread-out` only (unlike the other studies, it never runs without load balancing
by default; `--load-balancing none spread-out` adds the one-tree runs), on the regular mesh
(AMR 0) and with 1, 2 and 3 AMR levels on top of it, i.e. 80 runs. It starts from the build variant `profile` (statistics build, maximum volume size
1.2), but with a third of its domain (57.33, i.e. the same volume size 1.06 on the regular mesh)
and a refinement radius of 2, so the runs fit into a workstation. The mesh holds 729 cells with
AMR 0. Counting only the cells which the refinement criterion marks would predict 755, 1249 and
5695 cells with one to three levels (216 volumes each), but Peano refines far more: `fv`
yielded 3979 and 12689 cells with one and two levels (gi001, 2026-12-05, commit 9d593b963), as
every cell which asks for refinement grows into a 5x5x5 block of refined cells. See
`peano4::grid::postprocessMergedRefinementBoxes()` in `src/peano4/grid/grid.h` for the reasons. It needs `--with-gsl` and the `_stats` libraries,
on top of the prerequisites below.

There is no exact solution. A run fails if it does not build or run, if a time step size is not
finite, if it uses the wrong number of trees, if its last snapshot is older than the end time,
if the finest volume size is not the one of its AMR levels, or if its last snapshot differs
from the reference by more than `--tolerance` (default 1e-8). The reference of a scheme and AMR
level is the first successful run, i.e. `sequential` with `spread-out` if nothing is restricted. The
snapshots hold the patches along the x-axis only. The study does not check whether AMR improves
the solution, and the convergence safety guard does not apply to it. A set is one compiler with
one scheme.

The end time depends on the AMR levels, as the finer the mesh, the smaller the time step size and
the more expensive a step: 0.3 for AMR 0 and 1, 0.2 for AMR 2, and 0.1 for AMR 3
(`EndTimes` in `integration-study.py`; `--end-time` sets one end time for all runs, and
`run-integration-tests.sh` does not pass one). The previous end time of 0.3 for all levels was too
long for AMR 3 with `spread-out` (gi001, 2026-12-06, `fusion`, 224 trees: `fv` reached t=0.177
and `rk4fd4` t=0.180 after 30 minutes, i.e. some 50 minutes for a run, whereas the runner's
watchdog stops a run after 15 minutes by default). Use a new work directory after changing end
times, as finished runs are reused.

As of 2026-11-29, the study has been configured only. It has run partly since (see the notes
above); the tolerance and the memory footprint are untested.

If it fails:

- "finest volume size ... instead of ..." with `rk4fd4`: until 2026-12-06, `rk4fd4` started on the
  regular mesh and refined one level per time step, with a time step size which shrinks by a
  factor of three per level. It reached the finest mesh of AMR 3 only at t=0.128 (gi001: mesh size
  6.37 up to t=0.088, then 2.12, 0.708 from t=0.118, and 0.236 from t=0.128), i.e. after the end
  time of 0.1. Now `rk4fd4` uses `exahype2.api.rkfd4.SetupSimulationWithUserCodedRefinementCriterion`,
  like `fv` (`exahype2.api.fv`), i.e. it builds the refined mesh before its first time step. The
  new setup generates, but has not been built or run yet: if the message comes back, check
  the setup first.
- Only the runs with `spread-out` differ from the reference (only possible if the one-tree runs
  were added with `--load-balancing none spread-out`): the domain decomposition, or the
  time step in which the mesh is refined, differs. Compare the logs.
- All compilers but `sequential` differ: check the `sequential` run, as it is the reference.

```sh
python3 benchmarks/exagrype/single-black-hole/integration-study.py --work-directory <work4>
```

`--schemes`, `--compilers`, `--amr-levels` and `--load-balancing` restrict the study. Without
`sequential` and `none`, the reference is another run. Finished runs in the work directory are
reused; delete `<work4>/<load balancing>/<compiler>/<scheme>/amr-<levels>` to rerun one.

## Prerequisites

- Peano is configured and built with `--enable-exahype --enable-blockstructured
  --enable-loadbalancing --enable-exagrype` (release libraries are enough, apart from the single black hole).
- The generated code is compiled with the Intel compiler:
  `export PATH=/opt/intel/oneapi/compiler/2024.2/bin:$PATH`.
- `export PYTHONPATH=<repo>/src`.
- The machine is otherwise idle. The runs use all cores, and the coarse runs are packed next
  to each other; background load pollutes the recorded runtimes and the memory watchdog.

## Steps

1. Pick a work directory outside the repository (builds and outputs take a few GB) and run
   the study in the background (about an hour per formulation on an eight-core
   workstation; the duration with both has not been measured yet):
   ```sh
   python3 benchmarks/exagrype/gauge-wave/convergence-study.py \
       --work-directory <work> --output-directory <work>/out
   ```
   Useful options: `--schemes fv rk4fd4`, `--formulations so` and `--meshes 9 27` restrict the
   study (the latter is a quick smoke test); `--cores N` limits the cores. The default meshes
   are `9 27 81`; `243` fits only into a machine with far more than 64 GB of memory.
   Completed runs in the work directory are reused (`results.json`), so an interrupted study
   continues where it stopped, and runs that failed or were skipped for lack of memory are
   retried.
   Delete the run's entry in `<work>/<load balancing>/<compiler>/results.json` to force a rerun (a rerun starts from a clean
   directory). Do not kill the study with `pkill -f` from the same shell that runs it.
2. Watch the log (`build ...`, `run ...`, `skip ...`) with the Monitor tool instead of
   polling. All schemes run at the same time, each walking its meshes from coarse to
   fine. The coarse runs use one thread; at most two large runs go at once.
3. The script prints one table per combination, a verdict per combination (with the schemes whose
   order is too low) and an overall `PASSED` or `FAILED`. On `FAILED`, look at the table first: a single scheme dropping in order points to that
   scheme's kernels or task graph; all schemes dropping points to the common parts (CCZ4
   solver, grid, plotting, time step size).
4. Report the tables and the verdicts. If the user wants the documentation refreshed, copy
   `<work>/out/none/fusion/convergence.png` to `benchmarks/exagrype/gauge-wave/example-output/` and update
   the table in the page description on top of `gauge-wave.py`, then run the skill
   `peano:regen-docs`. Do not commit run directories or generated sources.

## What to expect

- Reference orders between the two finest meshes (h=1/27 to 1/81, end time 0.1, patch size 9),
  as documented in the page description of `gauge-wave.py`: fv 0.94, rk1fd4 1.02, rk2fd4 2.31,
  rk3fd4 4.00, rk4fd4 3.99. The thresholds in `ExpectedOrders` leave a margin
  (0.8, 0.8, 1.8, 3.2, 3.2). The Finite Difference schemes are limited by the smaller of
  their spatial order (four) and the order of their Runge-Kutta scheme. On coarse
  meshes the time step is so small that the time error is invisible: rk2fd4, rk3fd4
  and rk4fd4 produce nearly identical errors there (an order around 3.5 between h=1/9
  and 1/27 is pre-asymptotic and not a quantity to test).
- The error is measured at the last snapshot, whose time stamp overshoots the end time by
  less than one time step and differs a bit between meshes. This biases the orders by
  about 0.01.
- Memory is the limit. A run with 81 volumes per axis needs 0.8 GB (fv) to 3 GB
  (Runge-Kutta), and the footprint grows with the number of volumes: h=1/243 needs
  more than 16 GB and is not part of the study on a workstation (it was tried: all five
  schemes were killed). The study runs at most two large runs at once
  (`--concurrent-large-runs`). A watchdog kills the run with the biggest footprint if less
  than 1.5 GB remain available on the machine; a killed run is reported as skipped and
  retried on the next invocation. Close other programs if runs get skipped.
- Memory that grows with the simulated time (not just with the mesh) indicates data that
  piles up on Peano's stacks, i.e. an inconsistent access qualifier of a task's cell
  data (once found for a write-only first access to the Runge-Kutta estimates).
  Compare the peak memory of two runs with different end times.
- Compile errors in the generated code usually show up in `<work>/<load balancing>/<compiler>/<scheme>-<formulation>-<volumes>/generate.log`;
  the output of the simulation is in `run.log` of the same directory.

## Performance

The script records runtime, thread count and peak memory per run. They are part of the table
but never decide on pass or fail. Performance regressions are to be checked with the
`exahype2:performance-test` skill.

## Euler entropy wave convergence study

`benchmarks/exahype2/euler/smooth-convergence-test/convergence-study.py` generates, builds
and runs the entropy wave of the Euler equations (2d, fourth-order Finite Differences with
Runge-Kutta of order one to four, i.e. rk1fd4, rk2fd4, rk3fd4 and rk4fd4, and adaptive time stepping) on 27, 81 and 243 grid cells per axis. It
compares the density of the last snapshot with the exact solution and exits non-zero if the order
of the maximum error between the two finest meshes of any scheme is below its minimum (0.8, 1.8, 2.8, 3.5). It needs the same prerequisites
as above (the Intel compiler on the `PATH`, `PYTHONPATH=<repo>/src`) and about ten minutes per scheme (`--schemes rk4fd4` restricts it):

```sh
python3 benchmarks/exahype2/euler/smooth-convergence-test/convergence-study.py \
    --work-directory <work2>
```

Finished runs in the work directory are reused; delete `<work2>/<load balancing>/<compiler>/<scheme>/run-<size>` to rerun one.
The study also fails a scheme if the last snapshot of any run is older than the end time:
a run whose time step size collapses terminates with exit code zero, and its remaining initial
snapshot yields a meaningless, huge order. As of 2026-11-28, rk1fd4 fails for this reason on 243
grid cells per axis (time step size collapses at t=0.045; not analysed yet), on both parents of
the merge of `peano` into `peano-generalised-producer-consumer`, i.e. the study reports `FAILED: rk1fd4`.

Expected for rk4fd4: 64, 190 and 566 time steps, max errors 3.8e-05, 4.8e-07 and 5.9e-09, orders 3.99 and
4.00 (documented in `README.dox` next to the script), and `PASSED`.

If it fails, look at the log of the run: `run.log` in the run directory. Typical symptoms:

- `new dt=inf` after a few steps and `nan` errors: the solution turned NaN. Once found because the
  eigenvalue task, which the producer-consumer compiler splits, pushed the roll over of the
  faces into the next mesh sweep, away from the temporary face data of the projection (see
  `src/exahype2/api/rkfd4/adrs/0002-eigenvalue-follows-projection.md`). Check which traversal
  holds the project and the roll over task in the compiled task graph (`generate` output).
- The generated code does not compile: look at the compiler errors in the generator output.
  Task names become C++ identifiers.
- The same study with a fixed time step (`--time-step-size 0.0005`, one run) separates problems of
  the time step size computation from problems of the scheme.

## Euler point source: AMR check

`benchmarks/exahype2/euler/point-source/amr-study.py` generates, builds and runs the point source
benchmark (2d, Finite Volumes) twice: on the regular grid of 81x81 mesh cells with 9x9 volumes
each (`--amr-levels 0`), and from the same grid with the gradient-based refinement criterion
switched on (`--amr-levels 1`). It checks that (a) the dynamic AMR works, i.e. the mesh coarsens,
and (b) the quality does not suffer, i.e. the density and the energy of the last snapshot differ
from the regular-grid run by at most 2% of their ranges. It prints the table of coarsened and
refined volumes over time, and `PASSED` or `FAILED`; it exits non-zero on `FAILED`. It needs the
same prerequisites as above and about ten minutes per combination of load balancing and compiler:

```sh
python3 benchmarks/exahype2/euler/point-source/amr-study.py --work-directory <work3>
```

Finished runs in the work directory are reused; delete `<work3>/<load balancing>/<compiler>/levels-<l>` to rerun one.
Expected (documented in the page on top of `point-source.py`): the mesh drops from 6561 to 1937
cells in the first time steps, grows to 2801 cells at the end (43% of the regular grid), 374 544
volumes are coarsened and 69 984 refined, the maximum differences are 1.4e-3 (density) and
5.0e-3 (energy).

If it fails:

- `new dt=inf` and NaN: see the symptoms of the entropy wave study. The point source run found that
  the roll over of the faces of the explicit Finite Volume scheme was a task of its own, which the
  producer-consumer compiler fused into a later traversal than the projection (ADR 0003 in
  `src/exahype2/api/fv/adrs`).
- A run that makes no progress and burns CPU time on all threads: in `tarch::multicore::waitForTasks()`,
  the producer-consumer compiler deadlocked on large meshes (all threads wait for the read lock of the
  dependency tracking). Attach `gdb -p` to see it.
- "The mesh never coarsened": check the thresholds `--refine-threshold` and `--erase-threshold`
  of `point-source.py`, and that `min_volume_size` and `max_volume_size` of the scheme allow
  coarsening.
- `--amr-levels 2` currently yields the same mesh as `--amr-levels 1` (only four cells reach the
  second level and are refined again), i.e. it is not a test of multi-level coarsening.
