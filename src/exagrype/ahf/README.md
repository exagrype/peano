# Apparent Horizon Finder Build Notes

This folder contains ExaGRyPE's apparent-horizon-finder (AHF) code. It builds as a standalone CMake postprocessing tool for VTK/VTU snapshots, and its core is also part of the ExaGRyPE library, so a simulation can run it on the data in memory (see On-The-Fly Use below).

The source split is:

- `peano-input.*`: on-the-fly input from the patches of a running Peano simulation
- `file-input.*`: offline input from files, currently intended for VTK/VTU data
- `output.*`: shared output helpers for both on-the-fly and offline modes
- `interpolation.*`, `assemble-matrix.*`, `iteration.*`: shared AHF numerical pipeline pieces
- `ahf-postprocess.cpp`: local offline command-line frontend
- `ahf-postprocess-options.*`: its argument parsing and search set-up, kept out of the executable so the tests can run them without VTK

## Cartesian interpolation modes

`CartesianToSurfaceOptions::method` keeps the existing interpolation choices
and also provides an opt-in smooth-support choice:

- `WeightedPolynomial` selects exactly `numberOfNeighbours` nearest cell
  centres and applies the existing Gaussian moving-least-squares weights.
- `RadiusWeightedPolynomial` selects every cell centre at distance strictly
  less than `supportRadius` and applies the compact Wendland C2 weight
  `(1-q)^4(4q+1)` for `q=distance/supportRadius < 1`. The weight is zero at and
  outside the support boundary.

The radius-supported mode is useful when the interpolated target moves during
a Newton iteration: support membership can change while a cell's contribution
vanishes smoothly at the boundary. It requires a finite positive
`supportRadius` and enough geometrically independent cells inside that radius
for the requested `polynomialDegree`. The fixed-count method remains unchanged
and is still the default weighted-polynomial behaviour.

## Shell interpolation API

The shell interpolation primitives can also be used independently of the horizon
solver. `InterpolateFromCartesianToShell` builds a uniform radial grid for each
angular sample using a reusable `CartesianPointInterpolator`;
`InterpolateFromShellToSurface` evaluates its physical fields at a trial
surface using four-point cubic Lagrange interpolation along each ray. For example:

```cpp
CartesianPointInterpolator cartesian(gridData, cartesianOptions);
InterpolatedShell shell;
ShellGridOptions shellOptions;
shellOptions.radialPointCount = 9;  // at least 4
shellOptions.innerRadius = 0.6;
shellOptions.outerRadius = 1.4;
InterpolateFromCartesianToShell(cartesian, initialGuess, referencePoint,
                               shell, {}, shellOptions);
InterpolatedSurface surface;
InterpolateFromShellToSurface(shell, trialGuess, referencePoint, surface);
```

Omitted bounds are calculated from the minimum and maximum initial radii and
`relativeMargin` (default 0.25). Explicit angular samples can be passed instead
of using the initial guess's angular order. A trial must have the same angular
samples in the same order, use the same reference point, and lie within the
shell; extrapolation is rejected. A shell is a snapshot: its owner must rebuild
it if its grid data, reference point, angular samples, or interpolation
configuration change. Construction and interpolation replace their output only
on success. Grid data must not be modified during a solve. If coordinates are
changed between solves, construct a new `CartesianPointInterpolator` so its
spatial index matches the grid; the shell solver detects and rejects a stale
index. A changed value array is sampled afresh on the next solve.

Metric derivatives are interpolated as Cartesian tensor components. They are
not necessarily the exact derivatives of the independently interpolated
metric. Coordinate geometry is computed at the surface, while surface normals
and shape derivatives remain for the caller to populate. A shell result has no
single Cartesian stencil diagnostic; its `interpolationDiagnosticsAvailable`
flag is false. Cubic Lagrange interpolation is continuous at stencil changes,
but does not guarantee a continuous radial derivative there.

The apparent horizon finder uses direct interpolation by default. To select the
shell route through the C++ search API, set `options.interpolation.route` to
`SurfaceInterpolationRoute::Shell` and configure `options.interpolation.shell`
as needed. For example, the postprocessor accepts:

```bash
./build/ahf-postprocess --input snapshot.vtu --radius 1.0 \
  --interpolation-route shell --shell-radial-points 17 --shell-margin 0.4
```

Optional `--shell-inner-radius` and `--shell-outer-radius` set the initial
bounds. Each search attempt constructs its own shell from the initial surface.
Every shell sample must be supported by the Cartesian grid, including samples
in the margin. A search can therefore fail during shell construction even when
the initial surface itself is covered; adjust the bounds or margin, or select
the direct route when appropriate.
Before a finite-difference Jacobian, all perturbed surfaces are checked together
and the shell is expanded if needed. It remains unchanged throughout that
Jacobian. If a line-search trial needs an expansion, the current residual and
Jacobian are recalculated on the expanded shell. Failed expansions leave the
previous shell intact and line search tries a shorter step. Expansion preserves
or improves the initial radial spacing; it can fail when Cartesian samples or
stencils are unavailable, or configured limits are reached.
`--shell-max-rebuilds` (default 32) and `--shell-max-radial-points` (default
4096) limit work and memory; setting the former to zero keeps a fixed shell.
`SpectralNewtonOptions::maxPreparationRestarts` also limits the number of
data-update restarts within one Newton step (default 64).
Results and summary files record successful rebuilds, rejected updates and the
last update failure. Final
collocation-point diagnostics use the same shell; the finer-grid expansion
acceptance check uses direct interpolation as an independent validation.
Low-level callers can pass an `InterpolatedShell*` to `SolvePDEforAH` and then
pass the returned shell to `BuildAHFinderResult` to retain the same route for
result reconstruction.

## Local Postprocessing Build

Build from inside this folder:

```bash
cd src/exagrype/ahf
cmake -S . -B build
cmake --build build --target ahf-postprocess
```

It can also be built as part of Peano's CMake build, by adding `-DENABLE_EXAGRYPE=ON -DENABLE_CCZ4_AHF_POSTPROCESSOR=ON` (and `-DENABLE_CCZ4_AHF_TESTS=ON` for the tests) to the usual ExaGRyPE configuration.

Run the postprocessor on a snapshot (see [Reading ExaGRyPE Snapshots](#reading-exagrype-snapshots) for converting a patch file):

```bash
./build/ahf-postprocess --input snapshot.vtu --radius 1.0,0.7,0.5 --output horizon
```

It starts from a sphere of each radius around the centre (`--centre x,y,z`, the origin by default) in turn, and stops at the first search that converges to an acceptable surface. It writes the summary `horizon.txt` and, if it found a horizon, the surface `horizon.vtp`. For the horizon it prints, and the summary records, the coordinate radii about the centre, the area $A$, the areal radius $\sqrt{A/4\pi}$ and the irreducible mass $\sqrt{A/16\pi}$; the area uses the physical metric interpolated onto the surface. In the summary, `meanRadius` is the plain average of the radius over the solver's collocation points, which do not sample the sphere evenly, and `meanCoordinateRadius` is its average over solid angle. It selects the fields by component name unless `--mapping exagrype` or `--mapping legacy` is given, and interpolates with radius-weighted cubic polynomials within three times the finest cell spacing unless `--support-radius` is given. `--help` lists every option. The exit status is 0 if a horizon was found, 1 if not, and 2 on an error.

Newton drives the expansion $\Theta$ to zero only through its spectral projection at the collocation points, so from a starting sphere that is too large it can converge to a surface that aliasing makes look like a horizon. Every search (`FindApparentHorizon`, `FindApparentHorizons`) therefore also evaluates $\Theta$ on a grid twice as fine in each direction and rejects a converged surface whose relative expansion error $\max|\Theta|\,R/2$, with $R$ the areal radius, exceeds `SpectralNewtonOptions::maxRelativeExpansionError` (0.3), then tries its next attempt. An attempt can also set a `minimumArea`, and a converged surface with less area is rejected the same way. The horizon tracker sets it on its starting spheres to three quarters of the area of the previous surface, as a sphere can converge to a surface inside the horizon. On analytic horizons with `lMax` of at least 4 the error stayed below 0.13, and on aliased surfaces above 0.55. The summaries record it as `relativeExpansionError` and each rejected attempt's reason as `rejection`. The common-horizon validation (`ValidateCommonHorizon`) applies the same bound (`relativeExpansionTolerance`); its absolute bound on $\Theta$ at the collocation points, `pointwiseExpansionTolerance`, is off unless set, since grid data reaches $10^{-4}$ to $10^{-2}$ there even on correct horizons.

Near the separation where a common horizon disappears it becomes strongly distorted, and at too low an `lMax` the same bound also rejects it as unresolved; raise `lMax` there.

For several black holes, `FindApparentHorizons` with `AHCommonHorizonSearchOptions` first searches each individual horizon, then plans common searches. A pair is planned when the gap between its individual horizons is at most `searchMargin` plus `searchMarginPerMass` (0.5) times the sum of the two masses given. A common horizon forms while the individual ones are still apart: on equal-mass Brill–Lindquist data it exists up to a separation of $0.766\,M$ ($1.532$ for two unit masses, as published), where the individual horizons are still $0.414\,M$ apart. This margin was calibrated on data at $t = 0$; on evolved data, whose coordinates differ, it has not been measured. An individual search started too large can converge to the common horizon, which passes every other check, so each individual search rejects a surface that encloses another black hole's `physicalPosition` and tries its next attempt (`individualsExcludeOtherBlackHoles`, on by default). From a starting sphere that reaches the other black hole, the search can also converge to a surface that passes next to it, where the data are not resolved, with far too large an area. So the excluded point of black hole $i$ lies the fraction $\frac{1}{2}(1 + m_i/(m_i+m_j))$ of the way to black hole $j$ instead: 3/4 for equal masses, more for the heavier black hole, whose horizon reaches further. On Brill–Lindquist binaries of mass ratio 1 to 20, at separations from $0.08\,M$ to $0.8\,M$, no individual horizon reached its excluded point, and every surface next to the other black hole did. Below about $0.16\,M$, deep inside the common horizon, the search can also converge to other surfaces around a black hole with a few percent more area, which stay short of the excluded point. `FindBinaryMergerHorizons` plans its common search with the same margin, keeps each component from enclosing the other, and validates its common result (`commonValidation`).

For several black holes, give the postprocessor each puncture's position and mass instead of `--radius`:

```bash
./build/ahf-postprocess --input snapshot.vtu --puncture 0.25,0,0:0.5 --puncture -0.25,0,0:0.5 --output binary
```

This runs `FindApparentHorizons` with black holes `bh0`, `bh1`, ... at the punctures. Each individual search starts from spheres of radius $0.35\,m$, $0.5\,m$ and $0.25\,m$ about its puncture, in that order (`--radius-per-mass` changes the factors): an isolated puncture of bare mass $m$ has its horizon at coordinate radius $m/2$, and a companion makes it smaller. It writes the catalogue summary `binary.txt` and, for each horizon, `binary-individual-<i>-<id>.txt` or `binary-common-<i>-<id>.txt`, with a `.vtp` surface next to it once the horizon is found (a common one once it is fully validated). It prints each puncture's horizon, the gap between each pair of individual horizons and whether a common search was planned, and each common horizon with its validation. The exit status is 0 if every puncture's own horizon was found, 1 if not, and 2 on an error. Common horizons do not count, since a common search also runs a little beyond the separation where one exists. With `--puncture` the default `--lmax` is 8 rather than 4, since a common horizon can be strongly distorted: for equal masses at a separation of $0.7\,M$, close to where the common horizon disappears, `lMax` 4 gave a relative expansion error of 0.126 and an irreducible mass $10^{-4}$ low, against 0.014 and $10^{-6}$ at 8. That run took 54 s instead of 14 s on a snapshot of four million cells; pass `--lmax 4` for a quicker, rougher search. Once the individual horizons have gone, search for the common horizon alone with `--centre` at the centre of mass and `--radius`.

The local postprocessing build uses `file-input.cpp`, so CMake has to find the C++ VTK package. Without VTK, the core and the tests that do not read `.vtu` files are still built, but `ahf-postprocess` and the `ahf-io`, `ahf-multi-horizon-dataset` and `ahf-sample-t0-user-workflow` tests are skipped. If VTK is installed but not found, pass either `VTK_DIR` or `CMAKE_PREFIX_PATH`:

```bash
cmake -S . -B build -DVTK_DIR=/path/to/vtk/lib/cmake/vtk-*
```

or:

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/vtk
```

## Reading ExaGRyPE Snapshots

`exagrype.api` runs write Peano patch files, not `.vtu`. Convert them with Peano's renderer from the repository root; it needs Python with the `vtk` module:

```bash
python3 src/tarch/plotter/api/render.py --filter-fine-grid --dir vtu solution-CCZ4.peano-patch-file
```

This writes one `.vtu` per snapshot into `vtu/`. Each cell holds all of the solver's unknowns in one cell-data array, and the renderer names each component after the solver's variables (`G[0]`, ..., `K[5]`, `traceK`, `phi`, ...). `ReadGridFromFile(file, grid)` finds the 14 fields the finder needs by these names, wherever they sit in the array.

A file without component names needs an explicit `SourceVariableMapping` (`ahf-data.h`):

- `ExaGRyPESourceMapping()` for `exagrype.api` output (`FOCCZ4Solver`, `FOSOCCZ4Solver`): the conformal metric `G` at 0-5, the conformal traceless extrinsic curvature `K` at 6-11, trace K at 23 and $\phi$ at 24.
- `LegacyCCZ4SourceMapping()` for output of the legacy `applications/exahype2/ccz4/ccz4.py`, which stores trace K at 53 and $\phi$ at 54. The GitLab-era snapshots that the integration tests read have this layout.

If the file does name its components, a mapping that contradicts the names is rejected rather than reading the wrong fields.

## Splitting a Large Snapshot (optional)

A big `.vtu` snapshot is read in one go, which needs a lot of memory. To read it
more cheaply, first split it into smaller pieces with the helper script:

```bash
python3 repartition_vtu.py snapshot.vtu pieces/snapshot.pvtu -k 8
```

This produces `pieces/snapshot.pvtu` (a summary) plus its piece files. Give that `.pvtu` to the finder instead of the original `.vtu`: it then reads one piece at a time and uses far less memory. You only need to do this once per snapshot. `ahf-io-tests` test both `vtu` and `pvtu` (under a pieces directory) approach.
Requires Python with the `vtk` module. 

## Local Postprocessing Build With Tests

Tests are optional and disabled by default. Enable them with:

```bash
cd src/exagrype/ahf
cmake -S . -B build -DENABLE_CCZ4_AHF_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

The test executables are:

```text
ahf-io-tests
ahf-interpolation-tests
ahf-shell-benchmark
ahf-assemble-matrix-tests
ahf-iteration-tests
ahf-peano-input-tests
ahf-harmonics-tests
ahf-spectral-solver-tests
ahf-spacetimes-tests
ahf-analytic-horizon-tests
ahf-brill-lindquist-tests
```

They can also be run directly:

```bash
./build/ahf-io-tests
./build/ahf-interpolation-tests
./build/ahf-assemble-matrix-tests
./build/ahf-iteration-tests
```

## On-The-Fly Use

`exagrype.api.CollectRegion` runs the finder while an ExaGRyPE simulation runs, without writing snapshots. The collector is a plotter: in the plot phase, it copies the fourteen AHF fields of the cells around the black holes into memory, and `ReadGridFromPeano()` (`peano-input.*`) turns these patches into `GridData`. The coupling itself, i.e. the collection, the tracking of the punctures, MPI and the output, lives in `src/exagrype/horizons`, as it needs the Peano runtime; this folder stays independent of Peano. The ExaGRyPE library compiles the core of this folder, but neither `file-input.cpp` nor `ahf-postprocess.cpp`, so it does not require VTK.

The search and the puncture tracking of `src/exagrype/horizons` (`HorizonSearch.*`, `Punctures.*`) need only this core, so `-DENABLE_CCZ4_AHF_TESTS=ON` builds their tests here as well, without Peano: `horizons-punctures-tests`, `horizons-horizon-search-tests` and `horizons-tracking-tests` (`ctest -L horizons`). The tracking tests run sequences of collections as `HorizonTracker` does, with the functions it decides with, on Brill-Lindquist data and on empty, distant, non-finite and holed regions. ctest runs each search and tracking test on its own (`horizons-horizon-search-brill-lindquist-binary-tests`, `horizons-tracking-head-on-tests`, ...). `HORIZONS_TEST_ITERATIONS=10` runs ten times as many random cases.

The single black hole benchmark shows the use (`benchmarks/exagrype/single-black-hole`, options `--ahf-*`):

```bash
python3 single-black-hole.py --scheme fv --variant profile --ahf-interval 0.5
```

The design decisions are written down in `src/exagrype/horizons/adrs`.

## Cleaning

For a CMake build directory:

```bash
cmake --build build --target clean
```

To remove the local CMake build completely:

```bash
rm -rf build
```
