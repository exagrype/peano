"""

Single black hole benchmark for the ExaGRyPE Python API

A single Schwarzschild black hole at the origin of the domain [-243,243]^3,
as described in README.dox. The initial data stems from TwoPunctures, the
boundaries are Sommerfeld boundaries. The script uses exagrype.api, i.e. the
CCZ4 solver of the new Python API. Everything that matters for the benchmark
is configurable on the command line:

- the numerical scheme (--scheme, --rk-order, --ko-sigma, --lopsided),
- the adaptive mesh refinement (--amr-levels),
- the task graph compiler (--compiler),
- the build variant (--variant), which picks the compile mode and the size of
  the setup, and
- the final time (--end-time) and a restart from a checkpoint (--restart),
- the apparent-horizon finder on the data in memory (--ahf-*), a
  moving black hole (--boost) or a binary (--binary-*), which orbits with
  --binary-momentum, and a refinement which follows the punctures
  (--amr-follow).

The build variants are

- debug: Peano's debug build with a tiny setup to check that the code works,
- profile: Peano's build with statistics counters and a reduced setup
  (domain 172, volumes of size 1) which is small enough to profile on one
  node, and
- production: the release build with the setup of README.dox (domain 486,
  volumes of size 0.4, t=100). This one is far too big for a workstation.

Each variant fixes the defaults of --domain-size, --volume-size and
--end-time. Pass them explicitly to override them. The variant also fixes the
radius of the adaptive mesh refinement (1 for debug and profile, 12 for
production), which cannot be overridden.

Adaptive mesh refinement respects the constraints of README.dox: the
maximum volume size (--volume-size) is a hard bound, i.e. the mesh is never
coarser than the regular mesh of this size. The refinement only ever
subdivides cells around the black hole further, by --amr-levels levels of
factor three each within the radius of the variant around the puncture. It is available for
both schemes, and both build the refined mesh before the first time step
(SetupSimulationWithUserCodedRefinementCriterion of exahype2.api.fv and
exahype2.api.rkfd4). The fd4 scheme cannot combine AMR with the Kreiss-Oliger
dissipation yet.

It requires a Peano build with

    --enable-exahype --enable-blockstructured --enable-loadbalancing --enable-exagrype --with-gsl

A run of the fourth-order Finite Differences with lopsided advection and
the Kreiss-Oliger dissipation looks like

    python3 single-black-hole.py --scheme fd4 --rk-order 4 --lopsided --ko-sigma 8.0 \
      --compiler producer-consumer-fusion --variant profile

and Finite Volumes with two additional levels of adaptive mesh refinement
around the black hole are

    python3 single-black-hole.py --scheme fv --amr-levels 2 --variant profile

The script can write two kinds of output into the output directory: binary
checkpoints (--checkpoint-interval) holding the whole solver state, and
visualisation snapshots in Peano's patch file format (--plot-interval), i.e.
solution-CCZ4.peano-patch-file and its companion files. The snapshots
contain all unknowns, see tarch.plotter.api for the tools which read them.
Both are switched off by default. Pass a time interval to switch either
kind on.

"""

import argparse
import math
import os

import peano4.api
import peano4.api.taskgraph.compiler.Compilers
import exahype2.api
import exagrype.api
import toolbox.loadbalancing.api.input.RegularGridGenerator as RegularGridGenerator
import toolbox.loadbalancing.api.input.GridPatchFileReader as GridPatchFileReader
import toolbox.loadbalancing.api.strategies.SplitTrees as SplitTrees
import toolbox.loadbalancing.api.strategies.Decomposition as Decomposition
import toolbox.loadbalancing.api.strategies.MultiscaleTreeTopology as MultiscaleTreeTopology
import toolbox.loadbalancing.api.output.Hardcoded as Hardcoded
from toolbox.loadbalancing.api.strategies.SplitPlan import extract_split_plan


EnforceModes = {
    mode.name.lower(): mode for mode in exagrype.api.FOCCZ4Solver.EnforceCCZ4Constraint
}

## What a build variant fixes: the compile mode and the default setup size
Variants = {
    "debug": dict(
        mode=peano4.api.output.CompileMode.DEBUG,
        domain_size=18.0,
        volume_size=1.2,
        end_time=0.5,
        amr_radius=1.0,
    ),
    "profile": dict(
        mode=peano4.api.output.CompileMode.STATS,
        domain_size=172.0,
        volume_size=1.2,
        end_time=1.0,
        amr_radius=1.0,
    ),
    "production": dict(
        mode=peano4.api.output.CompileMode.RELEASE,
        domain_size=486.0,
        volume_size=0.4,
        end_time=10.0,
        amr_radius=4.0,
    ),
}

## MLIR flavours of the fv kernels: memory layout and optimisation passes (in
## the order they are given to the generator). The argument is the maximum
## size of a single temporary, i.e. of a patch including its halo.
MLIRFlavours = {
    "reuse": lambda max_patch_size: (
        exahype2.api.MemoryLayout.AoS_AllNested,
        [exahype2.api.ReuseMemRefAllocations(max_allocation_size=max_patch_size)],
    ),
    "bare": lambda max_patch_size: (exahype2.api.MemoryLayout.AoS_AllNested, []),
    "flattened": lambda max_patch_size: (exahype2.api.MemoryLayout.AoS_CellDataNested_TemporariesFlattened, []),
    "flattened-move": lambda max_patch_size: (
        exahype2.api.MemoryLayout.AoS_CellDataNested_TemporariesFlattened,
        [exahype2.api.MoveMemRefAllocationsToStart()],
    ),
}

## Load balancings which decide at runtime. Without load balancing (none) or
## with the offline one, there is no entry here.
RuntimeLoadBalancings = {
    "spread-out": "toolbox::loadbalancing::strategies::SpreadOut",
    "spread-out-once-grid-stagnates": "toolbox::loadbalancing::strategies::SpreadOutOnceGridStagnates",
}

MultiscaleTreeTopologyModes = {
    "off": MultiscaleTreeTopology.Mode.Off,
    "on": MultiscaleTreeTopology.Mode.On,
    "on-with-post-smoothing": MultiscaleTreeTopology.Mode.OnWithPostSmoothing,
}

Verbosities = {mode.name.lower(): mode for mode in peano4.api.LoggerVerbosity}


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Single Schwarzschild black hole with ExaGRyPE",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    scheme = parser.add_argument_group("numerical scheme")
    scheme.add_argument(
        "--scheme",
        choices=["fv", "fd4"],
        default="fd4",
        help="fv: Rusanov Finite Volumes with explicit Euler. fd4: fourth-order Finite Differences with Runge-Kutta.",
    )
    scheme.add_argument(
        "--rk-order",
        type=int,
        choices=[1, 2, 3, 4],
        default=4,
        help="Order of the Runge-Kutta time integrator (fd4 only).",
    )
    scheme.add_argument(
        "--ko-sigma",
        type=float,
        default=0.0,
        help="Scaling of the Kreiss-Oliger dissipation (fd4 only). 0 switches the dissipation off.",
    )
    scheme.add_argument(
        "--ko-quantities",
        type=int,
        nargs="+",
        default=None,
        metavar="Q",
        help="Indices of the unknowns which are damped by the Kreiss-Oliger dissipation. Default: all.",
    )
    scheme.add_argument(
        "--lopsided",
        action="store_true",
        help="Discretise the advection terms along the shift with lop-sided stencils (fd4 only). "
        "Without it, the solver adds them with central differences.",
    )
    scheme.add_argument(
        "--enforce-constraints",
        choices=list(EnforceModes),
        default="no",
        help="When to push the solution back onto the algebraic CCZ4 constraints.",
    )

    mesh = parser.add_argument_group("domain and mesh")
    mesh.add_argument(
        "--domain-size",
        type=float,
        default=None,
        help="Edge length of the domain. Default: depends on --variant.",
    )
    mesh.add_argument(
        "--volume-size",
        type=float,
        default=None,
        help="Maximum size of a volume or grid cell. The mesh is a regular 3-adic grid, i.e. the actual size is smaller. Default: depends on --variant.",
    )
    mesh.add_argument(
        "--amr-levels",
        type=int,
        default=0,
        help="Number of additional mesh refinement levels (factor 3 each) around the black hole. 0 yields the regular mesh.",
    )
    mesh.add_argument(
        "--patch-size",
        type=int,
        default=6,
        help="Volumes/grid cells per axis per mesh cell. Has to be even, so no volume centre hits the puncture.",
    )
    mesh.add_argument("--mass", type=float, default=1.0, help="Mass of the black hole.")
    mesh.add_argument(
        "--initial-data",
        choices=["single-black-hole", "flat"],
        default="single-black-hole",
        help="single-black-hole: TwoPunctures. flat: flat spacetime. The mesh does not depend on the data (the refinement criterion looks at the position), i.e. flat is a cheap stand-in for studies of the load balancing. TwoPunctures needs several GB of memory for its setup.",
    )

    time = parser.add_argument_group("time and checkpoints")
    time.add_argument(
        "--end-time",
        type=float,
        default=None,
        help="Final time. Default: depends on --variant.",
    )
    time.add_argument(
        "--checkpoint-interval",
        type=float,
        default=0.0,
        help="Time between two binary checkpoints. 0 switches checkpointing off.",
    )
    time.add_argument(
        "--plot-interval",
        type=float,
        default=0.0,
        help="Time between two visualisation snapshots. 0 switches the snapshots off.",
    )
    time.add_argument(
        "--first-checkpoint",
        type=float,
        default=0.0,
        help="Time stamp of the first checkpoint and of the first snapshot.",
    )
    time.add_argument(
        "--plot-mesh",
        action="store_true",
        help="Write one snapshot of the spacetree only (exahype2.api.PlotGrid, no solution data) at --first-checkpoint into the subdirectory illustrations of the output directory.",
    )
    time.add_argument(
        "--plot-along-x-axis",
        action="store_true",
        help="Restrict the visualisation snapshots to the patches along the x-axis, i.e. through the puncture.",
    )
    time.add_argument(
        "--plot-precision",
        type=int,
        default=10,
        help="Significant digits per value in the visualisation snapshots. Checkpoints are lossless.",
    )
    time.add_argument(
        "--restart",
        type=float,
        nargs="?",
        const=-1.0,
        default=None,
        metavar="T",
        help="Continue from the checkpoint at time T in the output directory, or from the latest one without T, instead of the initial data. The horizon finder continues from its state at that checkpoint.",
    )

    ahf = parser.add_argument_group(
        "in-memory horizon finder, see exagrype.api.CollectRegion"
    )
    ahf.add_argument(
        "--ahf-interval",
        type=float,
        default=0.0,
        help="Time between two searches for the apparent horizon(s) on the data in memory. 0 switches the finder off.",
    )
    ahf.add_argument(
        "--ahf-half-width",
        type=float,
        default=2.0,
        help="Half width of the box around the black hole(s) whose data the finder gets.",
    )
    ahf.add_argument(
        "--ahf-lmax",
        type=int,
        default=4,
        help="Highest spherical harmonic degree of the horizon surfaces.",
    )
    ahf.add_argument(
        "--ahf-support",
        type=float,
        default=None,
        help="Support radius of the finder's interpolation in volume widths. Default: 2.5 for one black hole, 3.6 for two.",
    )
    ahf.add_argument(
        "--ahf-follow",
        action="store_true",
        help="Move the box with the black hole(s) to where they will be at the next search.",
    )
    ahf.add_argument(
        "--ahf-max-puncture-speed",
        type=float,
        default=1.0,
        help="One black hole: reject a puncture position further from the predicted one than this speed allows, and look for the puncture near the prediction instead. 0 switches the check off.",
    )
    ahf.add_argument(
        "--ahf-auto-size",
        action="store_true",
        help="Resize the box after each search to what the horizon(s) need.",
    )
    ahf.add_argument(
        "--ahf-max-half-width",
        type=float,
        default=4.0,
        help="Upper bound of the half width for --ahf-auto-size and --ahf-retry.",
    )
    ahf.add_argument(
        "--ahf-min-margin",
        type=float,
        default=2.0,
        help="--ahf-auto-size and --ahf-retry: room in volume widths which the box keeps beyond the horizon and the interpolation support.",
    )
    ahf.add_argument(
        "--ahf-retry",
        action="store_true",
        help="One black hole, blocking search: if the finder needs data beyond the box, grow the box and search again after the next time step.",
    )
    ahf.add_argument(
        "--ahf-async",
        action="store_true",
        help="Run the finder in a background thread, i.e. the simulation does not wait for it.",
    )
    ahf.add_argument(
        "--ahf-common-always",
        action="store_true",
        help="Two black holes: look for a common horizon at every search, not only when the finder plans one.",
    )
    ahf.add_argument(
        "--amr-follow",
        action="store_true",
        help="Refine within --amr-radius of the punctures which the finder tracks, plus their initial positions, instead of around the origin only. Requires --ahf-interval.",
    )
    ahf.add_argument(
        "--boost",
        type=float,
        default=0.0,
        help="Linear momentum of the black hole along x (Bowen-York), so it moves through the mesh. 0 is the Schwarzschild black hole at rest.",
    )
    ahf.add_argument(
        "--binary-separation",
        type=float,
        default=0.0,
        help="Start with two black holes at (+-D/2,0,0) of bare mass --binary-bare-mass each instead of one (Brill-Lindquist data).",
    )
    ahf.add_argument(
        "--binary-bare-mass",
        type=float,
        default=0.46477,
        help="Bare mass of each black hole of --binary-separation (default: the data sets of the finder's integration test).",
    )
    ahf.add_argument(
        "--binary-mass-ratio",
        type=float,
        default=1.0,
        help="Ratio q of the bare masses of the black holes at +D/2 and -D/2 of --binary-separation. They keep the sum 2 times --binary-bare-mass, i.e. they are 2q/(1+q) and 2/(1+q) times --binary-bare-mass.",
    )
    ahf.add_argument(
        "--binary-momentum",
        type=float,
        default=0.0,
        help="Linear momentum along y of the black hole at +D/2 of --binary-separation, the other one gets the opposite one, so the binary orbits (Bowen-York). 0: the black holes start at rest and fall head-on.",
    )

    balancing = parser.add_argument_group("load balancing")
    balancing.add_argument(
        "--load-balancing",
        choices=["offline", "none"] + list(RuntimeLoadBalancings),
        default="offline",
        help="offline: Decomposition of the mesh, computed offline. If --mesh-file is given, it loads in previously stored mesh file, otherwise assumes the input mesh is regular. none: A single tree. spread-out and spread-out-once-grid-stagnates: Dynamic load balancing at runtime.",
    )
    balancing.add_argument(
        "--mesh-file",
        default=None,
        help="Index file of a mesh snapshot (the mesh-*.peano-patch-file which --plot-mesh writes into the subdirectory illustrations). The offline load balancing decomposes this mesh instead of the regular one. The mesh has to be the one which the run constructs, i.e. use the same --domain-size, --volume-size, --patch-size and --amr-levels.",
    )
    balancing.add_argument(
        "--mesh-snapshot",
        type=int,
        default=GridPatchFileReader.LAST_SNAPSHOT,
        help="Snapshot of --mesh-file to use if the file holds several. Counted from 0, negative numbers count from the end (the default picks the last one).",
    )
    balancing.add_argument(
        "--decomposition",
        choices=[
            "equidistant",
            "multiscale-quantised",
        ],
        default="equidistant",
        help="Chunk sizes of the offline load balancing. equidistant: every tree gets the same number of cells. multiscale-quantised: the cuts move from their equidistant positions to the edges of coarse cells, the coarsest level first, as far as --quantised-tolerance allows, such that fewer trees share a cell (also on adaptive meshes, with --mesh-file).",
    )
    balancing.add_argument(
        "--quantised-tolerance",
        type=float,
        default=0.5,
        help="Largest relative deviation of a chunk from the optimum (--decomposition multiscale-quantised).",
    )
    balancing.add_argument(
        "--multiscale-tree-topology",
        nargs="?",
        choices=list(MultiscaleTreeTopologyModes),
        const="on",
        default="off",
        help="Third pass of the offline decomposition: multiscale tree topologies fork one coarse cell and split again, i.e. the trees form a hierarchy. Trees which share a mixed cell without tree 0 form a hierarchy, too: one of them forks the others. The option without a value means on. on-with-post-smoothing: additionally, one largest and one smallest tree exchange cells with their neighbours along the space-filling curve.",
    )
    balancing.add_argument(
        "--trees",
        type=int,
        default=os.cpu_count(),
        help="Number of trees (subdomains) per rank of the offline load balancing. Use one tree per thread.",
    )
    balancing.add_argument(
        "--ranks",
        type=int,
        default=1,
        help="Number of MPI ranks of the run, over which the offline load balancing distributes the trees round robin. Has to match the number of ranks passed to mpirun.",
    )

    build = parser.add_argument_group("build")
    build.add_argument(
        "--compiler",
        choices=list(peano4.api.taskgraph.compiler.Compilers.COMPILERS),
        default="producer-consumer-fusion",
        help="Task graph compiler, i.e. how time step tasks are mapped onto mesh traversals.",
    )
    build.add_argument(
        "--mlir",
        action="store_true",
        help="Compile the time stepping kernels on the CPU through xDSL/MLIR (serial, AoS) instead of the generic C++ generator.",
    )
    build.add_argument(
        "--mlir-flavour",
        choices=list(MLIRFlavours),
        default="reuse",
        help="Flavour of the MLIR kernels (only with --mlir and --scheme fv). reuse: all data nested, pass ReuseMemRefAllocations. bare: all data nested, no passes. flattened: cell data nested but temporaries flattened, no passes. flattened-move: as flattened plus pass MoveMemRefAllocationsToStart.",
    )
    build.add_argument(
        "--variant",
        choices=list(Variants),
        default="production",
        help="Build variant: compile mode and default size of the setup.",
    )
    build.add_argument("--verbosity", choices=list(Verbosities), default="text")
    build.add_argument(
        "--output-directory",
        default=".",
        help="Directory the code is generated into and the checkpoints are written to.",
    )
    build.add_argument(
        "--peano-directory",
        default="../../../",
        help="Root of the Peano installation.",
    )
    build.add_argument(
        "--no-build",
        action="store_true",
        help="Generate the code but do not compile it.",
    )
    build.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not run make clean before the build.",
    )

    arguments = parser.parse_args()

    for key, value in Variants[arguments.variant].items():
        if key != "mode" and getattr(arguments, key, None) is None:
            setattr(arguments, key, value)

    if arguments.patch_size % 2 != 0:
        parser.error("--patch-size has to be even")
    if arguments.scheme == "fv" and (arguments.ko_sigma > 0.0 or arguments.lopsided):
        parser.error("--ko-sigma and --lopsided require --scheme fd4")
    if arguments.mlir and arguments.ko_sigma > 0.0:
        parser.error("--mlir does not support --ko-sigma: the dissipation scheme has no MLIR generator")
    if arguments.ko_quantities is not None and arguments.ko_sigma <= 0.0:
        parser.error("--ko-quantities requires --ko-sigma > 0")
    if arguments.mlir_flavour != "reuse" and (not arguments.mlir or arguments.scheme != "fv"):
        parser.error("--mlir-flavour other than reuse requires --mlir and --scheme fv")
    if arguments.amr_levels < 0:
        parser.error("--amr-levels must not be negative")
    if (
        arguments.amr_levels > 0
        and arguments.scheme == "fd4"
        and arguments.ko_sigma > 0.0
    ):
        parser.error("--amr-levels with --scheme fd4 does not support --ko-sigma yet")
    if arguments.trees < 1 or arguments.ranks < 1:
        parser.error("--trees and --ranks have to be at least 1")
    if arguments.load_balancing == "offline" and arguments.trees * arguments.ranks < 2:
        parser.error("The offline load balancing needs at least 2 trees over all ranks")
    if arguments.mesh_file is not None and arguments.load_balancing != "offline":
        parser.error("--mesh-file requires --load-balancing offline")
    if arguments.quantised_tolerance < 0.0:
        parser.error("--quantised-tolerance must not be negative")
    if arguments.checkpoint_interval < 0.0 or arguments.plot_interval < 0.0:
        parser.error("--checkpoint-interval and --plot-interval must not be negative")
    if arguments.ahf_interval < 0.0 or arguments.ahf_lmax < 1:
        parser.error("--ahf-interval must not be negative and --ahf-lmax has to be at least 1")
    if arguments.amr_follow and arguments.ahf_interval == 0.0:
        parser.error("--amr-follow requires --ahf-interval > 0")
    if arguments.boost != 0.0 and arguments.binary_separation > 0.0:
        parser.error("--boost and --binary-separation exclude each other")
    if arguments.initial_data == "flat" and (
        arguments.boost != 0.0 or arguments.binary_separation > 0.0
    ):
        parser.error("--initial-data flat excludes --boost and --binary-separation")
    if not math.isfinite(arguments.binary_mass_ratio) or arguments.binary_mass_ratio <= 0.0:
        parser.error("--binary-mass-ratio has to be positive and finite")
    if arguments.binary_momentum != 0.0 and arguments.binary_separation <= 0.0:
        parser.error("--binary-momentum requires --binary-separation")
    if arguments.ahf_retry and (arguments.ahf_async or arguments.binary_separation > 0.0):
        parser.error("--ahf-retry needs a single black hole and no --ahf-async")
    return arguments


def black_holes(arguments):
    """! x, y, z and mass of each black hole at the start"""
    if arguments.binary_separation > 0.0:
        x = 0.5 * arguments.binary_separation
        plus, minus = binary_bare_masses(arguments)
        return [
            (x, 0.0, 0.0, plus),
            (-x, 0.0, 0.0, minus),
        ]
    return [(0.0, 0.0, 0.0, arguments.mass)]


def binary_bare_masses(arguments):
    """! Bare masses of the black holes at +D/2 and -D/2"""
    q = arguments.binary_mass_ratio
    return (
        2.0 * q / (1.0 + q) * arguments.binary_bare_mass,
        2.0 / (1.0 + q) * arguments.binary_bare_mass,
    )


def create_numerical_scheme(solver, arguments):
    """! Assign numerical scheme, grid construction and checkpoint plotter to solver"""
    if arguments.scheme == "fv":
        package = exahype2.api.fv
        solver.numerical_scheme = exahype2.api.fv.RusanovWithExplicitEuler(
            solver,
            arguments.patch_size,
            min_volume_size=min_volume_size(arguments),
            max_volume_size=arguments.volume_size,
        )
        if arguments.mlir:
            max_patch_size = pow(arguments.patch_size + 2, 3) * solver.unknowns
            layout, passes = MLIRFlavours[arguments.mlir_flavour](max_patch_size)
            solver.numerical_scheme._generator = exahype2.api.fv.RusanovWithExplicitEulerGenerator(solver,
                {exahype2.api.KernelFusion.SingleTask: [
                    (exahype2.api.Target.Serial, True, exahype2.api.OutputLanguage.MLIR, layout, passes)
                    ]}
            )
    else:
        package = exahype2.api.rkfd4
        Kernel = exahype2.api.rkfd4.CentralDifferencesWithRungeKutta.RightHandSideKernel
        options = {}
        if arguments.lopsided:
            options = dict(
                right_hand_side_kernel=Kernel.CentralDifferencesWithLopsidedAdvection,
                advection_velocity=exagrype.api.FOCCZ4Solver.ADVECTION_VELOCITY,
                advected_quantities=solver.advected_quantities(),
            )
        if arguments.ko_sigma > 0.0:
            solver.numerical_scheme = exagrype.api.FD4WithKODissipation(
                solver,
                arguments.patch_size,
                rk_order=arguments.rk_order,
                kreiss_oliger_sigma=arguments.ko_sigma,
                quantities=arguments.ko_quantities,
                min_volume_size=min_volume_size(arguments),
                max_volume_size=arguments.volume_size,
                **options,
            )
        else:
            solver.numerical_scheme = (
                exahype2.api.rkfd4.CentralDifferencesWithRungeKutta(
                    solver,
                    arguments.patch_size,
                    rk_order=arguments.rk_order,
                    min_volume_size=min_volume_size(arguments),
                    max_volume_size=arguments.volume_size,
                    **options,
                )
            )
            if arguments.mlir:
                max_patch_size = pow(arguments.patch_size + 2, 3) * solver.unknowns
                solver.numerical_scheme._generator = exahype2.api.rkfd4.CentralDifferencesWithRungeKuttaGenerator(solver, 
                    {exahype2.api.KernelFusion.SingleTask: [(exahype2.api.Target.Serial, True, exahype2.api.OutputLanguage.MLIR, exahype2.api.MemoryLayout.AoS_AllNested, [exahype2.api.ReuseMemRefAllocations(max_allocation_size=max_patch_size)])]}
                )


    # Both schemes build the mesh which the refinement criterion asks for
    # before the first time step
    solver.grid_construction = package.SetupSimulationWithUserCodedRefinementCriterion(
        solver,
        volume_size=arguments.volume_size,
        min_volume_size=min_volume_size(arguments),
    )
    if arguments.restart is not None:
        solver.grid_construction = package.LoadCheckpoint(
            solver,
            output_path=arguments.output_directory,
            time_stamp=arguments.restart if arguments.restart >= 0.0 else None,
        )
    if arguments.checkpoint_interval > 0.0:
        solver.add_plotter(
            package.WriteCheckpoint(
                solver,
                first_plot_time_stamp=arguments.first_checkpoint,
                time_in_between_plots=arguments.checkpoint_interval,
                output_path=arguments.output_directory,
            )
        )
    if arguments.plot_mesh:
        # The mesh is static, i.e. one snapshot suffices: the next one is
        # scheduled beyond any end time.
        solver.add_plotter(
            exahype2.api.PlotGrid(
                solver,
                first_plot_time_stamp=arguments.first_checkpoint,
                time_in_between_plots=1.0e9,
                output_path=os.path.join(arguments.output_directory, "illustrations"),
            )
        )
    if arguments.plot_interval > 0.0:
        plotter = package.PlotAsVTKFile(
            solver,
            first_plot_time_stamp=arguments.first_checkpoint,
            time_in_between_plots=arguments.plot_interval,
            plotter_precision=arguments.plot_precision,
            output_path=arguments.output_directory,
        )
        solver.add_plotter(plotter)
        if arguments.plot_along_x_axis:
            plotter.add_plot_filter(
                [-arguments.domain_size / 2.0, -0.01, -0.01],
                [arguments.domain_size, 0.02, 0.02],
            )
    if arguments.ahf_interval > 0.0:
        solver.add_plotter(
            exagrype.api.CollectRegion(
                solver,
                first_time_stamp=arguments.first_checkpoint,
                time_in_between=arguments.ahf_interval,
                black_holes=black_holes(arguments),
                half_width=arguments.ahf_half_width,
                lmax=arguments.ahf_lmax,
                support_in_volumes=arguments.ahf_support,
                follow=arguments.ahf_follow,
                max_puncture_speed=arguments.ahf_max_puncture_speed,
                common_always=arguments.ahf_common_always,
                auto_size=arguments.ahf_auto_size,
                max_half_width=arguments.ahf_max_half_width,
                min_margin_in_volumes=arguments.ahf_min_margin,
                retry=arguments.ahf_retry,
                async_search=arguments.ahf_async,
                output_path=arguments.output_directory,
            )
        )


def add_refinement_around_punctures(solver, arguments):
    """! Refine around the punctures which the in-memory horizon finder tracks

    The finder publishes the punctures of its last search as refinement
    points (exagrype::horizons::RegionBuffer::refinementPoint()). Before the
    first search, there are none, and the grid construction runs before it,
    so the criterion also refines around the initial positions.

    The criterion only refines: Peano erases a parent only if its whole
    neighbourhood asks for it, which the thin trail behind a moving black
    hole never does, see
    src/exagrype/horizons/adrs/0004-amr-follow-only-refines.md.
    """
    initial = "".join(
        f"  r2 = std::min(r2, tarch::la::norm2Squared(x - tarch::la::Vector<Dimensions, double>({{{bh[0]!r}, {bh[1]!r}, {bh[2]!r}}})));\n"
        for bh in black_holes(arguments)
    )
    solver.add_user_solver_includes('#include "exagrype/horizons/RegionBuffer.h"\n')
    solver.add_pde_term(
        exahype2.api.RefineErasePointwisely(
            implementation=f"""
  const ::exagrype::horizons::RegionBuffer& buffer = ::exagrype::horizons::RegionBuffer::getInstance();
  double r2 = std::numeric_limits<double>::infinity();
  for (int i = 0; i < buffer.numberOfRefinementPoints(); i++) {{
    const ::exagrype::horizons::Point p = buffer.refinementPoint(i);
    r2 = std::min(r2, tarch::la::norm2Squared(x - tarch::la::Vector<Dimensions, double>({{p[0], p[1], p[2]}})));
  }}
{initial}  if (r2 < {arguments.amr_radius ** 2}) *refinementCommand = ::exahype2::RefinementCommand::Refine;
"""
        )
    )


def actual_volume_size(arguments):
    """! Size of a volume/grid cell the regular 3-adic mesh yields"""
    cell_size = arguments.domain_size
    while cell_size >= arguments.volume_size * arguments.patch_size:
        cell_size /= 3.0
    return cell_size / arguments.patch_size


def min_volume_size(arguments):
    """! Volumes of this size or bigger may still be refined.

    The regular mesh of --volume-size is the coarsest mesh the benchmark
    allows (README.dox), so the AMR levels sit on top of its actual volume
    size. Refining a cell yields volumes strictly smaller than the bound, so
    the bound is the volume size of the second-finest level, slightly
    reduced to be robust against rounding. Without AMR levels, the bound
    would exceed the --volume-size. It is capped there, which is still above the
    volume size of the regular mesh, i.e. the mesh stays regular.
    """
    return min(
        actual_volume_size(arguments) / 3.0 ** (arguments.amr_levels - 1) * 0.99,
        arguments.volume_size,
    )


def regular_mesh_levels(arguments):
    """! Number of refinement levels of the regular 3-adic mesh (see actual_volume_size())"""
    levels = 0
    cell_size = arguments.domain_size
    while cell_size >= arguments.volume_size * arguments.patch_size:
        cell_size /= 3.0
        levels += 1
    return levels


def read_mesh_file(arguments):
    """! Tree of the snapshot --mesh-file, checked against the domain of the run

    The files hold six digits only. The domain of the run is passed on, as the
    load balancing derives the mesh widths of its splits from it.
    """
    return GridPatchFileReader.GridPatchIndexFileReader(
        index_file=arguments.mesh_file,
        snapshot=arguments.mesh_snapshot,
        dimensions=3,
        domain_offset=[-arguments.domain_size / 2.0] * 3,
        domain_size=[arguments.domain_size] * 3,
        merge_subtrees=True,
    )


def create_load_balancing(arguments):
    """! Name and constructor arguments of the load balancing strategy

    The offline load balancing splits the regular mesh into arguments.trees trees per
    rank of the same number of cells, i.e. the outcome SpreadOutOnceGridStagnates
    aims for. The splits are computed offline on a synthetic regular tree
    along the space-filling curve, and the trees are distributed round robin
    over arguments.ranks ranks. AMR levels
    do not enter, as the splits fire once the mesh has reached the regular
    mesh and are bottom-up.

    With --mesh-file, the splits are computed on the mesh of this snapshot
    instead, i.e. the AMR levels do enter. The mesh has to be the one which
    the run constructs: its domain has to match the one of the run.
    """
    if arguments.load_balancing in RuntimeLoadBalancings:
        return (
            RuntimeLoadBalancings[arguments.load_balancing],
            "new ::exahype2::LoadBalancingConfiguration()",
        )

    number_of_trees = arguments.trees * arguments.ranks
    if arguments.mesh_file is not None:
        tree = read_mesh_file(arguments)
    else:
        tree = RegularGridGenerator.RegularGridGenerator(
            max_level=regular_mesh_levels(arguments),
            dimensions=3,
            domain_offset=[-arguments.domain_size / 2.0] * 3,
            domain_size=[arguments.domain_size] * 3,
        )
    if arguments.decomposition == "multiscale-quantised":
        decomposition = Decomposition.multiscale_quantised_splitting(
            peano_tree=tree,
            number_of_subtrees=number_of_trees,
            maximum_imbalance=arguments.quantised_tolerance,
            periodic_BC=[False, False, False],
        )
    else:
        decomposition = Decomposition.equidistant_splitting(
            peano_tree=tree,
            number_of_subtrees=number_of_trees,
        )
    SplitTrees.split_tree(
        tree,
        decomposition=decomposition,
        periodic_BC=[False, False, False],
        multiscale_tree_topology=MultiscaleTreeTopologyModes[
            arguments.multiscale_tree_topology
        ],
    )
    # On adaptive meshes, the decomposition can yield fewer trees than the
    # number requested (it cannot cut every chunk): the plan only holds the
    # trees which receive cells. The ranks are assigned to these.
    actual_trees = max((split.target for split in extract_split_plan(tree)), default=0) + 1
    if actual_trees != number_of_trees:
        print(f"The decomposition yields {actual_trees} trees, not the {number_of_trees} requested")
    destination_ranks = Hardcoded.assign_trees_to_ranks_round_Robin(
        number_of_subtrees=actual_trees, max_ranks=arguments.ranks
    )
    configuration, _ = Hardcoded.create_constructor_initialisation_string(
        tree, destination_ranks
    )
    return "toolbox::loadbalancing::strategies::Hardcoded", configuration


def main():
    arguments = parse_arguments()
    # Set before anything else, as e.g. the offline load balancing only draws
    # its decomposition if the logger is already in visualisation mode
    peano4.api.Logger().verbosity = Verbosities[arguments.verbosity]

    project = exahype2.api.Project(
        namespace=["benchmarks", "exagrype", "singleblackhole"],
        project_name="single-black-hole",
        directory=arguments.output_directory,
        executable="single-black-hole",
    )

    solver = exagrype.api.FOCCZ4Solver(
        "CCZ4",
        # kappa1 not multiplied with the lapse, which collapses near the
        # puncture (src/exagrype/ccz4/adrs/0012-a-switch-selects-alpha-kappa1-instead-of-kappa1.md)
        parameters={"CCZ4b": 1, "CCZ4s": 1, "CCZ4k1Rescaled": 1},
    )
    if arguments.initial_data == "flat":
        initial_values = exagrype.api.initialvalues.flat()
    elif arguments.binary_separation > 0.0:
        plus, minus = binary_bare_masses(arguments)
        initial_values = exagrype.api.initialvalues.binary_black_hole(
            bare_mass=plus,
            separation=arguments.binary_separation,
            momentum=(0.0, arguments.binary_momentum, 0.0),
            bare_mass_minus=minus,
        )
    elif arguments.boost != 0.0:
        initial_values = exagrype.api.initialvalues.boosted_black_hole(
            mass=arguments.mass, momentum=(arguments.boost, 0.0, 0.0)
        )
    else:
        initial_values = exagrype.api.initialvalues.single_black_hole(
            mass=arguments.mass
        )
    solver.add_pde_term(initial_values)
    solver.enforce_ccz4_constraint(EnforceModes[arguments.enforce_constraints])
    solver.add_pde_term(
        exahype2.api.SommerfeldBoundaryConditions(
            implementation="::exagrype::initialvalues::flat(Q, x, 0.0);"
        )
    )
    # The criterion never asks for an erase. The mesh is a function of the
    # position only, i.e. it is static, and it never coarsens below the
    # regular mesh anyway. Without AMR levels, the volume size bound keeps
    # the mesh regular.
    if arguments.amr_follow:
        add_refinement_around_punctures(solver, arguments)
    else:
        solver.add_pde_term(
            exahype2.api.RefineErasePointwisely(
                implementation=f"""
  const double r2 = tarch::la::norm2Squared(x);
  if (r2 < {arguments.amr_radius ** 2}) *refinementCommand = ::exahype2::RefinementCommand::Refine;
"""
            )
        )
    create_numerical_scheme(solver, arguments)
    project.add_solver(solver)

    # Without a limit, some task graph compilers and fusion implementations
    # hold back so many tasks during the setup that we run out of memory
    project.max_number_of_held_back_tasks = 2000

    project.compiler = peano4.api.taskgraph.compiler.Compilers.COMPILERS[
        arguments.compiler
    ]

    half_size = arguments.domain_size / 2.0
    project.set_global_simulation_parameters(
        dimensions=3,
        offset=[-half_size] * 3,
        size=[arguments.domain_size] * 3,
        min_end_time=arguments.end_time,
        max_end_time=arguments.end_time,
        periodic_BC=[False, False, False],
    )

    # Without a load balancing, the domain is never split, i.e. there is one tree
    if arguments.load_balancing != "none":
        project.set_load_balancing(*create_load_balancing(arguments))

    project.set_Peano4_installation(
        arguments.peano_directory, Variants[arguments.variant]["mode"]
    )
    peano4_project = project.generate_Peano4_project(
        verbosity=Verbosities[arguments.verbosity]
    )
    peano4_project.generate()

    h = actual_volume_size(arguments)
    print(
        f"Volume size {h:.6g} ({round(arguments.domain_size / h)} volumes per axis), "
        f"scheme {arguments.scheme}, {arguments.amr_levels} AMR levels, "
        f"variant {arguments.variant}, compiler {arguments.compiler}, "
        f"end time {arguments.end_time}"
    )

    if not arguments.no_build:
        peano4_project.build(make_clean_first=not arguments.no_clean)


if __name__ == "__main__":
    main()
