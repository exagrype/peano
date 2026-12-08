# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
"""!

Integration test of the single black hole benchmark

Generates, builds and runs single-black-hole.py for Finite Volumes (fv) and for
fourth-order Finite Differences with fourth-order Runge-Kutta (rk4fd4), with
every task graph compiler of the registry
@ref peano4.api.taskgraph.compiler.Compilers, on the regular mesh (0 AMR levels)
and with 1, 2 and 3 additional AMR levels around the puncture.

The starting point is the build variant profile of the benchmark, i.e. its
compile mode and its maximum volume size. The domain, however, is a third of the
one of the variant, which yields the very same volume size on the regular mesh
with 27 times fewer cells, and the refinement radius is smaller than the default
of the benchmark. Otherwise, the runs do not fit into the memory of a
workstation. The boundary does not reach the puncture within the short
simulated time.

     python3 integration-study.py --work-directory /scratch/single-black-hole

There is no exact solution. A run hence has to

- build, run, and reach the end time without a time step size which is not finite,
- use the expected trees (more than one with load balancing, one without it),
- yield the finest volume size which its number of AMR levels stands for, and
- reproduce the reference of its scheme and number of AMR levels, i.e. the first
  successful run of the study, which is sequential with the load balancing
  spread-out if nothing is restricted.

The study compares the last snapshot, which is restricted to the patches along the
x-axis, i.e. through the puncture: The meshes, the time stamps and all unknowns
have to agree up to --tolerance. The study does not check whether AMR improves
the solution.

A set, i.e. one task graph compiler with one numerical scheme, stops at its first
failure: The study skips its remaining AMR levels, and it does not run it with the
load balancings that follow. All other sets continue. The study ends with a table
of the verdicts of all sets.

All of this is done with the load balancing
toolbox::loadbalancing::strategies::SpreadOut (spread-out) only. Unlike the other
studies, this one never runs with a single tree (none), i.e. without load
balancing, by default. Pass --load-balancing none spread-out to add these runs
first.

The runs live in
<work directory>/<load balancing>/<compiler>/<scheme>/amr-<levels>. Finished
runs in the work directory are reused. The script has no timeout: If a run hangs,
terminate its executable with kill (SIGTERM), so the study records a failure and
continues.

"""
import argparse
import itertools
import os
import re
import subprocess
import sys

import numpy as np

Here = os.path.dirname(os.path.abspath(__file__))
PeanoRoot = os.path.abspath(os.path.join(Here, "..", "..", ".."))
sys.path.insert(0, os.path.join(PeanoRoot, "src"))

import peano4.api.taskgraph.compiler.Compilers
from tarch.plotter.api.input.PatchFileParser import PatchFileParser
from tarch.plotter.api.notebook import read_snapshots

Executable = "single-black-hole"
PatchFile = "solution-CCZ4.peano-patch-file"

## Schemes of the study, mapped onto the arguments of single-black-hole.py
Schemes = {
    "fv": ["--scheme", "fv"],
    "rk4fd4": ["--scheme", "fd4", "--rk-order", "4"],
}

Compilers = list(peano4.api.taskgraph.compiler.Compilers.COMPILERS)
## Unlike the other studies, this one never runs without load balancing (none)
## unless it is asked to with --load-balancing
LoadBalancings = ["spread-out"]
AMRLevels = [0, 1, 2, 3]

Variant = "profile"
## A third of the domain of the variant, see the description on top
DomainSize = 172.0 / 3.0
## Maximum volume size of the variant
VolumeSize = 1.2
PatchSize = 6
AMRRadius = 2.0
## Simulated time per number of AMR levels: The finer the mesh, the smaller the
## time step size and the more expensive a step, i.e. the more AMR levels, the
## earlier the run stops. Both schemes build the refined mesh before the first
## time step (SetupSimulationWithUserCodedRefinementCriterion). Before
## 2026-12-06, rk4fd4 started on the regular mesh, whose time step size is some
## 0.09, and refined one level per time step, i.e. it only reached the finest
## mesh of three AMR levels at t=0.128, after the end time of 0.1.
EndTimes = {0: 0.3, 1: 0.3, 2: 0.2, 3: 0.1}


def end_time_of(args, levels):
    """!
    Simulated time of a run: --end-time if given, and the one of its AMR levels otherwise
    """
    return args.end_time if args.end_time is not None else EndTimes[levels]


def regular_volume_size():
    """! Volume size of the regular 3-adic mesh, see single-black-hole.py"""
    cell_size = DomainSize
    while cell_size >= VolumeSize * PatchSize:
        cell_size /= 3.0
    return cell_size / PatchSize


def generator_arguments(load_balancing, compiler, scheme, levels, end_time, directory):
    """!
    Command line of single-black-hole.py which builds one run

    @return [str]
      The command, including the Python interpreter.
    """
    return [
        sys.executable,
        os.path.join(Here, "single-black-hole.py"),
        *Schemes[scheme],
        "--variant",
        Variant,
        "--domain-size",
        repr(DomainSize),
        "--volume-size",
        repr(VolumeSize),
        "--patch-size",
        str(PatchSize),
        "--amr-levels",
        str(levels),
        "--amr-radius",
        repr(AMRRadius),
        "--end-time",
        repr(end_time),
        "--plot-interval",
        repr(end_time),
        "--plot-along-x-axis",
        "--checkpoint-interval",
        "0",
        "--compiler",
        compiler,
        "--load-balancing",
        load_balancing,
        "--verbosity",
        "text",
        "--output-directory",
        directory,
        "--peano-directory",
        PeanoRoot,
    ]


def build_and_run(directory, command):
    """!
    Generate, build and run one setup, unless the work directory holds its run

    @param directory: str
      Directory of the run.
    @param command: [str]
      Command which generates and builds the code, see generator_arguments().
    """
    if os.path.exists(os.path.join(directory, "run.log")):
        return
    os.makedirs(directory, exist_ok=True)
    executable = os.path.join(directory, Executable)
    if os.path.exists(executable):
        os.remove(executable)
    environment = dict(os.environ)
    environment["PYTHONPATH"] = (
        os.path.join(PeanoRoot, "src") + os.pathsep + environment.get("PYTHONPATH", "")
    )
    with open(os.path.join(directory, "generate.log"), "w") as log:
        subprocess.run(
            command,
            cwd=directory,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    # A failed compilation does not change the exit code of the generator
    if not os.path.exists(executable):
        raise RuntimeError(f"build failed, see {directory}/generate.log")
    with open(os.path.join(directory, "run.log.tmp"), "w") as log:
        subprocess.run(
            ["./" + Executable],
            cwd=directory,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    os.rename(
        os.path.join(directory, "run.log.tmp"), os.path.join(directory, "run.log")
    )


def number_of_trees(log_file):
    """!
    Maximum number of trees which a run reports

    The load balancing statistics write lines such as "8 tree(s): ..." into the
    log. Without load balancing, there are no such lines and there is one tree.

    @param log_file: str
      Log of the run.
    @return int
      Maximum number of trees.
    """
    with open(log_file, errors="ignore") as log:
        return max(
            (int(n) for line in log for n in re.findall(r"(\d+) tree\(s\):", line)),
            default=1,
        )


def tree_failure(load_balancing, trees):
    """!
    Check that a run has used the trees which its load balancing stands for

    A run with load balancing which never splits the domain tests nothing.

    @return str
      The failure, or None.
    """
    if load_balancing == "none" and trees != 1:
        return f"{trees} trees although there is no load balancing"
    if load_balancing != "none" and trees < 2:
        return "the load balancing never split the domain"
    return None


def time_step_sizes(log_file):
    """!
    Time step sizes which a run reports, one per time step

    @return [float]
      The time step sizes.
    """
    with open(log_file, errors="ignore") as log:
        return [
            float(match)
            for line in log
            for match in re.findall(r"t=[^,\s]+, new dt=(\S+)", line)
        ]


def last_snapshot(directory):
    """!
    Last snapshot of a run

    @return (float, dict)
      Time stamp, and the values of all patches. The key of a patch is its
      offset and size, the value an array [volume][unknown].
    """
    time_stamp, files = read_snapshots(os.path.join(directory, PatchFile))[-1]
    patches = {}
    for file_name in files:
        parser = PatchFileParser(file_name, "", 0)
        parser.parse_file()
        for attributes in parser.unknown_attributes.values():
            for patch in attributes.cell_data:
                key = tuple(round(float(x), 6) for x in (*patch.offset, *patch.size))
                values = np.array(patch.values, dtype=float)
                patches[key] = values.reshape(-1, attributes.unknowns)
    return time_stamp, patches


def comparison_failure(reference, solution, tolerance):
    """!
    Compare two snapshots, see last_snapshot()

    The difference of each unknown is relative to the maximum absolute value of
    this unknown in the reference, or absolute if this maximum is below one.

    @return str
      The failure, or None.
    """
    reference_time, reference_patches = reference
    time_stamp, patches = solution
    if abs(time_stamp - reference_time) > tolerance * abs(reference_time):
        return f"last snapshot at t={time_stamp} instead of t={reference_time}"
    if patches.keys() != reference_patches.keys():
        return (
            f"the mesh differs: {len(patches.keys() - reference_patches.keys())} patches "
            f"are not in the reference, {len(reference_patches.keys() - patches.keys())} are missing"
        )
    keys = sorted(patches)
    expected = np.concatenate([reference_patches[key] for key in keys])
    actual = np.concatenate([patches[key] for key in keys])
    scale = np.maximum(np.max(np.abs(expected), axis=0), 1.0)
    difference = np.max(np.abs(actual - expected), axis=0) / scale
    worst = int(np.argmax(difference))
    print(f"maximum difference to the reference: {difference[worst]:.3e}")
    if not difference[worst] <= tolerance:
        return f"unknown {worst} differs by {difference[worst]:.3e}"
    return None


def check(load_balancing, compiler, scheme, levels, references, args):
    """!
    Run and check one setup

    @param references: dict
      Maps (scheme, AMR levels) onto (name, snapshot) of the reference run. A
      successful run without a reference becomes the reference.
    @return str
      The failure, or None.
    """
    name = os.path.join(load_balancing, compiler, scheme, f"amr-{levels}")
    directory = os.path.join(os.path.abspath(args.work_directory), name)
    print(f"build and run {name}", flush=True)
    build_and_run(
        directory,
        generator_arguments(
            load_balancing,
            compiler,
            scheme,
            levels,
            end_time_of(args, levels),
            directory,
        ),
    )
    log_file = os.path.join(directory, "run.log")
    trees = number_of_trees(log_file)
    time_steps = time_step_sizes(log_file)
    print(f"{name}: {trees} tree(s), {len(time_steps)} time steps")
    failure = tree_failure(load_balancing, trees)
    if failure:
        return failure
    if not time_steps or not np.all(np.isfinite(time_steps)):
        return "no time step, or a time step size which is not finite"

    time_stamp, patches = last_snapshot(directory)
    if time_stamp < end_time_of(args, levels):
        return f"the last snapshot at t={time_stamp} is older than the end time"
    if not all(np.all(np.isfinite(values)) for values in patches.values()):
        return "the solution holds values which are not finite"
    finest = min(key[3] for key in patches) / PatchSize
    expected = regular_volume_size() / 3**levels
    if abs(finest - expected) > 1e-3 * expected:
        return f"finest volume size {finest:.6g} instead of {expected:.6g}"

    if (scheme, levels) not in references:
        references[(scheme, levels)] = (name, (time_stamp, patches))
        print(f"{name} is the reference of {scheme} with {levels} AMR levels")
        return None
    reference_name, reference = references[(scheme, levels)]
    failure = comparison_failure(reference, (time_stamp, patches), args.tolerance)
    return f"{failure} (reference {reference_name})" if failure else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Integration test of the single black hole"
    )
    parser.add_argument(
        "--work-directory", required=True, help="Directory for the runs"
    )
    parser.add_argument(
        "--end-time",
        type=float,
        default=None,
        help=f"Simulated time of all runs (default: per AMR levels, {EndTimes})",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-8,
        help="Allowed maximum difference to the reference (default: 1e-8)",
    )
    parser.add_argument(
        "--schemes", nargs="+", choices=list(Schemes), default=list(Schemes)
    )
    parser.add_argument("--compilers", nargs="+", choices=Compilers, default=Compilers)
    parser.add_argument(
        "--load-balancing",
        nargs="+",
        default=LoadBalancings,
        help=f"Load balancings in the order they are checked, see single-black-hole.py (default: {' '.join(LoadBalancings)})",
    )
    parser.add_argument(
        "--amr-levels", type=int, nargs="+", default=AMRLevels, help="AMR levels"
    )
    args = parser.parse_args()

    references = {}
    # Sets which have failed, mapped onto the load balancing under which they
    # have failed. The study does not continue them.
    failed_sets = {}
    verdicts = {}
    for load_balancing, compiler, scheme in itertools.product(
        args.load_balancing, args.compilers, args.schemes
    ):
        configuration = (load_balancing, compiler, scheme)
        if (compiler, scheme) in failed_sets:
            verdicts[
                configuration
            ] = f"not run (failed with {failed_sets[(compiler, scheme)]})"
            continue
        verdicts[configuration] = "PASSED"
        for levels in args.amr_levels:
            try:
                failure = check(
                    load_balancing, compiler, scheme, levels, references, args
                )
            except Exception as exception:
                failure = f"build, run or evaluation failed: {exception!r}"
            if failure:
                verdicts[configuration] = f"FAILED: amr-{levels}: {failure}"
                failed_sets[(compiler, scheme)] = load_balancing
                print(f"{'/'.join(configuration)}: {verdicts[configuration]}")
                break

    print("| compiler | scheme | " + " | ".join(args.load_balancing) + " |")
    print("|---" * (len(args.load_balancing) + 2) + "|")
    for compiler, scheme in itertools.product(args.compilers, args.schemes):
        columns = [verdicts[(lb, compiler, scheme)] for lb in args.load_balancing]
        print(f"| {compiler} | {scheme} | " + " | ".join(columns) + " |")
    if failed_sets:
        print("FAILED")
        sys.exit(1)
    print("PASSED")
