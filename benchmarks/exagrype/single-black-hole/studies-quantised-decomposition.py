# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
"""!

Study the three passes of the quantised decomposition on the single black hole

ADR toolbox/loadbalancing/adrs/0003 splits the quantised decomposition into three passes
(quantised chunk sizes, bottom-up propagation, multiscale tree topology). The script builds and
runs the single black hole with each combination of the passes for the regular mesh (AMR 0)
and one level of adaptive mesh refinement (AMR 1), and it reports

- the plan: number of splits, depth of the tree topology, imbalance of the leaf cells over the trees
  (inspect-decomposition.py computes the same numbers without any build),
- the run: local and virtual cells over all trees, the largest tree, the seconds of the setup and
  the average seconds of a time step sweep.

All builds come first. The runs then go round robin over the configurations and repetitions, as
timings on a laptop jump between two levels (they are not comparable if one configuration runs
after the other). Each run is limited by a memory cap and a timeout.

    python3 studies-quantised-decomposition.py --work-directory studies-decomposition \\
        --meshes amr0 amr1 --trees 12 --threads 4 --repetitions 3

Without --meshes, both meshes are used. The mesh files of AMR 1 are meshes/mesh-amr1.peano-patch-file.
They have to match the run (--amr-levels 1 --amr-radius 1, domain 172, volume size 1.2).

"""

import argparse
import csv
import os
import re
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

## Name of the strategy to the arguments of single-black-hole.py
Strategies = {
    "equidistant": "--decomposition equidistant",
    "quantised": "--decomposition quantised",
    "bottom-up-propagation": "--decomposition equidistant --bottom-up-propagation",
    "quantised+bottom-up-propagation": "--decomposition quantised --bottom-up-propagation",
    "multiscale-tree-topology": "--decomposition equidistant --multiscale-tree-topology",
    "quantised+multiscale-tree-topology": "--decomposition quantised --multiscale-tree-topology",
}


def mesh_arguments(arguments, mesh):
    """! Arguments of single-black-hole.py which create the mesh"""
    common = f"--volume-size {arguments.volume_size}" if arguments.volume_size else ""
    if mesh == "amr0":
        return f"--amr-levels 0 {common}"
    return (
        f"--amr-levels 1 --amr-radius {arguments.amr_radius} {common} --mesh-file "
        + os.path.join(arguments.mesh_directory, "mesh-amr1.peano-patch-file")
    )


Meshes = ["amr0", "amr1"]


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[3],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--work-directory", default="studies-decomposition")
    parser.add_argument(
        "--peano-directory",
        default=os.path.abspath(os.path.join(HERE, "..", "..", "..")),
    )
    parser.add_argument("--meshes", nargs="+", choices=Meshes, default=Meshes)
    parser.add_argument(
        "--strategies", nargs="+", choices=list(Strategies), default=list(Strategies)
    )
    parser.add_argument("--trees", type=int, nargs="+", default=[12])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument(
        "--initial-data",
        choices=["single-black-hole", "flat"],
        default="flat",
        help="TwoPunctures needs more than 9 GB of memory for its setup. The mesh and the cost per cell do not depend on the data",
    )
    parser.add_argument(
        "--volume-size",
        type=float,
        default=None,
        help="Volume size of all runs. The default of single-black-hole.py yields 162 volumes per axis, which needs more than 9 GB",
    )
    parser.add_argument(
        "--amr-radius", type=float, default=1.0, help="Radius of the AMR 1 refinement"
    )
    parser.add_argument(
        "--mesh-directory",
        default=os.path.join(HERE, "meshes"),
        help="Directory with mesh-amr1.peano-patch-file (single-black-hole.py --plot-mesh), which has to match the mesh of the run",
    )
    parser.add_argument(
        "--scheme-arguments",
        default="--scheme fv",
        help="Numerical scheme of all builds",
    )
    parser.add_argument(
        "--extra-arguments",
        default="",
        help="Further arguments of single-black-hole.py",
    )
    parser.add_argument(
        "--memory-gb", type=float, default=7.0, help="Hard memory limit of a run"
    )
    parser.add_argument(
        "--timeout", type=int, default=1200, help="Seconds after which a run is killed"
    )
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def configurations(arguments):
    for mesh in arguments.meshes:
        for trees in arguments.trees:
            for strategy in arguments.strategies:
                yield f"{mesh}-t{trees}-{strategy}", mesh, trees, strategy


def build(arguments, directory, mesh, trees, strategy):
    """! Generate and compile. Returns the wall time or None"""
    command = (
        ["python3", os.path.join(HERE, "single-black-hole.py")]
        + shlex.split(arguments.scheme_arguments)
        + shlex.split(mesh_arguments(arguments, mesh))
        + shlex.split(Strategies[strategy])
        + [
            "--trees",
            str(trees),
            "--variant",
            "profile",
            "--verbosity",
            "text",
            "--initial-data",
            arguments.initial_data,
        ]
        + [
            "--output-directory",
            directory,
            "--peano-directory",
            arguments.peano_directory,
        ]
        + shlex.split(arguments.extra_arguments)
    )
    start = time.time()
    with open(os.path.join(directory, "build.log"), "w") as log:
        log.write(" ".join(command) + "\n")
        log.flush()
        result = subprocess.run(
            command, stdout=log, stderr=subprocess.STDOUT, cwd=directory
        )
    return time.time() - start if result.returncode == 0 else None


def run(arguments, directory, repetition):
    """! One capped run. Returns (exit code, wall seconds, peak resident MB, log name)"""
    log_name = f"run-{arguments.threads}-{repetition}.log"
    environment = dict(os.environ, OMP_NUM_THREADS=str(arguments.threads))
    command = [
        "timeout",
        str(arguments.timeout),
        "systemd-run",
        "--user",
        "--scope",
        "-q",
        "-p",
        f"MemoryMax={arguments.memory_gb}G",
        "-p",
        "MemorySwapMax=0",
        "--",
        "./single-black-hole",
    ]
    start = time.time()
    peak = 0
    with open(os.path.join(directory, log_name), "w") as log:
        process = subprocess.Popen(
            command,
            cwd=directory,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        while process.poll() is None:
            sample = subprocess.run(
                ["ps", "-C", "single-black-hole", "-o", "rss="],
                capture_output=True,
                text=True,
            )
            peak = max(peak, sum(int(x) for x in sample.stdout.split()) // 1024)
            time.sleep(1.0)
    return process.returncode, time.time() - start, peak, log_name


def parse_log(path):
    """! Metrics of a run: statistics of the last domain decomposition, and the step report"""
    text = open(path, errors="replace").read()
    result = dict(
        trees=None,
        local=None,
        virtual=None,
        max_local=None,
        setup_s=None,
        step_avg_s=None,
        sweeps=None,
        splits=0,
    )
    statistics = re.findall(
        r"dumpStatistics\(\)\s+info\s+(\d+) tree\(s\): (.*) total=(\d+)/(\d+)", text
    )
    if statistics:
        trees, per_tree, local, virtual = statistics[-1]
        locals_ = [int(x) for x in re.findall(r"#\d+:(\d+)/", per_tree)]
        result.update(
            trees=int(trees),
            local=int(local),
            virtual=int(virtual),
            max_local=max(locals_),
        )
    result["splits"] = len(re.findall(r"trigger split of tree", text))
    for match in re.finditer(
        r"reportFinalResults\(\)\s+info\s+(\w+): ([0-9.e+-]+)s\s+\(avg=([0-9.e+-]+),#measurements=(\d+)",
        text,
    ):
        if match.group(1) == "SetupSimulation":
            result["setup_s"] = float(match.group(2))
        elif match.group(1) == "TimeStep":
            result["step_avg_s"] = float(match.group(3))
            result["sweeps"] = int(match.group(4))
    return result


def main():
    arguments = parse_arguments()
    work = os.path.abspath(arguments.work_directory)
    configs = list(configurations(arguments))
    if arguments.dry_run:
        for name, mesh, trees, strategy in configs:
            print(
                name,
                mesh_arguments(arguments, mesh),
                Strategies[strategy],
                "--trees",
                trees,
            )
        return
    os.makedirs(work, exist_ok=True)

    built = {}
    for name, mesh, trees, strategy in configs:
        directory = os.path.join(work, name)
        os.makedirs(directory, exist_ok=True)
        if arguments.skip_build:
            built[name] = 0.0
            continue
        print(f"build {name}", flush=True)
        seconds = build(arguments, directory, mesh, trees, strategy)
        if seconds is None:
            print(f"  failed, see {directory}/build.log", flush=True)
        else:
            built[name] = seconds

    result_file = os.path.join(work, "results.csv")
    fields = [
        "name",
        "mesh",
        "trees",
        "strategy",
        "repetition",
        "exit_code",
        "run_s",
        "peak_rss_mb",
        "splits",
        "local",
        "virtual",
        "virtual/local",
        "max_local",
        "max/opt",
        "setup_s",
        "step_avg_s",
        "sweeps",
    ]
    with open(result_file, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for repetition in range(arguments.repetitions):
            for name, mesh, trees, strategy in configs:
                if name not in built:
                    continue
                directory = os.path.join(work, name)
                print(f"run {name}, repetition {repetition}", flush=True)
                exit_code, seconds, peak, log_name = run(
                    arguments, directory, repetition
                )
                metrics = parse_log(os.path.join(directory, log_name))
                local, virtual, max_local = (
                    metrics["local"],
                    metrics["virtual"],
                    metrics["max_local"],
                )
                ratio = f"{virtual / local:.3f}" if local else ""
                imbalance = (
                    f"{max_local / (local / metrics['trees']):.3f}" if local else ""
                )
                print(
                    f"  exit {exit_code}, {seconds:.0f}s, peak {peak} MB, local/virtual {local}/{virtual}, max/opt {imbalance}, "
                    f"setup {metrics['setup_s']}, step {metrics['step_avg_s']}",
                    flush=True,
                )
                writer.writerow(
                    [
                        name,
                        mesh,
                        trees,
                        strategy,
                        repetition,
                        exit_code,
                        f"{seconds:.1f}",
                        peak,
                        metrics["splits"],
                        local,
                        virtual,
                        ratio,
                        max_local,
                        imbalance,
                        metrics["setup_s"],
                        metrics["step_avg_s"],
                        metrics["sweeps"],
                    ]
                )
                handle.flush()
    print(f"wrote {result_file}")


if __name__ == "__main__":
    main()
