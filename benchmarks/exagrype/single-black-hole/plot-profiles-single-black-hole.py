"""

Plot profiles of the lapse, the conformal factor and the shift along the
x-axis for all snapshots of a single black hole run

Of the shift, we plot the x-component, i.e. its component along the sampling
line. It is antisymmetric around the puncture.

The script reads the snapshots of single-black-hole.py with the point probe of
probe-single-black-hole.py and writes one PNG:

    python3 plot-profiles-single-black-hole.py --directory fv-profiles

It takes the sampling line from the snapshot files (tarch.plotter.api.inspect):
The line covers the data's extent along the x-axis, and the sampling interval
is the smallest mesh size found, i.e. the coarsest one which does not miss out
on any data.

"""

import argparse
import importlib
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tarch.plotter.api.inspect

probe_single_black_hole = importlib.import_module("probe-single-black-hole")


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Profiles along the x-axis of all snapshots of a single black hole run",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--directory", default=".", help="Output directory of single-black-hole.py."
    )
    parser.add_argument(
        "--file",
        default="solution-CCZ4.peano-patch-file",
        help="Meta file of the snapshots.",
    )
    parser.add_argument(
        "--output", default="profiles-finite-volumes.png", help="Name of the picture."
    )
    return parser.parse_args()


def sampling_line(partial_files):
    """!

    Line through one snapshot, in the format probe_line() expects

    @param partial_files: [str]
      Snapshot files which together form the snapshot.

    ## Returns:

    A namespace with start, end and samples. There is one sample per volume of
    the finest mesh size h. The line is shifted by h/2 in y and z, as the
    puncture sits on a volume face.

    """
    data = tarch.plotter.api.inspect.analyse_snapshot(partial_files)
    if data["problems"] or not data["mesh-sizes"]:
        raise RuntimeError(f"cannot analyse {partial_files}: {data['problems']}")

    h = min(smallest for smallest, _, _ in data["mesh-sizes"].values())
    left = data["lower-corner"][0]
    right = data["upper-corner"][0]
    return argparse.Namespace(
        start=[left + h / 2.0, h / 2.0, h / 2.0],
        end=[right - h / 2.0, h / 2.0, h / 2.0],
        samples=round((right - left) / h),
    )


def main():
    arguments = parse_arguments()
    file_name = os.path.join(arguments.directory, arguments.file)

    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    # Name of the unknown in the snapshot and label of its axis
    unknowns = [("lapse", "lapse"), ("phi", "phi"), ("shift[0]", "shift (x component)")]
    snapshots = tarch.plotter.api.inspect.read_snapshots(file_name)
    for snapshot, (time_stamp, partial_files) in enumerate(snapshots):
        line = sampling_line(partial_files)
        line.snapshot = snapshot
        print(
            f"Snapshot {snapshot}: {line.samples} samples from x={line.start[0]:.4g} to x={line.end[0]:.4g}"
        )
        header, rows = probe_single_black_hole.probe_line(line, file_name)
        x = [row[0] for row in rows]
        for axis, (unknown, _) in zip(axes, unknowns):
            column = header.index(unknown)
            axis.plot(
                x,
                [float(row[column]) for row in rows],
                label=f"t={time_stamp:.1f}",
                linewidth=1,
            )
    for axis, (_, label) in zip(axes, unknowns):
        axis.set_xlabel("x")
        axis.set_ylabel(label)
    # The shift is tiny, so we factor out the power of ten
    axes[2].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(arguments.output, dpi=120)
    print(f"Wrote {arguments.output}")


if __name__ == "__main__":
    main()
