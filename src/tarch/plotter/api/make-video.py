"""Turn an ExaHyPE 2 / Peano patch file into a video
"""
import argparse
import os
import shutil
import sys

import matplotlib

matplotlib.use("Agg")  # no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, PillowWriter
from matplotlib.colors import BoundaryNorm, ListedColormap

# Peano's Python API lives in <Peano>/src. Default ~/Peano; override with PEANO_ROOT=/path/to/Peano
sys.path.insert(0, os.path.join(os.path.expanduser(os.environ.get("PEANO_ROOT", "~/Peano")), "src"))
import tarch.plotter.api.notebook as viewer  # noqa: E402


def colour_range(file_name, unknown, snapshots):
    """Smallest and largest value of one unknown over all snapshots."""
    low, high = np.inf, -np.inf
    for _, patch_files in snapshots:
        for f in patch_files:
            for _, _, values in viewer.read_patches(f):
                low = min(low, float(np.min(values[:, :, unknown])))
                high = max(high, float(np.max(values[:, :, unknown])))
    return low, high


def mesh_levels(snapshots):
    """All volume sizes over all snapshots, as volumes per unit length (e.g. 81 for 1/81)."""
    return sorted({round(values.shape[1] / size[0])
                   for _, patch_files in snapshots for f in patch_files
                   for _, size, values in viewer.read_patches(f)})


def plot_mesh(patch_files, levels, ax):
    """Draw every patch in the grey of its volume size, the same greys in every frame."""
    cmap = ListedColormap(plt.cm.Greys(np.linspace(0.25, 0.85, len(levels))))
    norm = BoundaryNorm(np.arange(len(levels) + 1) - 0.5, len(levels))
    patches = [p for f in patch_files for p in viewer.read_patches(f)]
    for offset, size, values in patches:
        image = ax.imshow([[levels.index(round(values.shape[1] / size[0]))]], origin="lower",
                          extent=(offset[0], offset[0] + size[0], offset[1], offset[1] + size[1]),
                          cmap=cmap, norm=norm)
    ax.set_xlim(min(o[0] for o, _, _ in patches), max(o[0] + s[0] for o, s, _ in patches))
    ax.set_ylim(min(o[1] for o, _, _ in patches), max(o[1] + s[1] for o, s, _ in patches))
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_title(f"mesh: {len(patches)} patches")
    bar = ax.figure.colorbar(image, ax=ax, ticks=range(len(levels)), label="volume size")
    bar.ax.set_yticklabels([f"1/{level}" for level in levels])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("patch_file", help="meta file, e.g. 11_tsunami/solution-SWE.peano-patch-file")
    parser.add_argument("--unknown", type=int, default=0, help="index of the unknown to show (default 0)")
    parser.add_argument("--label", default=None, help="name shown in the title, e.g. h or rho")
    parser.add_argument("--out", default=None, help="output file (.mp4 or .gif)")
    parser.add_argument("--fps", type=int, default=10, help="frames per second (default 10)")
    parser.add_argument("--cmap", default="viridis", help="matplotlib colour map (default viridis)")
    parser.add_argument("--clim", type=float, nargs=2, metavar=("LOW", "HIGH"), default=None,
                        help="colour range (default: min/max over all snapshots)")
    parser.add_argument("--mesh", action="store_true", help="add a panel with the volume size (useful for AMR)")
    args = parser.parse_args()

    snapshots = viewer.read_snapshots(args.patch_file)
    clim = tuple(args.clim) if args.clim else colour_range(args.patch_file, args.unknown, snapshots)
    levels = mesh_levels(snapshots) if args.mesh else None
    print(f"{len(snapshots)} snapshots, colour range {clim[0]:.4g} .. {clim[1]:.4g}")

    out = args.out or os.path.splitext(args.patch_file)[0] + ".mp4"
    if out.endswith(".mp4") and shutil.which("ffmpeg") is None:
        out = out[:-4] + ".gif"
        print("ffmpeg not found, writing a gif instead (sudo apt install ffmpeg for mp4)")
    writer = FFMpegWriter(fps=args.fps) if out.endswith(".mp4") else PillowWriter(fps=args.fps)

    fig = plt.figure(figsize=(11, 5) if args.mesh else (6, 5))
    with writer.saving(fig, out, dpi=120):
        for i in range(len(snapshots)):
            fig.clf()
            ax = fig.add_subplot(121 if args.mesh else 111)
            viewer.plot_snapshot(args.patch_file, snapshot=i, unknown=args.unknown, clim=clim,
                                 ax=ax, cmap=args.cmap, label=args.label)
            if args.mesh:
                plot_mesh(snapshots[i][1], levels, fig.add_subplot(122))
            writer.grab_frame()
    print("wrote", out)


if __name__ == "__main__":
    main()
