"""!

Draw the pictures of the documentation of exahype2::RefinementControl

Run the script from anywhere:

    python3 src/exahype2/RefinementControl_illustrations.py

It writes RefinementControl_footprint.png and
RefinementControl_single_black_hole.png next to itself. The latter is cut out
of the rendering of the single black hole with two levels of adaptive mesh
refinement (benchmarks/exagrype/single-black-hole/illustrations), so it has to
be rerun whenever that rendering changes.

"""

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Patch, Rectangle
from PIL import Image

DIRECTORY = os.path.dirname(os.path.abspath(__file__))
RENDERING = os.path.join(
    DIRECTORY,
    "../../benchmarks/exagrype/single-black-hole/illustrations/cut-amr2-lapse-shift.png",
)

# Cells per axis of the sketched mesh
CELLS = 7
REQUESTING = "#d62728"
TOUCHED = "#ff9f40"
NEIGHBOUR = "#a6cee3"
VERTEX = "black"


def draw_mesh(axes, title, requesting, touched, box=None, vertices=False, fine=False):
    """! Draw one 2d sketch

    requesting, touched: sets of (column, row) of cells. touched holds the
    cells which overlap or touch the box. box: (lower left, width) of the
    refinement box in cell units. vertices: mark the vertices of all touched
    cells. fine: split all cells adjacent to these vertices into 3x3.
    """
    corners = {
        (i + di, j + dj) for i, j in touched for di in (0, 1) for dj in (0, 1)
    }
    refined = {
        (i - di, j - dj) for i, j in corners for di in (0, 1) for dj in (0, 1)
    }
    for i in range(CELLS):
        for j in range(CELLS):
            colour = "white"
            if (i, j) in requesting:
                colour = REQUESTING
            elif (i, j) in touched:
                colour = TOUCHED
            elif fine and (i, j) in refined:
                colour = NEIGHBOUR
            axes.add_patch(
                Rectangle((i, j), 1, 1, facecolor=colour, edgecolor="grey")
            )
            if fine and (i, j) in refined:
                for k in (1, 2):
                    axes.plot([i + k / 3, i + k / 3], [j, j + 1], "k", lw=0.4)
                    axes.plot([i, i + 1], [j + k / 3, j + k / 3], "k", lw=0.4)
    if box is not None:
        offset, width = box
        axes.add_patch(
            Rectangle(
                (offset, offset), width, width, fill=False, lw=2.5, linestyle="--"
            )
        )
    if vertices:
        axes.plot(*zip(*corners), "o", color=VERTEX, markersize=5)
    axes.set_title(title, fontsize=10)
    axes.set_xlim(-0.1, CELLS + 0.1)
    axes.set_ylim(-0.1, CELLS + 0.1)
    axes.set_aspect("equal")
    axes.axis("off")


def block(first, last):
    return {(i, j) for i in range(first, last + 1) for j in range(first, last + 1)}


def draw_footprint():
    figure, rows = plt.subplots(2, 4, figsize=(13, 7.4))

    centre = block(3, 3)
    ring = block(2, 4)
    draw_mesh(rows[0][0], "isolated request:\n1. one cell asks", centre, set())
    draw_mesh(
        rows[0][1],
        "2. its box grows by 5% per face\nand overlaps the neighbours",
        centre,
        ring,
        box=(2.95, 1.1),
    )
    draw_mesh(
        rows[0][2],
        "3. all vertices of all these\ncells are marked",
        centre,
        ring,
        vertices=True,
    )
    draw_mesh(
        rows[0][3],
        "4. every cell next to a marked\nvertex is refined: 5x5",
        centre,
        ring,
        fine=True,
    )

    cluster = block(2, 4)
    draw_mesh(rows[1][0], "cluster of requests:\n1. 3x3 cells ask", cluster, set())
    draw_mesh(
        rows[1][1],
        "2. the merged box shrinks by 1%\nand stays within these cells",
        cluster,
        cluster,
        box=(2.05, 2.9),
    )
    draw_mesh(
        rows[1][2],
        "3. their vertices are marked",
        cluster,
        cluster,
        vertices=True,
    )
    draw_mesh(
        rows[1][3],
        "4. one extra layer only: 5x5",
        cluster,
        cluster,
        fine=True,
    )

    figure.legend(
        handles=[
            Patch(color=REQUESTING, label="asks for refinement"),
            Patch(color=TOUCHED, label="overlaps the box"),
            Patch(color=NEIGHBOUR, label="refined through a vertex"),
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1), h_pad=3.0)
    figure.savefig(os.path.join(DIRECTORY, "RefinementControl_footprint.png"), dpi=110)
    plt.close(figure)


def draw_single_black_hole():
    """! Annotate the zoomed lapse of the rendering with the refinement levels

    The bottom left quarter of the rendering shows the plane x=0 within 16 of
    the puncture. The crop and the position of the puncture are pixel
    coordinates of the rendering.
    """
    left, top, right, bottom = 153, 1539, 1545, 2937
    centre = (849 - left, 2236 - top)
    pixels_per_unit = (1545 - 153) / (2 * 15.93)

    figure, axes = plt.subplots(figsize=(7, 7))
    axes.imshow(Image.open(RENDERING).crop((left, top, right, bottom)))
    for half_width, colour, label in (
        (15.93, "black", "level 1: 5x5x5 cells of width 6.37"),
        (5.31, REQUESTING, "level 2: 5x5x5 cells of width 2.12"),
    ):
        size = 2 * half_width * pixels_per_unit
        axes.add_patch(
            Rectangle(
                (centre[0] - size / 2, centre[1] - size / 2),
                size,
                size,
                fill=False,
                edgecolor=colour,
                lw=3,
                label=label,
            )
        )
    axes.add_patch(
        Circle(
            centre,
            pixels_per_unit,
            fill=False,
            edgecolor="white",
            lw=2,
            label="criterion: radius 1",
        )
    )
    axes.legend(loc="upper left", fontsize=9, facecolor="lightgrey", framealpha=0.95)
    axes.set_xlim(0, right - left)
    axes.set_ylim(bottom - top, 0)
    axes.axis("off")
    figure.tight_layout()
    figure.savefig(
        os.path.join(DIRECTORY, "RefinementControl_single_black_hole.png"), dpi=130
    )
    plt.close(figure)


if __name__ == "__main__":
    draw_footprint()
    draw_single_black_hole()
