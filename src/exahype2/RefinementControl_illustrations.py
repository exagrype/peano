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
NEIGHBOUR = "#a6cee3"


def draw_mesh(axes, title, requesting, margin=None, vertices=False, fine=False):
    """! Draw one 2d sketch

    requesting: set of (column, row) of the cells which ask for refinement,
    which is a square block. margin: draw the refinement box, i.e. the outline
    of this block with each face moved inwards by margin. vertices: mark the
    vertices within the box, which are the inner vertices of the block if the
    block has any, and all of its vertices otherwise. fine: split all cells
    adjacent to these vertices into 3x3.
    """
    lower = min(requesting)
    width = max(requesting)[0] - lower[0] + 1
    inner = 1 if width > 1 else 0
    corners = {
        (i, j)
        for i in range(lower[0] + inner, lower[0] + width - inner + 1)
        for j in range(lower[1] + inner, lower[1] + width - inner + 1)
    }
    refined = {
        (i - di, j - dj) for i, j in corners for di in (0, 1) for dj in (0, 1)
    }
    for i in range(CELLS):
        for j in range(CELLS):
            colour = "white"
            if (i, j) in requesting:
                colour = REQUESTING
            elif fine and (i, j) in refined:
                colour = NEIGHBOUR
            axes.add_patch(
                Rectangle((i, j), 1, 1, facecolor=colour, edgecolor="grey")
            )
            if fine and (i, j) in refined:
                for k in (1, 2):
                    axes.plot([i + k / 3, i + k / 3], [j, j + 1], "k", lw=0.4)
                    axes.plot([i, i + 1], [j + k / 3, j + k / 3], "k", lw=0.4)
    if margin is not None:
        axes.add_patch(
            Rectangle(
                (lower[0] + margin, lower[1] + margin),
                width - 2 * margin,
                width - 2 * margin,
                fill=False,
                lw=2.5,
                linestyle="--",
            )
        )
    if vertices:
        axes.plot(*zip(*corners), "o", color="black", markersize=5)
    axes.set_title(title, fontsize=10)
    axes.set_xlim(-0.1, CELLS + 0.1)
    axes.set_ylim(-0.1, CELLS + 0.1)
    axes.set_aspect("equal")
    axes.axis("off")


def block(first, last):
    return {(i, j) for i in range(first, last + 1) for j in range(first, last + 1)}


def draw_footprint():
    """! Draw the steps from requests to refined cells

    The shrink and expansion of the box are exaggerated, as the actual 1% and
    5% of a cell would be hardly visible.
    """
    figure, rows = plt.subplots(2, 5, figsize=(16, 7.4))

    for row, requesting, name, cells, margin, change in (
        (rows[0], block(3, 3), "one request", "one cell asks", -0.2, "expanded"),
        (rows[1], block(2, 4), "cluster of requests", "3x3 cells ask", 0.2, "shrunk"),
    ):
        draw_mesh(row[0], f"{name}:\n1. {cells}", requesting)
        draw_mesh(
            row[1], "2. the box is the union\nof these cells", requesting, margin=0.0
        )
        draw_mesh(
            row[2],
            f"3. the box is {change}\n(exaggerated)",
            requesting,
            margin=margin,
        )
        draw_mesh(
            row[3],
            "4. the vertices within\nthe box are marked",
            requesting,
            margin=margin,
            vertices=True,
        )
        draw_mesh(
            row[4],
            "5. every cell next to a marked\nvertex is refined: 3x3",
            requesting,
            vertices=True,
            fine=True,
        )

    figure.legend(
        handles=[
            Patch(color=REQUESTING, label="asks for refinement"),
            Patch(color=NEIGHBOUR, label="refined through a vertex"),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1), h_pad=3.0)
    figure.savefig(os.path.join(DIRECTORY, "RefinementControl_footprint.png"), dpi=100)
    plt.close(figure)


def draw_single_black_hole():
    """! Annotate the zoomed lapse of the rendering with the refinement levels

    The bottom left quarter of the rendering shows the plane x=0 within 16 of
    the puncture, i.e. the puncture is at its centre (850, 2240) and one unit
    are 1400/32 pixels. We cut out the area within 12 of the puncture.
    """
    pixels_per_unit = 1400 / 32
    half = round(12 * pixels_per_unit)
    left, top, right, bottom = 850 - half, 2240 - half, 850 + half, 2240 + half
    centre = (half, half)

    figure, axes = plt.subplots(figsize=(7, 7))
    axes.imshow(Image.open(RENDERING).crop((left, top, right, bottom)))
    for half_width, colour, label in (
        (9.56, "black", "level 1: 3x3x3 cells of width 6.37"),
        (3.19, REQUESTING, "level 2: 3x3x3 cells of width 2.12"),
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
