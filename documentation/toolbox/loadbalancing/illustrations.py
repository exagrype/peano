# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
"""!

Create the pictures of the page page_toolbox_loadbalancing_offline

Each picture illustrates one step of the offline load balancing pipeline. The script runs
the real steps of toolbox.loadbalancing.api on small meshes and draws their outcome. Call it
from anywhere, with Peano's src directory on the Python path:

     PYTHONPATH=src python3 documentation/toolbox/loadbalancing/illustrations.py

The pictures end up next to the script (offline-lb-*.png). The script runs headless
(it forces the Agg backend of matplotlib) and does not leave any other files behind. The
two pictures of the logger section are written by the load balancing API itself, i.e.
they show what a user sees when Peano's logger runs in visualisation mode.

"""
import os
import shutil
import tempfile
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import MaxNLocator

import peano4.api
from toolbox.loadbalancing.api.input.CustomGridGenerator import CustomGridGenerator
from toolbox.loadbalancing.api.input.GridPatchFileReader import (
    GridPatchFileReader,
    GridPatchIndexFileReader,
)
from toolbox.loadbalancing.api.input.RegularGridGenerator import RegularGridGenerator
import toolbox.loadbalancing.api.output.Hardcoded as Hardcoded
import toolbox.loadbalancing.api.strategies.MultiscaleTreeTopology as MultiscaleTreeTopology
import toolbox.loadbalancing.api.strategies.Decomposition as Decomposition
import toolbox.loadbalancing.api.strategies.SplitPlan as SplitPlan
import toolbox.loadbalancing.api.strategies.SplitTrees as SplitTrees
import toolbox.loadbalancing.api.strategies.TreeArrays as TreeArrays
import toolbox.loadbalancing.api.strategies.BottomUpPropagation as BottomUpPropagation
import toolbox.loadbalancing.api.strategies.LeavesAlongSFC as LeavesAlongSFC
import toolbox.loadbalancing.api.strategies.NeighbourBalancing as NeighbourBalancing
from toolbox.loadbalancing.api.strategies.SplitTrees import generate_tree_yaml
from toolbox.loadbalancing.api.visualize import DecompositionVisualizer

Here = os.path.dirname(os.path.abspath(__file__))
ExampleGrid = os.path.join(
    Here, "..", "..", "..", "src", "toolbox", "loadbalancing", "api", "input", "example"
)

ColourMap = ListedColormap(plt.get_cmap("tab20").colors)


def picture(name):
    return os.path.join(Here, "offline-lb-" + name + ".png")


def colours_of(number_of_trees):
    colours = plt.get_cmap("tab20").colors
    return ListedColormap([colours[i % len(colours)] for i in range(number_of_trees)])


def adaptive_tree(name="adaptive-mesh", levels=4):
    """! Regular mesh of 3^levels cells per axis which is refined within a disc only"""
    tree = RegularGridGenerator(
        name=name,
        max_level=levels,
        dimensions=2,
        domain_offset=[0.0, 0.0],
        domain_size=[1.0, 1.0],
    )
    n = 3**levels
    for i in range(n):
        for j in range(n):
            # Decide per parent cell, i.e. all or none of its nine children exist
            x, y = ((i // 3) * 3 + 1.5) / n, ((j // 3) * 3 + 1.5) / n
            if (x - 0.3) ** 2 + (y - 0.3) ** 2 > 0.25**2:
                tree._tree_arrays[levels - 1][i][j] = (0, 0)
    tree.update_split_pattern()
    return tree


def regular_tree(levels=3, name="regular-mesh"):
    return RegularGridGenerator(
        name=name,
        max_level=levels,
        dimensions=2,
        domain_offset=[0.0, 0.0],
        domain_size=[1.0, 1.0],
    )


def draw_leaves(ax, tree, title, number_of_trees=None, label_trees=False):
    """! Draw the leaves of a 2d tree, coloured by their tree"""
    number_of_trees = number_of_trees or max(int(tree.number_of_subtrees), 1)
    colour_map = colours_of(number_of_trees)
    norm = BoundaryNorm(np.arange(-0.5, number_of_trees + 0.5), number_of_trees)
    polygons, owners = DecompositionVisualizer._2d_polygons(
        DecompositionVisualizer._leaf_masks_and_owners(tree), tree
    )
    ax.add_collection(
        PolyCollection(
            polygons,
            array=np.asarray(owners),
            cmap=colour_map,
            norm=norm,
            edgecolors="black",
            linewidths=0.15,
        )
    )
    if label_trees:
        for t in sorted(set(owners)):
            cells = [np.mean(p, axis=0) for p, o in zip(polygons, owners) if o == t]
            x, y = np.mean(cells, axis=0)
            ax.text(
                x, y, str(t), ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
            )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)


def draw_levels(axes, tree, row_title):
    """! One panel per level which shows who owns the cells of this level (leaves and inner cells)"""
    number_of_trees = max(int(tree.number_of_subtrees), 1)
    colour_map = colours_of(number_of_trees)
    weights, colours = TreeArrays.read_arrays(tree)
    for level, (ax, weight, colour) in enumerate(zip(axes, weights, colours)):
        n = weight.shape[0]
        polygons, owners = [], []
        for i, j in zip(*np.nonzero(weight)):
            polygons.append([(i / n, j / n), ((i + 1) / n, j / n), ((i + 1) / n, (j + 1) / n), (i / n, (j + 1) / n)])
            owners.append(colour[i, j])
        ax.add_collection(
            PolyCollection(
                polygons,
                array=np.asarray(owners),
                cmap=colour_map,
                norm=BoundaryNorm(np.arange(-0.5, number_of_trees + 0.5), number_of_trees),
                edgecolors="black",
                linewidths=0.3,
            )
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"level {level} ({n}x{n} cells)", fontsize=9)
    axes[0].set_ylabel(row_title, fontsize=10)


def draw_plan_topology(ax, plan, number_of_trees, title):
    """! Tree of trees from the split plan: an edge parent -> target is labelled with the cells handed over"""
    colour_map = colours_of(number_of_trees)
    children = {t: [] for t in range(number_of_trees)}
    for split in plan:
        children.setdefault(split.parent, []).append(split.target)
    depth, position, next_slot = {0: 0}, {}, [0]

    def place(node, level):
        depth[node] = level
        kids = sorted(children.get(node, []))
        if not kids:
            position[node] = float(next_slot[0])
            next_slot[0] += 1
        else:
            for kid in kids:
                place(kid, level + 1)
            position[node] = 0.5 * (position[kids[0]] + position[kids[-1]])

    place(0, 0)
    for split in plan:
        x0, y0 = position[split.parent], -depth[split.parent]
        x1, y1 = position[split.target], -depth[split.target]
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color="grey", shrinkA=9, shrinkB=9),
        )
    for node, x in position.items():
        ax.scatter([x], [-depth[node]], s=380, color=colour_map(node), edgecolors="black", zorder=3)
        ax.text(x, -depth[node], str(node), ha="center", va="center", fontsize=7, zorder=4)
    ax.set_xlim(-0.7, max(next_slot[0] - 0.3, 0.7))
    ax.set_ylim(-max(depth.values()) - 0.7, 0.7)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


# ---------------------------------------------------------------- the pictures


def flowchart_picture():
    """! Flow chart of the steps of the overview table. Alternatives are nodes of their own"""
    from matplotlib.patches import FancyBboxPatch

    figure, ax = plt.subplots(figsize=(15, 13.8))
    ax.set_xlim(-0.2, 15.2)
    ax.set_ylim(-0.9, 13.8)
    ax.axis("off")
    height = 0.95
    centre = 7.3
    green, blue, yellow, red, pink = "#d9ead3", "#cfe2f3", "#fff2cc", "#f4cccc", "#ead1dc"

    def node(x, y, width, headline, details, colour, optional=False):
        ax.add_patch(
            FancyBboxPatch(
                (x - width / 2, y - height / 2), width, height,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                facecolor=colour, edgecolor="black",
                linestyle="--" if optional else "-", linewidth=1.4,
            )
        )
        ax.text(x, y + 0.17, headline + ("  (optional)" if optional else ""), ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(x, y - 0.2, details, ha="center", va="center", fontsize=7.5, family="monospace")
        return (x, y)

    def row(y, entries, colour, width, optional=False):
        spacing = 3.4 if width < 3.4 else width + 0.3
        first = centre - spacing * (len(entries) - 1) / 2
        return [
            node(first + i * spacing, y, width, headline, details, colour, optional)
            for i, (headline, details) in enumerate(entries)
        ]

    def connect(upper, lower):
        """! Arrow(s) from every node of the upper row to every node of the lower row, via a junction if needed"""
        y_top = upper[0][1] - height / 2
        y_bottom = lower[0][1] + height / 2
        if len(upper) == 1 and len(lower) == 1:
            ax.annotate("", xy=(lower[0][0], y_bottom), xytext=(upper[0][0], y_top), arrowprops=dict(arrowstyle="-|>", color="black"))
            return
        junction = (centre, 0.5 * (y_top + y_bottom))
        for x, _ in upper:
            ax.plot([x, junction[0]], [y_top, junction[1]], color="black", linewidth=1)
        for x, _ in lower:
            ax.annotate("", xy=(x, y_bottom), xytext=junction, arrowprops=dict(arrowstyle="-|>", color="black", shrinkA=0))
        ax.scatter([junction[0]], [junction[1]], s=25, color="black", zorder=3)

    input_row = row(12.9, [
        ("RegularGridGenerator", "regular mesh"),
        ("GridPatchFileReader", "GridPatchIndexFileReader\nmesh of a run"),
        ("CustomGridGenerator", "tree from a YAML file"),
    ], blue, 3.2)
    sizes_row = row(11.2, [
        ("equidistant_splitting()", "same number of leaves"),
        ("multiscale_quantised_splitting()", "pass 1: fewer shared cells"),
    ], green, 3.6)
    leaves_row = row(9.5, [
        ("split_tree()", "along the curve"),
    ], green, 3.1)
    roots = row(8.0, [("Bottom-up propagation", "pass 2 (always)")], green, 5.6)
    topology = row(6.5, [("Multiscale tree topology", "pass 3: multiscale_tree_topology=Mode.On")], green, 5.6, True)
    numbering = row(5.0, [("Renumbering", "renumber_in_issue_order()")], green, 5.6)
    plan = row(3.5, [("Plan", "extract_split_plan()")], yellow, 5.6)
    output = row(2.0, [("Output", "create_constructor_initialisation_string()\nassign_trees_to_ranks_round_Robin()")], yellow, 5.6)
    run = row(0.5, [("Run", "C++ class Hardcoded issues the splits")], red, 5.6)

    rows = [input_row, sizes_row, leaves_row, roots, topology, numbering, plan, output, run]
    for upper, lower in zip(rows, rows[1:]):
        connect(upper, lower)

    # The scope of split_tree()
    left = leaves_row[0][0] - 1.75
    right = leaves_row[-1][0] + 1.75
    ax.add_patch(
        FancyBboxPatch(
            (left, numbering[0][1] - height / 2 - 0.3), right - left,
            leaves_row[0][1] - numbering[0][1] + height + 0.6,
            boxstyle="round,pad=0.02,rounding_size=0.2", facecolor="none", edgecolor="grey", linestyle="-.", linewidth=1.2,
        )
    )
    ax.text(left + 0.1, numbering[0][1] - height / 2 - 0.2, "split_tree() runs all steps inside this frame in one call", fontsize=8, color="grey", ha="left")

    # Inspection and postprocessing
    side_x, side_width = 13.0, 3.5
    for y, headline, details in [
        (7.25, "Inspection", "plot_decomposition()\nTreeVisualizer()\nlogger: VISUALISATION"),
        (0.5, "Postprocessing", "plot_load_distribution:\nplan against run"),
    ]:
        ax.add_patch(FancyBboxPatch((side_x - side_width / 2, y - 0.7), side_width, 1.4, boxstyle="round,pad=0.02,rounding_size=0.12", facecolor=pink, edgecolor="black", linewidth=1.4))
        ax.text(side_x, y + 0.3, headline, ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(side_x, y - 0.2, details, ha="center", va="center", fontsize=7.5, family="monospace")
    for source, target in [(roots[0], 7.75), (topology[0], 7.05), (output[0], 6.75)]:
        ax.annotate("", xy=(side_x - side_width / 2, target), xytext=(source[0] + 2.8, source[1]),
                    arrowprops=dict(arrowstyle="-|>", color="#7f6084", linestyle=":", shrinkA=2, shrinkB=2))
    ax.annotate("", xy=(side_x - side_width / 2, 0.5), xytext=(run[0][0] + 2.8, 0.5), arrowprops=dict(arrowstyle="-|>", color="black"))
    ax.annotate("", xy=(side_x - side_width / 2, 7.9), xytext=(leaves_row[-1][0] + 1.55, leaves_row[-1][1] - 0.2),
                arrowprops=dict(arrowstyle="-|>", color="#7f6084", linestyle=":", shrinkA=2, shrinkB=2))

    ax.text(-0.1, 13.6, "Offline load balancing: from the mesh to the splits of a run", fontsize=12, fontweight="bold", ha="left")
    ax.text(-0.1, -0.7, "Choose one node per row where a row has several. Dashed boxes are optional. Dotted arrows: look at the intermediate result. Green: toolbox.loadbalancing.api.strategies", fontsize=8, ha="left", color="dimgrey")
    figure.savefig(picture("flowchart"), dpi=110, bbox_inches="tight")
    plt.close(figure)


def input_picture():
    """! Meshes the input steps provide: generator, patch files of a run, round trip through YAML"""
    figure = plt.figure(figsize=(15, 5))
    ax = figure.add_subplot(1, 3, 1)
    draw_leaves(ax, adaptive_tree(), "RegularGridGenerator, refined within a disc\n(everything belongs to tree 0)", 1)

    ax = figure.add_subplot(1, 3, 2)
    tree = GridPatchFileReader(
        name="patch-files", file_path=ExampleGrid, dimensions=3,
        domain_offset=[-0.5, -0.5, -0.5], domain_size=[1.0, 1.0, 1.0],
    )
    number_of_trees = int(tree.number_of_subtrees)
    polygons, owners = DecompositionVisualizer._slice_polygons(
        DecompositionVisualizer._leaf_masks_and_owners(tree), tree, 2
    )
    ax.add_collection(
        PolyCollection(
            polygons, array=np.asarray(owners), cmap=colours_of(number_of_trees),
            norm=BoundaryNorm(np.arange(-0.5, number_of_trees + 0.5), number_of_trees),
            edgecolors="black", linewidths=0.15,
        )
    )
    ax.set_xlim(tree._domain_offset[0], tree._domain_offset[0] + tree._domain_size[0])
    ax.set_ylim(tree._domain_offset[1], tree._domain_offset[1] + tree._domain_size[1])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        f"GridPatchFileReader, 3d, slice z = centre\n(one patch file per tree: {number_of_trees} trees)",
        fontsize=10,
    )

    ax = figure.add_subplot(1, 3, 3)
    with tempfile.TemporaryDirectory() as work:
        source = adaptive_tree("round-trip")
        yaml_file = os.path.join(work, "round-trip.yaml")
        generate_tree_yaml(source, yaml_file)
        restored = CustomGridGenerator("round-trip-restored", yaml_file)
    draw_leaves(ax, restored, "CustomGridGenerator: the mesh restored from\nthe YAML file of generate_tree_yaml()", 1)
    figure.tight_layout()
    figure.savefig(picture("input"), dpi=110, bbox_inches="tight")
    plt.close(figure)


def sizes_picture():
    """! Number of leaves per tree: equidistant against multiscale quantised"""
    figure, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    trees = 12
    cube = RegularGridGenerator(
        name="cube", max_level=3, dimensions=3, domain_offset=[0.0] * 3, domain_size=[1.0] * 3
    )
    for ax, (tree, title) in zip(
        axes,
        [
            (cube, "regular 3d mesh, level 3"),
            (adaptive_tree(), "adaptive 2d mesh of this page"),
        ],
    ):
        leaves = int(tree.number_of_leaves)
        title = f"{leaves} leaves ({title}), {trees} trees"
        equidistant = Decomposition.equidistant_splitting(tree, trees)
        quantised = Decomposition.multiscale_quantised_splitting(tree, trees)
        x = np.arange(trees)
        ax.bar(x - 0.2, equidistant, 0.4, label="equidistant_splitting()", color="tab:blue")
        ax.bar(x + 0.2, quantised, 0.4, label="multiscale_quantised_splitting()", color="tab:orange")
        ax.axhline(leaves / trees, color="black", linestyle="--", linewidth=1, label="optimum")
        for position, size in zip(x, quantised):
            ax.text(position + 0.2, size, str(size), ha="center", va="bottom", fontsize=6, rotation=90)
        ax.set_ylim(0.9 * min(equidistant + quantised), 1.12 * max(equidistant + quantised))
        ax.set_xlabel("tree")
        ax.set_ylabel("leaf cells")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, loc="upper right")
    figure.suptitle("Pass 1: sizes of the chunks. the numbers are the chunk sizes of the multiscale quantised splitting", fontsize=10)
    figure.tight_layout()
    figure.savefig(picture("sizes"), dpi=110, bbox_inches="tight")
    plt.close(figure)


def leaf_distribution_picture():
    """! The leaves along the curve"""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    splittings = [Decomposition.equidistant_splitting, Decomposition.multiscale_quantised_splitting]
    for ax, splitting in zip(axes, splittings):
        tree = adaptive_tree()
        SplitTrees.split_tree(tree, decomposition=splitting(tree, number_of_subtrees=6))
        draw_leaves(ax, tree, f'{splitting.__name__}()\n6 trees, leaves per tree {[int(c) for c in tree._split_pattern]}', 6)
        ax.title.set_fontsize(8)
    figure.tight_layout()
    figure.savefig(picture("leaf-distribution"), dpi=110, bbox_inches="tight")
    plt.close(figure)


def bottom_up_picture():
    """! Who owns the inner cells before and after the bottom-up propagation"""
    figure, axes = plt.subplots(2, 3, figsize=(11, 7.5))
    for row, propagate in enumerate([False, True]):
        tree = regular_tree()
        decomposition = Decomposition.multiscale_quantised_splitting(tree, number_of_subtrees=5, maximum_imbalance=0.3)
        LeavesAlongSFC.distribute_leaves_along_sfc(tree, decomposition)
        if propagate:
            BottomUpPropagation.bottom_up_propagation(tree)
        draw_levels(axes[row], tree, "after the distribution of the leaves" if not propagate else "after bottom_up_propagation()")
    figure.suptitle("All cells of a regular 2d mesh (729 leaves), five trees. Inner cells of one tree's leaves become its root cells", fontsize=10)
    figure.tight_layout()
    figure.savefig(picture("bottom-up"), dpi=110, bbox_inches="tight")
    plt.close(figure)


def multiscale_picture():
    """! Tree topology without and with the multiscale tree topology"""
    figure = plt.figure(figsize=(16, 7))
    number_of_trees = 17
    for column, multiscale in enumerate([False, True]):
        tree = regular_tree()
        # Two trees (36 and 45 leaves) per cell of level 0 (81 leaves), tree 0 keeps the rest
        sizes = [36, 45] * 8
        decomposition = [729 - sum(sizes)] + sizes
        SplitTrees.split_tree(
            tree, decomposition=decomposition,
            multiscale_tree_topology=(
                MultiscaleTreeTopology.Mode.On
                if multiscale
                else MultiscaleTreeTopology.Mode.Off
            ),
        )
        plan = SplitPlan.extract_split_plan(tree)
        mesh = figure.add_subplot(2, 2, 1 + column)
        draw_leaves(mesh, tree, "bottom_up_propagation()" if not multiscale else "multiscale_tree_topology()", number_of_trees, label_trees=True)
        topology = figure.add_subplot(2, 2, 3 + column)
        draw_plan_topology(
            topology, plan, number_of_trees,
            f"tree topology, depth {SplitPlan.topology_depth(plan)}: all trees are children of tree 0"
            if not multiscale
            else f"tree topology, depth {SplitPlan.topology_depth(plan)}: a head forks one cell and splits again",
        )
    figure.tight_layout()
    figure.savefig(picture("multiscale"), dpi=110, bbox_inches="tight")
    plt.close(figure)


def renumber_picture():
    """! Tree numbers before and after the renumbering in the order of issue"""
    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    tree = regular_tree()
    sizes = [36, 45] * 8
    LeavesAlongSFC.distribute_leaves_along_sfc(tree, [729 - sum(sizes)] + sizes)
    tree._subtree_count = len(sizes) + 1
    tree.update_split_pattern()
    MultiscaleTreeTopology.multiscale_tree_topology(tree)
    draw_leaves(axes[0], tree, "after multiscale_tree_topology():\nthe numbers of the distribution of the leaves", 17, label_trees=True)
    mapping = SplitPlan.renumber_in_issue_order(tree)
    draw_leaves(axes[1], tree, "after renumber_in_issue_order():\ntree n is created by the nth split", 17, label_trees=True)
    axes[2].axis("off")
    rows = [[old, new] for old, new in sorted(mapping.items())]
    table = axes[2].table(cellText=rows, colLabels=["old number", "new number"], loc="center")
    table.scale(1, 1.3)
    axes[2].set_title("renumbering", fontsize=10)
    figure.tight_layout()
    figure.savefig(picture("renumber"), dpi=110, bbox_inches="tight")
    plt.close(figure)


def split_plan_picture():
    """! The gates of the splits: maximum mesh width per split"""
    figure, ax = plt.subplots(figsize=(7, 4.5))
    tree = adaptive_tree()
    decomposition = Decomposition.multiscale_quantised_splitting(tree, number_of_subtrees=12)
    SplitTrees.split_tree(tree, decomposition=decomposition)
    configuration, _ = Hardcoded.create_constructor_initialisation_string(tree, list(range(1, 12)))
    widths = [float(w) for w in configuration.rsplit("{", 1)[1].rstrip("}").split(",")]
    x = np.arange(len(widths))
    ax.bar(x, widths, color=[colours_of(12)(i + 1) for i in range(len(widths))], edgecolor="black", linewidth=0.4)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 0.5)
    ax.set_xlabel("split (= number of the created tree minus one)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(i + 1) for i in x])
    ax.set_title("Each split waits for the level of its root cells", fontsize=10)
    ax.set_ylabel("maximum mesh width of the split")
    figure.tight_layout()
    figure.savefig(picture("split-plan"), dpi=110, bbox_inches="tight")
    plt.close(figure)


def tree_visualiser_picture():
    """! The picture of TreeVisualizer: the cells of each level of a small tree"""
    from toolbox.loadbalancing.api.visualize.TreeVisualizer import TreeVisualizer

    tree = regular_tree(2, "tree-visualiser")
    SplitTrees.split_tree(tree, decomposition=Decomposition.equidistant_splitting(tree, number_of_subtrees=3))
    with tempfile.TemporaryDirectory() as work:
        TreeVisualizer(tree, 2, filename=os.path.join(work, "tree"))
        shutil.copy(os.path.join(work, "tree.png"), picture("tree-visualiser"))


def logger_pictures():
    """! The picture the load balancing API writes on its own if Peano's logger runs in visualisation mode"""
    peano4.api.Logger().verbosity = peano4.api.LoggerVerbosity.VISUALISATION
    tree = adaptive_tree("adaptive-mesh")
    decomposition = Decomposition.multiscale_quantised_splitting(tree, number_of_subtrees=12)
    SplitTrees.split_tree(tree, decomposition=decomposition)
    Hardcoded.create_constructor_initialisation_string(
        tree, list(range(1, 12)), visualisation_file=picture("logger-bottom-up")
    )
    os.remove(os.path.splitext(picture("logger-bottom-up"))[0] + ".pdf")
    peano4.api.Logger().verbosity = peano4.api.LoggerVerbosity.OFF


def neighbour_balancing_pictures():
    """!
    Pictures of NeighbourBalancing.balance_neighbouring_chunks()

    They use the single black hole with one level of adaptive refinement and eight trees.

    """
    mesh = os.path.join(
        Here,
        "../../../benchmarks/exagrype/single-black-hole/illustrations/mesh-amr1.peano-patch-file",
    )
    number_of_trees = 8
    def balanced_multiscale_splitting(tree, number_of_subtrees):
        """! No decomposition asks for the balancing, i.e. we switch it on by hand"""
        return Decomposition.ChunkSizes(
            Decomposition.multiscale_quantised_splitting(
                tree, number_of_subtrees, periodic_BC=[False] * 3
            ),
            balance_neighbours=True,
        )

    strategies = {
        "multiscale quantised": balanced_multiscale_splitting,
    }

    # Record what distribute_leaves_along_sfc() hands over to the balancing
    original = NeighbourBalancing.balance_neighbouring_chunks
    records = {}
    for name, splitting in strategies.items():

        def record(ends, boundaries, number_of_cells, **arguments):
            history = []
            result = original(
                ends, boundaries, number_of_cells, history=history, **arguments
            )
            elsewhere = arguments["cells_of_last_chunk_elsewhere"]
            records[name] = [
                np.diff([0] + list(e) + [number_of_cells])
                + np.eye(1, len(e) + 1, len(e), dtype=int)[0] * elsewhere
                for e in [ends] + [step[2] for step in history]
            ], history
            return result

        NeighbourBalancing.balance_neighbouring_chunks = record
        tree = GridPatchIndexFileReader(
            index_file=mesh,
            snapshot=-1,
            dimensions=3,
            domain_offset=[-86.0] * 3,
            domain_size=[172.0] * 3,
        )
        LeavesAlongSFC.distribute_leaves_along_sfc(
            tree, splitting(tree, number_of_trees), [False] * 3
        )
    NeighbourBalancing.balance_neighbouring_chunks = original

    # Chunk j along the curve belongs to tree j+1, the last chunk to tree 0
    trees = list(range(1, number_of_trees)) + [0]
    colours = colours_of(number_of_trees).colors

    # One move on the unrolled curve
    sizes, history = records["multiscale quantised"]
    # The first move which passes cells through other trees
    move = next((i for i, step in enumerate(history) if abs(step[0] - step[1]) > 1), 0)
    donor, receiver, _ = history[move]
    figure, ax = plt.subplots(figsize=(11, 3.2), constrained_layout=True)
    for row, (label, chunks) in enumerate(
        [("before", sizes[move]), ("after the move", sizes[move + 1])]
    ):
        left = 0
        for chunk, size in enumerate(chunks):
            ax.barh(
                -row,
                size,
                left=left,
                height=0.55,
                color=colours[trees[chunk]],
                edgecolor="white",
                linewidth=2,
            )
            ax.text(
                left + size / 2,
                -row,
                f"tree {trees[chunk]}\n{size}",
                ha="center",
                va="center",
                fontsize=8,
            )
            left += size
    ax.set_yticks([0, -1], ["before", "after the move"])
    ax.set_xlabel("cells along the space-filling curve")
    ax.set_title(
        f"Move {move + 1} of the multiscale quantised decomposition: tree {trees[donor]} is the donor, tree {trees[receiver]} the receiver; "
        "all cuts in between shift"
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    figure.savefig(picture("neighbour-balancing-move"), dpi=150)
    plt.close(figure)

    # Largest and smallest tree over the moves
    figure, axes = plt.subplots(
        1, 1, figsize=(6, 3.4), constrained_layout=True, squeeze=False
    )
    axes = axes[0]
    for ax, (name, (sizes, history)) in zip(axes, records.items()):
        steps = range(len(sizes))
        for label, values, colour in [
            ("largest tree", [max(x) for x in sizes], "#2a78d6"),
            ("smallest tree", [min(x) for x in sizes], "#eb6834"),
        ]:
            ax.plot(
                steps, values, color=colour, linewidth=2, marker="o", ms=3, label=label
            )
        ax.axhline(
            sum(sizes[0]) / number_of_trees,
            color="gray",
            ls="--",
            lw=1,
            label="optimum",
        )
        ax.set_title(f"{name}: {len(history)} moves")
        ax.set_xlabel("accepted moves")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(0, 6500)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("leaf cells")
    axes[0].legend(loc="lower left", fontsize=8)
    figure.savefig(picture("neighbour-balancing-history"), dpi=150)
    plt.close(figure)

    # Before and after per tree
    figure, axes = plt.subplots(
        1, 1, figsize=(6, 3.4), constrained_layout=True, squeeze=False
    )
    axes = axes[0]
    for ax, (name, (sizes, _)) in zip(axes, records.items()):
        before, after = [
            [x[trees.index(tree)] for tree in range(number_of_trees)]
            for x in (sizes[0], sizes[-1])
        ]
        positions = np.arange(number_of_trees)
        ax.bar(positions - 0.2, before, 0.38, color="#b5b3ac", label="before")
        ax.bar(positions + 0.2, after, 0.38, color="#2a78d6", label="after")
        optimum = sum(before) / number_of_trees
        ax.axhline(optimum, color="black", ls="--", lw=1, label="optimum")
        ax.set_title(
            f"{name}\nmax/optimum {max(before) / optimum:.3f} to {max(after) / optimum:.3f}"
        )
        ax.set_xticks(positions)
        ax.set_xlabel("tree")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("leaf cells")
    axes[0].set_ylim(0, 7200)
    axes[0].legend(fontsize=8)
    figure.savefig(picture("neighbour-balancing-effect"), dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    # The logger writes a log file when the script terminates. Keep it out of the repository.
    log_directory = tempfile.mkdtemp()
    peano4.api.Logger().file_name = os.path.join(log_directory, "log.md")
    peano4.api.Logger().verbosity = peano4.api.LoggerVerbosity.OFF
    flowchart_picture()
    input_picture()
    sizes_picture()
    leaf_distribution_picture()
    bottom_up_picture()
    multiscale_picture()
    renumber_picture()
    split_plan_picture()
    tree_visualiser_picture()
    logger_pictures()
    neighbour_balancing_pictures()
