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

import peano4.api
from toolbox.loadbalancing.api.input.CustomGridGenerator import CustomGridGenerator
from toolbox.loadbalancing.api.input.GridPatchFileReader import GridPatchFileReader
from toolbox.loadbalancing.api.input.RegularGridGenerator import RegularGridGenerator
import toolbox.loadbalancing.api.output.Hardcoded as Hardcoded
import toolbox.loadbalancing.api.strategies.MultiscaleTreeTopology as MultiscaleTreeTopology
import toolbox.loadbalancing.api.strategies.Decomposition as Decomposition
import toolbox.loadbalancing.api.strategies.SplitPlan as SplitPlan
import toolbox.loadbalancing.api.strategies.SplitTrees as SplitTrees
import toolbox.loadbalancing.api.strategies.TreeArrays as TreeArrays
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

    figure, ax = plt.subplots(figsize=(15, 15))
    ax.set_xlim(-0.2, 15.2)
    ax.set_ylim(-0.9, 15.3)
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

    input_row = row(14.4, [
        ("RegularGridGenerator", "regular mesh"),
        ("GridPatchFileReader", "GridPatchIndexFileReader\nmesh of a run"),
        ("CustomGridGenerator", "tree from a YAML file"),
    ], blue, 3.2)
    sizes_row = row(12.7, [
        ("equidistant_splitting()", "same number of leaves"),
        ("quantised_splitting()", "pass 1: complete subtrees"),
    ], green, 3.6)
    leaves_row = row(11.0, [
        ("traversal = sfc", "along the curve"),
        ("traversal = bfs", "level by level"),
        ("bfs_finest_first", "finest level first"),
        ("traversal = dfs", "depth first"),
    ], green, 3.1)
    hierarchy = row(9.5, [("Hierarchy optimisation", "enable_optimize_hierarchy=True")], green, 5.6, True)
    roots = row(8.0, [("Bottom-up propagation", "pass 2: bottom_up_propagation=True")], green, 5.6, True)
    topology = row(6.5, [("Multiscale tree topology", "pass 3: multiscale_tree_topology=True\n(needs pass 2)")], green, 5.6, True)
    numbering = row(5.0, [("Renumbering", "renumber_in_issue_order()\n(runs after pass 2 or 3)")], green, 5.6)
    plan = row(3.5, [("Plan", "extract_split_plan()")], yellow, 5.6)
    output = row(2.0, [("Output", "create_constructor_initialisation_string()\nassign_trees_to_ranks_round_Robin()")], yellow, 5.6)
    run = row(0.5, [("Run", "C++ class Hardcoded issues the splits")], red, 5.6)

    rows = [input_row, sizes_row, leaves_row, hierarchy, roots, topology, numbering, plan, output, run]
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

    ax.text(-0.1, 15.2, "Offline load balancing: from the mesh to the splits of a run", fontsize=12, fontweight="bold", ha="left")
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
    """! Number of leaves per tree: equidistant against quantised"""
    figure, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for ax, (leaves, trees, d, title) in zip(
        axes,
        [
            (19683, 12, 3, "19683 leaves (regular 3d mesh, level 9), 12 trees"),
            (1897, 12, 2, "1897 leaves (adaptive 2d mesh of this page), 12 trees"),
        ],
    ):
        equidistant = Decomposition._equidistant_chunks(leaves, trees)
        quantised = Decomposition.quantised_chunk_sizes(leaves, trees, d)
        x = np.arange(trees)
        ax.bar(x - 0.2, equidistant, 0.4, label="equidistant_splitting()", color="tab:blue")
        ax.bar(x + 0.2, quantised, 0.4, label="quantised_splitting()", color="tab:orange")
        ax.axhline(leaves / trees, color="black", linestyle="--", linewidth=1, label="optimum")
        for position, size in zip(x, quantised):
            ax.text(position + 0.2, size, str(size), ha="center", va="bottom", fontsize=6, rotation=90)
        ax.set_ylim(0.9 * min(equidistant + quantised), 1.12 * max(equidistant + quantised))
        ax.set_xlabel("tree")
        ax.set_ylabel("leaf cells")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, loc="upper right")
    figure.suptitle("Pass 1: sizes of the chunks. the numbers are the chunk sizes of the quantised splitting", fontsize=10)
    figure.tight_layout()
    figure.savefig(picture("sizes"), dpi=110, bbox_inches="tight")
    plt.close(figure)


def leaf_distribution_picture():
    """! The four traversals which hand the leaves out"""
    figure, axes = plt.subplots(1, 4, figsize=(18, 4.8))
    for ax, traversal in zip(axes, ["sfc", "bfs", "bfs_finest_first", "dfs"]):
        tree = adaptive_tree()
        decomposition = Decomposition.equidistant_splitting(tree, number_of_subtrees=6)
        SplitTrees.split_tree(tree, decomposition=decomposition, traversal=traversal)
        draw_leaves(ax, tree, f'traversal="{traversal}"\n6 trees, leaves per tree {[int(c) for c in tree._split_pattern]}', 6)
        ax.title.set_fontsize(8)
    figure.tight_layout()
    figure.savefig(picture("leaf-distribution"), dpi=110, bbox_inches="tight")
    plt.close(figure)


def bottom_up_picture():
    """! Who owns the inner cells before and after the bottom-up propagation"""
    figure, axes = plt.subplots(2, 3, figsize=(11, 7.5))
    for row, propagate in enumerate([False, True]):
        tree = regular_tree()
        decomposition = Decomposition.quantised_splitting(tree, number_of_subtrees=5, dimension=2, maximum_imbalance=0.3)
        SplitTrees.split_tree(tree, decomposition=decomposition, traversal="sfc", bottom_up_propagation=propagate)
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
            tree, decomposition=decomposition, traversal="sfc",
            bottom_up_propagation=True, multiscale_tree_topology=multiscale,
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
    SplitTrees.split_tree(tree, decomposition=[729 - sum(sizes)] + sizes, traversal="sfc")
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
    """! The gates of the splits: maximum mesh width per split, early forks against forks at the finest level"""
    figure, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
    for ax, early in zip(axes, [False, True]):
        tree = adaptive_tree()
        decomposition = Decomposition.quantised_splitting(tree, number_of_subtrees=12, dimension=2)
        SplitTrees.split_tree(tree, decomposition=decomposition, traversal="sfc", bottom_up_propagation=early)
        configuration, _ = Hardcoded.create_constructor_initialisation_string(
            tree, list(range(1, 12)), early_forks=early
        )
        widths = [float(w) for w in configuration.rsplit("{", 1)[1].rstrip("}").split(",")]
        plan = (
            SplitPlan.extract_split_plan(tree)
            if early
            else None
        )
        x = np.arange(len(widths))
        ax.bar(x, widths, color=[colours_of(12)(i + 1) for i in range(len(widths))], edgecolor="black", linewidth=0.4)
        ax.set_yscale("log")
        ax.set_ylim(0.01, 0.2)
        ax.set_xlabel("split (= number of the created tree minus one)")
        ax.set_xticks(x)
        ax.set_xticklabels([str(i + 1) for i in x])
        ax.set_title(
            "early_forks=True: each split waits for the level of its root cells"
            if early
            else "early_forks=False: each split waits for the finest level of the plan",
            fontsize=10,
        )
    axes[0].set_ylabel("maximum mesh width of the split")
    figure.tight_layout()
    figure.savefig(picture("split-plan"), dpi=110, bbox_inches="tight")
    plt.close(figure)


def tree_visualiser_picture():
    """! The picture of TreeVisualizer: the cells of each level of a small tree"""
    from toolbox.loadbalancing.api.visualize.TreeVisualizer import TreeVisualizer

    tree = regular_tree(2, "tree-visualiser")
    SplitTrees.split_tree(tree, decomposition=Decomposition.equidistant_splitting(tree, number_of_subtrees=3), traversal="sfc")
    with tempfile.TemporaryDirectory() as work:
        TreeVisualizer(tree, 2, filename=os.path.join(work, "tree"))
        shutil.copy(os.path.join(work, "tree.png"), picture("tree-visualiser"))


def logger_pictures():
    """! The pictures the load balancing API writes on its own if Peano's logger runs in visualisation mode"""
    peano4.api.Logger().verbosity = peano4.api.LoggerVerbosity.VISUALISATION
    with tempfile.TemporaryDirectory() as work:
        for name, propagate in [("logger-leaves-only", False), ("logger-bottom-up", True)]:
            tree = adaptive_tree("adaptive-mesh")
            decomposition = Decomposition.quantised_splitting(tree, number_of_subtrees=12, dimension=2)
            SplitTrees.split_tree(tree, decomposition=decomposition, traversal="sfc", bottom_up_propagation=propagate)
            Hardcoded.create_constructor_initialisation_string(
                tree, list(range(1, 12)), visualisation_file=picture(name)
            )
            os.remove(os.path.splitext(picture(name))[0] + ".pdf")
    peano4.api.Logger().verbosity = peano4.api.LoggerVerbosity.OFF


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
