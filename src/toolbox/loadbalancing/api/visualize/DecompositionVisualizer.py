# This file is part of the Peano load balancing toolbox. For conditions of
# distribution and use, please see the copyright notice at www.peano-framework.org
import os

import numpy as np

"""!
Visualisation of the outcome of an offline decomposition

The offline load balancing assigns each leaf cell of a toolbox.loadbalancing.api.Tree.Tree
to a tree (subdomain). plot_decomposition() draws this assignment:

- For 3d meshes, three slices through the centre of the domain (xy, xz and yz). Each leaf
  cell which the slice cuts is drawn as a square in the colour of its tree. The slices
  show the adaptive mesh (the cells are outlined) and the shape of the subdomains.
- For 2d meshes, the mesh itself.
- A bar chart with the number of leaf cells per tree, i.e. the load balance, together
  with the optimal share.

The routine is tied to the Peano logging: Hardcoded.create_constructor_initialisation_string()
calls it if peano4.api.Logger().is_visualisation.
"""

_COLOUR_MAP = "tab20"


def _leaf_masks_and_owners(tree):
    """!
    Per level of the tree, a boolean array flagging the leaves and an int array with their owner

    @param tree: toolbox.loadbalancing.api.Tree.Tree
      Tree after the split (or any tree: then everything belongs to tree 0).
    """
    result = []
    for level, level_array in enumerate(tree._tree_arrays):
        data = np.array(level_array.tolist())
        exists = data[..., 0] == 1
        owner = data[..., 1].astype(int)
        if level == tree._max_level - 1:
            has_children = np.zeros_like(exists)
        else:
            has_children = np.array(tree._tree_arrays[level + 1].tolist())[..., 0] == 1
            has_children = has_children[(slice(None, None, 3),) * tree._dimension]
        result.append((exists & ~has_children, owner))
    return result


def _slice_polygons(leaves, tree, axis):
    """!
    Squares and owners of all leaves which the plane through the domain centre cuts

    The cell with index n//2 of a level with n=3^k cells per axis holds the centre of the
    domain. @return (polygons, owners) where each polygon is a 4x2 array in the two
    coordinates of the plane (the axes other than axis, in increasing order).
    """
    axes = [a for a in range(3) if a != axis]
    polygons = []
    owners = []
    for level, (mask, owner) in enumerate(leaves):
        n = mask.shape[0]
        index = [slice(None)] * 3
        index[axis] = n // 2
        mask_slice = mask[tuple(index)]
        owner_slice = owner[tuple(index)]
        h = [tree._domain_size[a] / n for a in axes]
        o = [tree._domain_offset[a] for a in axes]
        for i, j in zip(*np.nonzero(mask_slice)):
            x0 = o[0] + i * h[0]
            y0 = o[1] + j * h[1]
            polygons.append(
                [(x0, y0), (x0 + h[0], y0), (x0 + h[0], y0 + h[1]), (x0, y0 + h[1])]
            )
            owners.append(owner_slice[i, j])
    return polygons, owners


def _2d_polygons(leaves, tree):
    polygons = []
    owners = []
    for level, (mask, owner) in enumerate(leaves):
        n = mask.shape[0]
        h = [tree._domain_size[a] / n for a in range(2)]
        o = tree._domain_offset
        for i, j in zip(*np.nonzero(mask)):
            x0 = o[0] + i * h[0]
            y0 = o[1] + j * h[1]
            polygons.append(
                [(x0, y0), (x0 + h[0], y0), (x0 + h[0], y0 + h[1]), (x0, y0 + h[1])]
            )
            owners.append(owner[i, j])
    return polygons, owners


def plot_decomposition(tree, file_name, title=None, show=False):
    """!
    Write a picture of the decomposition of a tree

    @param tree: toolbox.loadbalancing.api.Tree.Tree
      Tree after SplitTrees.split_tree(), i.e. each leaf knows its owner.

    @param file_name: str
      Name of the image file (e.g. a .png).

    @param title: str or None
      Headline of the figure.

    @param show: bool
      Open the figure in a window without blocking the script (the window stays
      until the user closes it or the script terminates; a headless matplotlib
      backend silently ignores this).

    @return str
      The name of the image file written. A PDF of the same figure is written
      next to it (same name, extension .pdf).
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import ListedColormap, BoundaryNorm

    number_of_trees = max(int(tree.number_of_subtrees), 1)
    colours = plt.get_cmap(_COLOUR_MAP).colors
    colour_map = ListedColormap([colours[i % len(colours)] for i in range(number_of_trees)])
    norm = BoundaryNorm(np.arange(-0.5, number_of_trees + 0.5), number_of_trees)

    leaves = _leaf_masks_and_owners(tree)

    if tree._dimension == 3:
        panels = [
            (2, "slice z = centre", ("x", "y")),
            (1, "slice y = centre", ("x", "z")),
            (0, "slice x = centre", ("y", "z")),
        ]
        figure = plt.figure(figsize=(20, 10))
        grid = figure.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.3], height_ratios=[1, 0.9])
        axes = [figure.add_subplot(grid[0, i]) for i in range(4)]
        topology_axes = figure.add_subplot(grid[1, :])
        for axis_id, (axis, name, labels) in enumerate(panels):
            polygons, owners = _slice_polygons(leaves, tree, axis)
            _draw(axes[axis_id], polygons, owners, colour_map, norm, tree, [a for a in range(3) if a != axis], labels, name)
        bar_axes = axes[3]
    else:
        figure = plt.figure(figsize=(11, 10))
        grid = figure.add_gridspec(2, 2, height_ratios=[1, 0.9])
        axes = [figure.add_subplot(grid[0, i]) for i in range(2)]
        topology_axes = figure.add_subplot(grid[1, :])
        polygons, owners = _2d_polygons(leaves, tree)
        _draw(axes[0], polygons, owners, colour_map, norm, tree, [0, 1], ("x", "y"), "mesh")
        bar_axes = axes[1]

    counts = np.asarray(tree._split_pattern, dtype=float)
    if counts.size == 0:
        counts = np.zeros(1)
    bar_axes.bar(range(len(counts)), counts, color=[colour_map(i) for i in range(len(counts))], edgecolor="black", linewidth=0.4)
    optimum = counts.sum() / len(counts)
    bar_axes.axhline(optimum, color="black", linestyle="--", linewidth=1, label=f"optimum {optimum:.0f}")
    bar_axes.set_xlabel("tree")
    bar_axes.set_ylabel("leaf cells")
    bar_axes.set_title(
        f"load: max/optimum = {counts.max() / optimum:.3f}" if optimum > 0 else "load"
    )
    bar_axes.legend(loc="upper right", fontsize=8)
    if len(counts) <= 40:
        bar_axes.set_xticks(range(len(counts)))

    _draw_topology(topology_axes, tree, colour_map)

    figure.suptitle(
        (title + "\n" if title else "")
        + f"{int(tree.number_of_leaves)} leaf cells, {number_of_trees} trees",
        fontsize=11,
    )
    figure.tight_layout()
    figure.savefig(file_name, dpi=130)
    figure.savefig(os.path.splitext(file_name)[0] + ".pdf")
    if show:
        plt.show(block=False)
        plt.pause(0.001)
    else:
        plt.close(figure)
    return file_name


def _draw(ax, polygons, owners, colour_map, norm, tree, axes, labels, name):
    from matplotlib.collections import PolyCollection

    collection = PolyCollection(
        polygons, array=np.asarray(owners), cmap=colour_map, norm=norm,
        edgecolors="black", linewidths=0.15,
    )
    ax.add_collection(collection)
    lo = [tree._domain_offset[a] for a in axes]
    hi = [tree._domain_offset[a] + tree._domain_size[a] for a in axes]
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.set_title(name, fontsize=10)


def _draw_topology(ax, tree, colour_map):
    """!
    Draw the tree of trees as a graph

    Each node is a tree (subdomain), coloured as in the slices and labelled with its
    number and its number of leaf cells. An edge from p to c means that tree p splits
    off tree c, and its label gives the number of cells that p hands over in this
    split. The depth of a node is the number of splits between the tree and tree 0.

    @param ax: matplotlib.axes.Axes
      Axes to draw into.

    @param tree: toolbox.loadbalancing.api.Tree.Tree
      Tree after the split.

    @param colour_map: matplotlib.colors.Colormap
      One colour per tree.
    """
    from toolbox.loadbalancing.api.strategies.SplitTrees import (
        extract_split_instructions,
    )

    parents, sizes, subtrees, _ = extract_split_instructions(tree)
    number_of_trees = max(int(tree.number_of_subtrees), 1)
    counts = np.asarray(tree._split_pattern, dtype=int)

    parent_of = {}
    handed_over = {}
    for parent, size, subtree in zip(parents, sizes, subtrees):
        parent_of[subtree] = parent
        handed_over[subtree] = size
    children = {t: [] for t in range(number_of_trees)}
    for subtree, parent in parent_of.items():
        children.setdefault(parent, []).append(subtree)

    depth = {0: 0}
    position = {}
    next_slot = [0]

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

    for subtree, parent in parent_of.items():
        x0, y0 = position[parent], -depth[parent]
        x1, y1 = position[subtree], -depth[subtree]
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color="grey", shrinkA=14, shrinkB=14),
        )
        ax.text(
            0.5 * (x0 + x1), 0.5 * (y0 + y1), str(handed_over[subtree]),
            fontsize=7, ha="center", va="center", color="dimgrey",
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85),
        )
    for node, x in position.items():
        ax.scatter([x], [-depth[node]], s=900, color=colour_map(node), edgecolors="black", zorder=3)
        ax.text(
            x, -depth[node], f"{node}\n{counts[node] if node < len(counts) else 0}",
            ha="center", va="center", fontsize=8, zorder=4,
        )
    ax.set_title(
        "tree topology: tree (top) and its leaf cells (bottom); edge label = cells handed over by the split",
        fontsize=10,
    )
    ax.set_xlim(-0.7, max(next_slot[0] - 0.3, 0.7))
    ax.set_ylim(-max(depth.values()) - 0.7, 0.7)
    ax.axis("off")
