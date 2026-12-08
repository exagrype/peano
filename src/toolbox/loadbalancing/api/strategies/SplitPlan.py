# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
"""!

The splits which replay a bottom-up propagation, in the order in which Peano has to issue them

See the ADR toolbox/loadbalancing/adrs/0003. extract_split_instructions() describes the splits of
a colouring of the leaves only: Each tree is introduced at the level of its leaves, all trees are
children of tree 0, and the splits fire once the mesh is complete. After the bottom-up propagation
and the multiscale tree topology, a tree is introduced by few root cells on a coarse level, and its parent can be
another tree than tree 0. This module extracts these splits (extract_split_plan()), and it numbers
the trees such that tree t is the tth tree which Peano creates (renumber_in_issue_order()).

"""

from dataclasses import dataclass

import numpy as np

from ..Tree import Tree
from . import TreeArrays
from .SFC import Cartesian_to_Peano_2d, Cartesian_to_Peano_3d


@dataclass
class Split:
    """!
    One split of the Hardcoded load balancing

    @param parent: int
      Tree which hands over the cells.

    @param target: int
      New tree.

    @param level: int
      Level of the tree arrays (0 is the coarsest) on which the split fires: The split is due as soon
      as the mesh has reached this level.

    @param number_of_cells: int
      Number of cells of this level which the split hands over. If the roots of the new tree are on coarser
      levels, each of them counts with the number of its descendants on the level of the split.

    @param roots_per_level: dict
      Number of root cells of the new tree per level. The tree is a union of these cells.

    @param first_position: int
      Position of the first root along the Peano curve, i.e. the index of its first leaf among the
      finest cells of the tree arrays (see curve_order_violations()).
    """

    parent: int
    target: int
    level: int
    number_of_cells: int
    roots_per_level: dict
    first_position: int = 0


def _root_cells(peano_tree: Tree, weights, colours):
    """!
    Root cells of each tree: cells whose parent has another colour

    @return (dict, dict)
      Tree number to a dict of level to the pair (number of roots, set of parent colours), and
      tree number to the position of its first root along the Peano curve.
      Cells of level 0 have no parent: They are introduced by tree 0.
    """
    roots = {}
    first_positions = {}
    to_peano = (
        Cartesian_to_Peano_2d if peano_tree._dimension == 2 else Cartesian_to_Peano_3d
    )
    for level in range(peano_tree._max_level):
        existing = weights[level] == 1
        if level == 0:
            parent_colours = np.zeros_like(colours[level])
        else:
            parent_colours = colours[level - 1]
            for axis in range(peano_tree._dimension):
                parent_colours = np.repeat(parent_colours, 3, axis=axis)
        introduced = (
            existing & (colours[level] != parent_colours) & (colours[level] > 0)
        )
        for index in np.argwhere(introduced):
            index = tuple(int(i) for i in index)
            target = int(colours[level][index])
            per_level = roots.setdefault(target, {})
            count, parents = per_level.setdefault(level, [0, set()])
            per_level[level][0] = count + 1
            parents.add(int(parent_colours[index]))
            position = to_peano(index, 3 ** (level + 1)) * 3 ** (
                peano_tree._dimension * (peano_tree._max_level - 1 - level)
            )
            first_positions[target] = min(
                first_positions.get(target, position), position
            )
    return roots, first_positions


def extract_split_plan(peano_tree: Tree) -> list[Split]:
    """!
    Splits of a colouring where each tree forks as soon as the mesh has resolved its root cells

    A tree whose roots live on one level l forks when the mesh has reached this level, and
    hands over its roots. A tree with roots on several levels (ragged ends of a chunk) forks
    when the mesh has reached the finest of these levels. It hands over the cells of this
    level which make up its roots, i.e. a root on a coarser level counts with
    3^(d (finest-level - level of the root)) cells.

    The splits come in the order in which Peano has to issue them: coarse levels first, and
    trees with a smaller number first on one level. A parent therefore always forks before its
    children, as the roots of the children lie below the roots of the parent. They only name the
    parent of the roots. A tree whose roots have different parents is
    reported with the parent of the finest roots.

    @param peano_tree: toolbox.loadbalancing.api.Tree.Tree
      Tree with the colouring.
    """
    if peano_tree._subtree_count <= 1:
        return []

    weights, colours = TreeArrays.read_arrays(peano_tree)
    roots, first_positions = _root_cells(peano_tree, weights, colours)
    dimension = peano_tree._dimension

    result = []
    for target, per_level in roots.items():
        finest = max(per_level)
        parents = per_level[finest][1]
        number_of_cells = sum(
            count * 3 ** (dimension * (finest - level))
            for level, (count, _) in per_level.items()
        )
        result.append(
            Split(
                parent=min(parents),
                target=target,
                level=finest,
                number_of_cells=number_of_cells,
                roots_per_level={
                    level: count for level, (count, _) in per_level.items()
                },
                first_position=first_positions[target],
            )
        )
    result.sort(key=lambda split: (split.level, split.target))
    return result


def renumber_in_issue_order(peano_tree: Tree) -> dict[int, int]:
    """!
    Number the trees in the order in which their splits are issued

    Peano's nth split creates the tree with the number n (round robin over the ranks), and
    Hardcoded refers to the trees through these numbers. A plan whose trees fork on different
    levels, or a plan with a tree topology, has to number the trees accordingly: Tree 1 is the tree
    of the first split, and the parent of a split is created before the split.

    @param peano_tree: toolbox.loadbalancing.api.Tree.Tree
      Tree with the colouring (modified in place).

    @return dict
      Old number of a tree to its new number.
    """
    splits = extract_split_plan(peano_tree)
    renumbering = {0: 0}
    for position, split in enumerate(splits):
        renumbering[split.target] = position + 1
    for subtree in range(peano_tree._subtree_count):
        renumbering.setdefault(subtree, subtree)
    if all(old == new for old, new in renumbering.items()):
        return renumbering

    lookup = np.full(max(renumbering) + 2, TreeArrays.NoColour, dtype=np.int64)
    for old, new in renumbering.items():
        lookup[old] = new
    weights, colours = TreeArrays.read_arrays(peano_tree)
    colours = [
        np.where(weight == 1, lookup[colour], TreeArrays.NoColour)
        for weight, colour in zip(weights, colours)
    ]
    TreeArrays.write_colours(peano_tree, weights, colours)
    return renumbering


def curve_order_violations(peano_tree: Tree) -> list[tuple[int, int, int]]:
    """!
    Splits whose cells lie in another order along the curve than the order in which Peano issues the splits

    A split hands over the first cells of its parent along the curve. If the trees of one parent are
    not numbered in the order in which their cells appear along the curve, the run hands out other
    cells than the plan. This happens if trees fork on different levels while the plan lays them out
    in another order. The offline plan is then only correct in the number of cells, not in
    the position of the cells.

    @param peano_tree: toolbox.loadbalancing.api.Tree.Tree
      Tree with the colouring.

    @return [(int, int, int)]
      Triples (parent, tree, later tree) of trees of the same parent which are issued in the wrong order.
    """
    last_of_parent = {}
    result = []
    for split in extract_split_plan(peano_tree):
        previous = last_of_parent.get(split.parent)
        if previous is not None and previous.first_position > split.first_position:
            result.append((split.parent, previous.target, split.target))
        last_of_parent[split.parent] = split
    return result


def topology_depth(plan: list[Split]) -> int:
    """!
    Depth of the tree topology which the splits create

    A plan in which all trees are children of tree 0 has depth 1. A chain, in which a tree
    forks a tree which forks another tree, has depth 3.

    @param plan: [Split]
      Splits as returned by extract_split_plan().
    """
    depth = {0: 0}
    for split in plan:
        depth[split.target] = depth[split.parent] + 1
    return max(depth.values())
