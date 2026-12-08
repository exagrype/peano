# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
"""!

Third pass of the quantised decomposition: multiscale tree topology (chains of partitions)

See the ADR toolbox/loadbalancing/adrs/0003. After the bottom-up propagation, each tree is
a union of few root cells, and tree 0 hands over all of them. If a sequence of trees
holds exactly the leaves of one coarse cell c (the trees of i_1 3^(kd), i_2 3^(kd), ...
leaves whose sum is a multiple of 3^((k+1)d), along the space-filling curve), tree 0 does
not have to fork all of them. It can fork a single tree, the head of the chain, which owns c as one cell.
This tree unfolds together with the mesh and splits the other trees of the chain off
once their cells exist: The tree topology over the ranks is no longer flat.

The colouring encodes the topology. The cell c and all cells below c which hold
leaves of several trees get the number of the head. The cells of the other trees then are
roots below a cell of the head, and extract_split_plan() names the head as their parent.

Chains nest: Within the cell of a chain, the trees of a smaller cell can form a chain of their own,
and the head of the outer chain forks the head of the inner one.

"""

from dataclasses import dataclass, field

import numpy as np

from ..Tree import Tree
from . import TreeArrays
from .BottomUpPropagation import bottom_up_propagation


@dataclass
class Chain:
    """!
    A cell whose leaves belong to a few trees only, and which is forked as one cell

    @param level: int
      Level of the cell c.

    @param coordinates: tuple
      Coordinates of c on this level.

    @param head: int
      Tree which owns c, and which forks the other trees of the chain.

    @param trees: [int]
      All trees which hold leaves in c, the head included.

    @param nested: [Chain]
      Maximal chains within c. Their head belongs to the trees of this chain, too.
    """

    level: int
    coordinates: tuple
    head: int
    trees: list
    nested: list = field(default_factory=list)


def _ancestor(level: int, coordinates, target_level: int) -> tuple:
    """! Coordinates of the ancestor of a cell on a coarser level"""
    factor = 3 ** (level - target_level)
    return tuple(int(c) // factor for c in coordinates)


def _lowest_common_cell(leaves: list) -> tuple:
    """!
    Smallest cell which holds all leaves of a tree

    @param leaves: [(level, coordinates)]
      Leaves of the tree.

    @return (level, coordinates)
      The level is -1 if the leaves have no common ancestor, i.e. if the tree is not
      within a cell of level 0.
    """
    finest_common = min(level for level, _ in leaves)
    for target_level in range(finest_common, -1, -1):
        ancestors = {
            _ancestor(level, coordinates, target_level) for level, coordinates in leaves
        }
        if len(ancestors) == 1:
            return target_level, next(iter(ancestors))
    return -1, ()


def _contains(level: int, coordinates, inner_level: int, inner_coordinates) -> bool:
    """! Does the cell contain the (other) cell, which may be the cell itself?"""
    return inner_level >= level and _ancestor(
        inner_level, inner_coordinates, level
    ) == tuple(coordinates)


def multiscale_tree_topology(
    peano_tree: Tree, minimum_chain_length: int = 2
) -> list[Chain]:
    """!
    Find the chains of the multiscale tree topology and give the cells of a chain to its head

    A cell c forms a chain if

    - all leaves below c belong to trees other than tree 0,
    - none of these trees has a leaf outside of c, and
    - it holds leaves of at least minimum_chain_length trees.

    The routine picks the maximal such cells, and in each of them the maximal chains
    which are nested. The head of a chain is a tree of the chain which does not
    belong to a nested chain. If all trees belong to nested chains, c is no chain:
    A head without cells of its own is not a tree. In the cell c of a chain, all cells which hold the leaves
    of several trees, and which are not part of a nested chain, get the number of the head.
    This colouring makes the head the parent of the other trees. The routine runs
    the bottom-up propagation first if the tree has not been coloured yet, as only the complete blocks of
    this colouring are root cells.

    @param peano_tree: toolbox.loadbalancing.api.Tree.Tree
      Tree after the distribution of the leaves (modified in place).

    @param minimum_chain_length: int
      Smallest number of trees which a chain has to join.

    @return [Chain]
      The maximal chains (the nested ones are attached to them).
    """
    if not getattr(peano_tree, "_early_forks", False):
        bottom_up_propagation(peano_tree)

    weights, colours = TreeArrays.read_arrays(peano_tree)
    leaf_mask = TreeArrays.leaf_masks(weights)
    leaf_counts = TreeArrays.leaf_counts_below(weights)

    leaves_of_tree: dict[int, list] = {}
    for level, mask in enumerate(leaf_mask):
        for index in np.argwhere(mask & (colours[level] > 0)):
            index = tuple(int(i) for i in index)
            leaves_of_tree.setdefault(int(colours[level][index]), []).append(
                (level, index)
            )

    common_cell = {
        tree: _lowest_common_cell(leaves) for tree, leaves in leaves_of_tree.items()
    }
    number_of_leaves = {tree: len(leaves) for tree, leaves in leaves_of_tree.items()}
    trees_with_cell = [tree for tree, (level, _) in common_cell.items() if level >= 0]

    candidates = set()
    for tree in trees_with_cell:
        level, coordinates = common_cell[tree]
        for coarser in range(level + 1):
            candidates.add((coarser, _ancestor(level, coordinates, coarser)))

    valid = {}
    for level, coordinates in candidates:
        inside = [
            tree
            for tree in trees_with_cell
            if _contains(level, coordinates, *common_cell[tree])
        ]
        if len(inside) < minimum_chain_length:
            continue
        if sum(number_of_leaves[tree] for tree in inside) == int(
            leaf_counts[level][coordinates]
        ):
            valid[(level, coordinates)] = sorted(inside)

    # From the finest to the coarsest cell: which valid cells are chains, and what do they nest?
    chains: dict[tuple, Chain] = {}
    uncontained: list[tuple] = []
    for key in sorted(valid, key=lambda key: -key[0]):
        level, coordinates = key
        nested = [
            other
            for other in uncontained
            if other[0] > level and _contains(level, coordinates, *other)
        ]
        covered = {tree for other in nested for tree in chains[other].trees}
        heads = [tree for tree in valid[key] if tree not in covered]
        if not heads:
            continue
        head = max(heads, key=lambda tree: (number_of_leaves[tree], -tree))
        chains[key] = Chain(
            level, coordinates, head, valid[key], [chains[other] for other in nested]
        )
        uncontained = [other for other in uncontained if other not in nested] + [key]

    if not chains:
        return []

    # The deepest chain owns a cell. Coarser chains own what is not owned by a finer one.
    owner = [np.full(weight.shape, -1, dtype=np.int64) for weight in weights]
    ordered = sorted(chains, key=lambda key: key[0])
    for number, (level, coordinates) in enumerate(ordered):
        for finer in range(level, peano_tree._max_level):
            width = 3 ** (finer - level)
            block = tuple(slice(c * width, (c + 1) * width) for c in coordinates)
            owner[finer][block] = number

    # Cells which hold the leaves of several trees
    smallest = [None] * len(weights)
    largest = [None] * len(weights)
    for level in range(len(weights) - 1, -1, -1):
        low = np.where(leaf_mask[level], colours[level], np.iinfo(np.int64).max)
        high = np.where(leaf_mask[level], colours[level], TreeArrays.NoColour)
        if level < len(weights) - 1:
            child_low = TreeArrays.children_view(smallest[level + 1]).min(axis=-1)
            child_high = TreeArrays.children_view(largest[level + 1]).max(axis=-1)
            low = np.minimum(low, child_low)
            high = np.maximum(high, child_high)
        smallest[level] = low
        largest[level] = high

    for number, key in enumerate(ordered):
        head = chains[key].head
        for level in range(len(weights)):
            mixed = (
                (weights[level] == 1)
                & (owner[level] == number)
                & (smallest[level] != largest[level])
            )
            colours[level][mixed] = head

    TreeArrays.write_colours(peano_tree, weights, colours)
    return [chains[key] for key in uncontained]
