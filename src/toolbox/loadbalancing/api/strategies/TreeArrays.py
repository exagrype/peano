# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
"""!

Integer view of the arrays of a toolbox.loadbalancing.api.Tree.Tree

A tree holds one numpy array per level whose entries are tuples (weight, subtree).
Python loops over such arrays are slow, and the passes of the quantised
decomposition (see the ADR toolbox/loadbalancing/adrs/0003) need to ask the same
questions over and over again: which cells are leaves, do all children of a cell
belong to the same tree, how many leaves are below a cell. The routines here convert
the arrays into integer arrays, in which level k has 3^(k+1) entries per axis and the
children of the cell (a, b, ...) are the cells (3a+i, 3b+j, ...), and back.

"""

import numpy as np

from ..Tree import Tree

NoColour = -1


def read_arrays(peano_tree: Tree) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """!
    Weights and subtree numbers of all levels as integer arrays

    @param peano_tree: toolbox.loadbalancing.api.Tree.Tree
      Tree to read.

    @return (weights, colours)
      One array per level each. The weight is 1 where a cell exists. The colour (number of the
      subtree) is NoColour where it does not.
    """
    weights = []
    colours = []
    for level in range(peano_tree._max_level):
        array = peano_tree._tree_arrays[level]
        shape = (3 ** (level + 1),) * peano_tree._dimension
        weight = np.fromiter(
            (int(entry[0]) for entry in array.flat), dtype=np.int8, count=array.size
        ).reshape(shape)
        colour = np.fromiter(
            (int(entry[1]) for entry in array.flat), dtype=np.int64, count=array.size
        ).reshape(shape)
        weights.append(weight)
        colours.append(np.where(weight == 1, colour, NoColour))
    return weights, colours


def write_colours(
    peano_tree: Tree, weights: list[np.ndarray], colours: list[np.ndarray]
) -> None:
    """!
    Write the colours of the existing cells back into the tree and update its meta data

    @param peano_tree: toolbox.loadbalancing.api.Tree.Tree
      Tree to update (modified in place).

    @param weights: [numpy array]
      As returned by read_arrays().

    @param colours: [numpy array]
      Subtree numbers.
    """
    for level in range(peano_tree._max_level):
        array = peano_tree._tree_arrays[level]
        for index in np.argwhere(weights[level] == 1):
            index = tuple(int(i) for i in index)
            new_colour = int(colours[level][index])
            if array[index][1] != new_colour:
                array[index] = (1, new_colour)
    peano_tree._subtree_count = max(
        peano_tree._subtree_count,
        1 + max((int(c.max()) for c in colours), default=0),
    )
    peano_tree.update_split_pattern()


def children_view(array: np.ndarray) -> np.ndarray:
    """!
    Group the children of each cell of the next finer level

    @param array: numpy array
      Array of level k+1, i.e. with 3^(k+2) entries per axis.

    @return numpy array
      Array with 3^(k+1) entries per axis and one additional last axis of the 3^d children of the
      cell.
    """
    dimension = array.ndim
    size = array.shape[0] // 3
    split = array.reshape([size, 3] * dimension)
    ordered = split.transpose(
        list(range(0, 2 * dimension, 2)) + list(range(1, 2 * dimension, 2))
    )
    return ordered.reshape(*([size] * dimension), 3**dimension)


def leaf_masks(weights: list[np.ndarray]) -> list[np.ndarray]:
    """!
    Boolean array per level: the cell exists and has no children

    @param weights: [numpy array]
      As returned by read_arrays().
    """
    result = []
    for level, weight in enumerate(weights):
        if level == len(weights) - 1:
            result.append(weight == 1)
        else:
            has_children = (children_view(weights[level + 1]) == 1).any(axis=-1)
            result.append((weight == 1) & ~has_children)
    return result


def leaf_counts_below(weights: list[np.ndarray]) -> list[np.ndarray]:
    """!
    Number of leaves in the subtree of each cell (a leaf counts itself)

    @param weights: [numpy array]
      As returned by read_arrays().
    """
    leaves = leaf_masks(weights)
    counts = [None] * len(weights)
    for level in range(len(weights) - 1, -1, -1):
        counts[level] = leaves[level].astype(np.int64)
        if level < len(weights) - 1:
            counts[level] = counts[level] + children_view(counts[level + 1]).sum(
                axis=-1
            )
    return counts
