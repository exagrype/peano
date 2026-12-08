# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
"""!

Second pass of the quantised decomposition: bottom-up propagation

See the ADR toolbox/loadbalancing/adrs/0003. split_tree() colours the leaves. The ancestors of
the leaves remain with tree 0, i.e. each leaf of a tree is a root cell of its own: when the
first tree hands over the cells, it has to hand over the leaves one by one, which can happen
only once the mesh is complete.

bottom_up_propagation() hands the ancestors to the tree of their descendants. A cell whose
children belong to one and the same tree belongs to this tree, too. A tree of m * 3^(k d) leaves
along the space-filling curve then consists of m cells k levels above the leaves, and of no
more than a few cells on coarser and finer levels where the chunk starts and ends. These
cells are what a split has to hand over. They exist as soon as the mesh has reached their level,
i.e. the split can fork the tree long before the mesh is complete, "knowing" that the root
cells unfold into the leaves of the plan.

"""

import numpy as np

from ..Tree import Tree
from . import TreeArrays


def bottom_up_propagation(peano_tree: Tree) -> int:
    """!
    Hand every ancestor whose children belong to one tree to this tree

    The routine works from the finest to the coarsest level. A cell takes the number of the
    tree of its children if all existing children share it. Cells with children of different
    trees keep their tree. Leaves do not change.

    @param peano_tree: toolbox.loadbalancing.api.Tree.Tree
      Tree to update (modified in place), after the leaves have been distributed.

    The tree remembers that it has been coloured (`_early_forks`), and
    toolbox.loadbalancing.api.output.Hardcoded.create_constructor_initialisation_string()
    then lets the trees fork as soon as the mesh has reached the level of their roots.

    @return int
      Number of cells which have changed their tree.
    """
    weights, colours = TreeArrays.read_arrays(peano_tree)
    changed = 0
    for level in range(peano_tree._max_level - 2, -1, -1):
        child_weights = TreeArrays.children_view(weights[level + 1]) == 1
        child_colours = TreeArrays.children_view(colours[level + 1])
        has_children = child_weights.any(axis=-1)
        smallest = np.where(child_weights, child_colours, np.iinfo(np.int64).max).min(
            axis=-1
        )
        largest = np.where(child_weights, child_colours, TreeArrays.NoColour).max(
            axis=-1
        )
        uniform = (
            (weights[level] == 1)
            & has_children
            & (smallest == largest)
            & (colours[level] != smallest)
        )
        changed += int(uniform.sum())
        colours[level][uniform] = smallest[uniform]

    TreeArrays.write_colours(peano_tree, weights, colours)
    peano_tree._early_forks = True
    return changed
