# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
"""!

Distribute the leaves along Peano's space-filling curve in the order in which Peano forks the trees

See the ADR toolbox/loadbalancing/adrs/0003. If a tree forks early, it does not get the cells of the
offline plan but the next cells along the curve: Hardcoded issues its splits in the order of the list,
and each split hands the first cells of the splitting tree along the curve (as the mesh looks at the time of the split) to the new
tree. The plan only predicts what happens if it hands out the leaves in the same way: Tree 1 gets the
first chunk of the curve, tree 2 the second one and so forth, and tree 0 keeps the rest.

The routine also solves a problem of adaptive meshes: Peano forks a tree before the adaptivity criterion has
refined the mesh. The new tree receives a number of cells of the regular mesh, and it can only unfold
into the leaves of the plan if the plan cuts the mesh between these cells. We call the cells of the
finest level which is complete (all cells exist) atomic and let the chunks begin and end between atoms. A chunk
then consists of whole atoms and still balances the leaves, as the atoms carry their leaves along as weight.

"""

import numpy as np

from ..Tree import Tree
from . import TreeArrays
from .SFC import Cartesian_to_Peano_2d, Cartesian_to_Peano_3d


def _along_periodic_boundary(level: int, coordinates, periodic_BC) -> bool:
    if periodic_BC is None:
        return False
    size = 3 ** (level + 1)
    return any(
        is_periodic and (coordinate == 0 or coordinate == size - 1)
        for coordinate, is_periodic in zip(coordinates, periodic_BC)
    )


def atomic_level(peano_tree: Tree) -> int:
    """!
    Finest level on which all cells exist

    The cells of this level are the atoms of the decomposition. Level 0 is the coarsest.
    If not even the coarsest level is complete, we return 0.

    @param peano_tree: toolbox.loadbalancing.api.Tree.Tree
      Tree.
    """
    weights, _ = TreeArrays.read_arrays(peano_tree)
    result = 0
    for level, weight in enumerate(weights):
        if (weight == 1).all():
            result = level
    return result


def distribute_leaves_along_sfc(
    peano_tree: Tree,
    decomposition,
    periodic_BC: list[bool] | None = None,
    atomic_cells: bool = True,
) -> tuple[bool, list[int]]:
    """!
    Hand the leaves of tree 0 out in chunks along the space-filling curve

    Tree j with j>0 gets the jth chunk of the curve, and tree 0 keeps the rest, i.e. the tail of the
    curve, and the leaves along periodic boundaries, which Peano never hands out. The size of a chunk is the size of the decomposition, i.e. tree 0 receives
    what the decomposition prescribes for tree 0 in total only if the leaves along the periodic
    boundaries are not counted twice. The chunks end between atoms (see atomic_level()) if atomic_cells holds: The
    end of a chunk is the boundary between two atoms which is closest to the prescribed end. Without
    atomic cells, a chunk ends after exactly the prescribed number of leaves.

    @param peano_tree: toolbox.loadbalancing.api.Tree.Tree
      Tree to update (modified in place). All leaves belong to tree 0.

    @param decomposition: [int]
      Number of leaves per tree.

    @param periodic_BC: [bool] or None
      One flag per axis. The leaves along periodic boundaries stay on tree 0.

    @param atomic_cells: bool
      Cut between the cells of the finest complete level only.

    @return (bool, [int])
      Whether there were leaves, and the number of leaves per tree.
    """
    dimension = peano_tree._dimension
    maximum_level = peano_tree._max_level
    to_peano = Cartesian_to_Peano_2d if dimension == 2 else Cartesian_to_Peano_3d
    weights, colours = TreeArrays.read_arrays(peano_tree)
    leaf_masks = TreeArrays.leaf_masks(weights)
    atoms_level = atomic_level(peano_tree) if atomic_cells else None

    keys = []
    leaves = []
    for level, mask in enumerate(leaf_masks):
        for index in np.argwhere(mask & (colours[level] == 0)):
            index = tuple(int(i) for i in index)
            size = 3 ** (level + 1)
            key = to_peano(index, size) * 3 ** (dimension * (maximum_level - 1 - level))
            keys.append(key)
            leaves.append((level, index))
    if not leaves:
        return (False, [0] * len(decomposition))

    order = np.argsort(np.array(keys, dtype=object), kind="stable")
    moved_nodes = [0] * len(decomposition)
    sequence = []
    atom_of_leaf = []
    for position in order:
        level, index = leaves[position]
        if _along_periodic_boundary(level, index, periodic_BC):
            moved_nodes[0] += 1
            continue
        sequence.append((level, index))
        if atoms_level is None or level <= atoms_level:
            atom_of_leaf.append((level, index))
        else:
            atom_of_leaf.append(
                (atoms_level, tuple(i // 3 ** (level - atoms_level) for i in index))
            )

    # The weights of the atoms along the curve
    atom_ends = []
    for position, atom in enumerate(atom_of_leaf):
        if position == len(atom_of_leaf) - 1 or atom_of_leaf[position + 1] != atom:
            atom_ends.append(position + 1)
    boundaries = np.array([0] + atom_ends)

    # Tree j > 0 gets [chunk_start[j], chunk_start[j+1]); tree 0 gets the rest
    ends = []
    previous = 0
    cumulative = 0
    for chunk in decomposition[1:]:
        cumulative += chunk
        nearest = int(np.abs(boundaries - cumulative).argmin())
        end = max(int(boundaries[nearest]), previous)
        end = min(end, len(sequence))
        ends.append(end)
        previous = end

    start = 0
    for subtree, end in enumerate(ends, start=1):
        for level, index in sequence[start:end]:
            colours[level][index] = subtree
        moved_nodes[subtree] += end - start
        start = end
    moved_nodes[0] += len(sequence) - start

    TreeArrays.write_colours(peano_tree, weights, colours)
    return (True, moved_nodes)
