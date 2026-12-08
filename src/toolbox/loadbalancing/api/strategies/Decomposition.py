# This file is part of the ExaHyPE2 project. For conditions of decomposition and
# use, please see the copyright notice at www.peano-framework.org

from ..Tree import Tree
from .Utils import no_split_result


def equidistant_splitting(
    peano_tree: Tree,
    number_of_subtrees: int,
    verbose=False,
):
    if number_of_subtrees <= 1:
        return no_split_result(
            f"No splitting requested (number_of_subtrees = {number_of_subtrees})."
        )

    total_leaves = peano_tree.number_of_leaves

    if total_leaves == 0:
        print("No leaf nodes found in subtree 0 to split.")
        return (False, [])

    # Calculate how many leaves each subtree should get for balanced decomposition
    leaves_per_subtree, remaining_leaves = divmod(total_leaves, number_of_subtrees)

    # Create decomposition plan
    decomposition = [
        leaves_per_subtree + (1 if subtree_id < remaining_leaves else 0)
        for subtree_id in range(number_of_subtrees)
    ]

    if verbose:
        print(
            f"Splitting tree '{peano_tree._name}' into "
            f"{number_of_subtrees} subtrees (staged workflow)"
        )
        print(f"Found {total_leaves} leaf nodes across all levels for decomposition")
        print(
            f"Target decomposition: {leaves_per_subtree} leaves per subtree, {remaining_leaves} extra leaves that have to be distributed among other trees"
        )
        print(f"Decomposition plan: {decomposition}")

    return decomposition


def _equidistant_chunks(number_of_leaves: int, number_of_subtrees: int) -> list[int]:
    """!
    Split a number of leaves into chunks which differ by at most one leaf

    @param number_of_leaves: int
      Number of leaves to hand out.

    @param number_of_subtrees: int
      Number of chunks.
    """
    chunk, residual = divmod(number_of_leaves, number_of_subtrees)
    return [chunk + (1 if i < residual else 0) for i in range(number_of_subtrees)]


def quantised_chunk_sizes(
    number_of_leaves: int,
    number_of_subtrees: int,
    dimension: int,
    maximum_imbalance: float = 0.1,
) -> list[int]:
    """!

    Chunk sizes of the quantised decomposition

    A chunk of the size @f$ m \\cdot 3^{kd} @f$ consists of @f$ m @f$ complete cells of the
    level which is @f$ k @f$ levels above the leaves, if the chunk starts at a multiple of
    @f$ 3^{kd} @f$ along the space-filling curve. The routine therefore asks for
    chunks which are as quantised as the balance allows:

    - The optimum is @f$ N/n @f$ leaves per tree. A chunk is admissible if it deviates from the
      optimum by at most maximum_imbalance (relative), i.e. it lies in the
      window @f$ [(1-\\epsilon) N/n, (1+\\epsilon) N/n] @f$.
    - @f$ k_{max} @f$ is the largest @f$ k @f$ such that @f$ 3^{kd} @f$ does not exceed
      the upper bound of the window.
    - For @f$ k = k_{max}, k_{max}-1, \\ldots, 1 @f$, we hand out as many chunks of
      multiples of @f$ 3^{kd} @f$ as possible: the multiple closest to the mean of the
      remaining leaves over the remaining trees, as long as this chunk is admissible and
      the mean of the rest remains admissible. If there is no such chunk, we continue with
      @f$ k-1 @f$.
    - The remaining trees share the remaining leaves equidistantly.

    The chunks come out coarse first. Each chunk thus starts at a multiple of its own
    granularity: all chunks before it have a coarser granularity, and a coarser granularity
    is a multiple of a finer one. With maximum_imbalance=0, the outcome is the equidistant
    decomposition.

    @param number_of_leaves: int
      Number of leaves to hand out.

    @param number_of_subtrees: int
      Number of chunks.

    @param dimension: int
      Spatial dimension d.

    @param maximum_imbalance: float
      Largest relative deviation of a chunk from the optimum which we accept for
      the quantised chunks. 0.1 means ten percent.
    """
    assert maximum_imbalance >= 0.0, "maximum_imbalance has to be non-negative"
    optimum = number_of_leaves / number_of_subtrees
    lower = optimum * (1.0 - maximum_imbalance)
    upper = optimum * (1.0 + maximum_imbalance)

    def admissible(size: float) -> bool:
        return size >= 1 and lower <= size <= upper

    granularity = 3**dimension
    largest_exponent = 0
    while granularity ** (largest_exponent + 1) <= upper:
        largest_exponent += 1

    chunks = []
    remaining_leaves = number_of_leaves
    remaining_trees = number_of_subtrees
    for exponent in range(largest_exponent, 0, -1):
        step = granularity**exponent
        while remaining_trees > 1:
            mean = remaining_leaves / remaining_trees
            nearest = round(mean / step)
            candidates = sorted(
                (m * step for m in (nearest - 1, nearest, nearest + 1) if m >= 1),
                key=lambda size: abs(size - mean),
            )
            chunk = next(
                (
                    size
                    for size in candidates
                    if admissible(size)
                    and (
                        remaining_trees == 2
                        and admissible(remaining_leaves - size)
                        or remaining_trees > 2
                        and admissible(
                            (remaining_leaves - size) / (remaining_trees - 1)
                        )
                    )
                ),
                None,
            )
            if chunk is None:
                break
            chunks.append(chunk)
            remaining_leaves -= chunk
            remaining_trees -= 1

    return chunks + _equidistant_chunks(remaining_leaves, remaining_trees)


def quantised_splitting(
    peano_tree: Tree,
    number_of_subtrees: int,
    dimension: int,
    maximum_imbalance: float = 0.1,
    verbose=False,
):
    """!

    Quantised splitting

    This is the first pass of the quantised decomposition (see the ADR
    toolbox/loadbalancing/adrs/0003). It hands out chunks of
    the type @f$ m \\cdot 3^{kd} @f$ leaves, i.e. chunks which are (multiples of) complete
    subtrees. First, it maximises the partitions of the coarsest granularity @f$ 3^{k_{max}d} @f$
    which do not create an imbalance of more than maximum_imbalance. If this is not possible
    anymore, it maximises the partitions of @f$ 3^{(k_{max}-1)d} @f$, and so forth. The
    details are in quantised_chunk_sizes().

    The chunks come out coarse first, i.e. tree 0 gets the coarsest chunk. Along the
    space-filling curve of a regular mesh, all chunks then are aligned with the cells of
    their granularity.

    @param peano_tree: toolbox.loadbalancing.api.Tree.Tree
      Tree to decompose. Only its number of leaves is used.

    @param number_of_subtrees: int
      Number of trees.

    @param dimension: int
      Spatial dimension.

    @param maximum_imbalance: float
      Relative deviation from the optimum which we tolerate for the quantised chunks.

    @return list of int
      Number of leaves per tree.
    """
    if number_of_subtrees <= 1:
        return no_split_result(
            f"No splitting requested (number_of_subtrees = {number_of_subtrees})."
        )

    total_leaves = peano_tree.number_of_leaves

    if total_leaves == 0:
        print("No leaf nodes found in subtree 0 to split.")
        return (False, [])

    decomposition = quantised_chunk_sizes(
        total_leaves, number_of_subtrees, dimension, maximum_imbalance
    )
    assert sum(decomposition) == total_leaves, "{} vs {}".format(
        sum(decomposition), total_leaves
    )

    if verbose:
        print(
            f"Splitting tree '{peano_tree._name}' into "
            f"{number_of_subtrees} subtrees (quantised, maximum imbalance {maximum_imbalance})"
        )
        print(f"Found {total_leaves} leaf nodes across all levels for decomposition")
        print(
            f"Target decomposition: {total_leaves / number_of_subtrees} leaves per subtree"
        )
        print(f"Decomposition plan: {decomposition}")

    return decomposition
