# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
"""!

Inspect the decomposition which the offline load balancing computes for a stored mesh

single-black-hole.py --plot-mesh writes the mesh of a run into the subdirectory
meshes (mesh-amr0.peano-patch-file, mesh-amr1.peano-patch-file, ...). This
script loads such a mesh and applies the partitioning strategies of the offline
load balancing to it, without generating or compiling any code of the benchmark:

    python3 inspect-decomposition.py illustrations/mesh-amr1.peano-patch-file --trees 12

A strategy combines the passes of the offline decomposition (ADRs
toolbox/loadbalancing/adrs/0003, 0005 and 0007). The leaves are always handed out along the
space-filling curve and the trees always fork as soon as the mesh has reached the level
of their root cells (bottom-up propagation).

- equidistant: all trees the same number of leaves. The baseline.
- multiscale-quantised: pass 1, the cuts move to the edges of coarse cells as far as the
  balance (--tolerance) allows.
- multiscale-tree-topology: pass 3, equidistant chunk sizes.
- multiscale-quantised+multiscale-tree-topology: passes 1 and 3.
- multiscale-quantised+multiscale-tree-topology+post-smoothing: additionally, one largest
  and one smallest tree exchange cells with their neighbours along the space-filling curve.
  The tree topology does not change.

For each strategy, the script prints the number of splits, the depth of the tree topology (1: all trees are
children of tree 0), the levels on which the trees fork (the mesh has level 2 when it has 27 cells per axis),
the number of trees which tree 0 forks itself, the leaf cells per tree and the imbalance (largest tree over
the optimum), and it writes the constructor arguments which Hardcoded would receive. With the
default verbosity (visualisation), the creation of these arguments draws the decomposition into
<output-directory>/<mesh>-<strategy>-<trees>trees.png: three slices
through the centre of the domain and the number of leaf cells per tree
(toolbox.loadbalancing.api.visualize.DecompositionVisualizer). Run with
--verbosity text or off to skip the pictures.

"""

import argparse
import contextlib
import io
import os
import sys

import peano4.api
import toolbox.loadbalancing.api.input.GridPatchFileReader as GridPatchFileReader
import toolbox.loadbalancing.api.strategies.SplitTrees as SplitTrees
import toolbox.loadbalancing.api.strategies.Decomposition as Decomposition
import toolbox.loadbalancing.api.strategies.MultiscaleTreeTopology as MultiscaleTreeTopology
import toolbox.loadbalancing.api.strategies.SplitPlan as SplitPlan
import toolbox.loadbalancing.api.output.Hardcoded as Hardcoded


## Strategy to (multiscale quantised chunk sizes, mode of the multiscale tree topology)
Strategies = {
    "equidistant": (False, MultiscaleTreeTopology.Mode.Off),
    "multiscale-quantised": (True, MultiscaleTreeTopology.Mode.Off),
    "multiscale-tree-topology": (False, MultiscaleTreeTopology.Mode.On),
    "multiscale-quantised+multiscale-tree-topology": (
        True,
        MultiscaleTreeTopology.Mode.On,
    ),
    "multiscale-quantised+multiscale-tree-topology+post-smoothing": (
        True,
        MultiscaleTreeTopology.Mode.OnWithPostSmoothing,
    ),
}
Verbosities = {mode.name.lower(): mode for mode in peano4.api.LoggerVerbosity}


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Inspect the decomposition of a stored mesh for different partitioning strategies",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "mesh_file",
        help="Index file of a mesh snapshot, e.g. illustrations/mesh-amr1.peano-patch-file",
    )
    parser.add_argument(
        "--mesh-snapshot",
        type=int,
        default=GridPatchFileReader.LAST_SNAPSHOT,
        help="Snapshot of the file if it holds several (negative numbers count from the end)",
    )
    parser.add_argument("--trees", type=int, default=12, help="Number of trees")
    parser.add_argument(
        "--strategy",
        nargs="+",
        choices=list(Strategies),
        default=list(Strategies),
        help="Combination of the passes of the offline decomposition",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.5,
        help="Largest relative deviation of a multiscale quantised chunk from the optimum",
    )
    parser.add_argument(
        "--verbosity",
        choices=list(Verbosities),
        default="visualisation",
        help="visualisation draws one image per strategy, text and off do not",
    )
    parser.add_argument(
        "--output-directory", default=".", help="Directory for the images"
    )
    arguments = parser.parse_args()
    if arguments.trees < 2:
        parser.error("--trees has to be at least 2")
    return arguments


def read_mesh(arguments):
    """! Fresh tree of the mesh (the splitting modifies the tree in place)"""
    with contextlib.redirect_stdout(io.StringIO()):
        return GridPatchFileReader.GridPatchIndexFileReader(
            index_file=arguments.mesh_file,
            snapshot=arguments.mesh_snapshot,
            dimensions=3,
        )


def decompose(arguments, strategy):
    """! Split the mesh with one strategy and return the tree and the Hardcoded arguments"""
    quantised, topology = Strategies[strategy]
    tree = read_mesh(arguments)
    with contextlib.redirect_stdout(io.StringIO()):
        if quantised:
            decomposition = Decomposition.multiscale_quantised_splitting(
                peano_tree=tree,
                number_of_subtrees=arguments.trees,
                maximum_imbalance=arguments.tolerance,
                periodic_BC=[False, False, False],
            )
        else:
            decomposition = Decomposition.equidistant_splitting(
                peano_tree=tree,
                number_of_subtrees=arguments.trees,
            )
        SplitTrees.split_tree(
            tree,
            decomposition=decomposition,
            periodic_BC=[False, False, False],
            multiscale_tree_topology=topology,
        )
    mesh_name = os.path.basename(arguments.mesh_file).split(".")[0]
    tree._name = f"{mesh_name}, {strategy}, {arguments.trees} trees"
    image = os.path.join(
        arguments.output_directory,
        f"{mesh_name}-{strategy}-{arguments.trees}trees.png",
    )
    destination_ranks = Hardcoded.assign_trees_to_ranks_round_Robin(
        number_of_subtrees=tree.number_of_subtrees, max_ranks=1
    )
    configuration, _ = Hardcoded.create_constructor_initialisation_string(
        tree, destination_ranks, visualisation_file=image
    )
    return tree, configuration


def main():
    arguments = parse_arguments()
    peano4.api.Logger().verbosity = Verbosities[arguments.verbosity]
    os.makedirs(arguments.output_directory, exist_ok=True)

    print(
        f"{'strategy':<60} {'splits':>6} {'depth':>5} {'from 0':>6} {'fork levels':<12} {'max/opt':>8}  leaf cells per tree"
    )
    for strategy in arguments.strategy:
        tree, configuration = decompose(arguments, strategy)
        counts = [int(c) for c in tree._split_pattern]
        optimum = sum(counts) / len(counts)
        plan = SplitPlan.extract_split_plan(tree)
        depth = SplitPlan.topology_depth(plan)
        from_zero = sum(1 for split in plan if split.parent == 0)
        levels = ",".join(
            str(level) for level in sorted({split.level for split in plan})
        )
        print(
            f"{strategy:<60} {len(counts) - 1:>6} {depth:>5} {from_zero:>6} {levels:<12} "
            f"{max(counts) / optimum:>8.3f}  {counts}"
        )


if __name__ == "__main__":
    main()
