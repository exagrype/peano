# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
"""!

Inspect Peano patch files

The script prints what a Peano patch file holds: its data sets as described
by the meta data, the snapshots with their time stamps, the number of partial
files (subpartitions) per snapshot, and per snapshot the region which the data
cover as well as the smallest and largest cell and mesh sizes. It does not evaluate any quantities. Call it with

    python3 -m tarch.plotter.api.inspect solution-Euler.peano-patch-file

The file is either a meta file or a single snapshot file. The meaning of the
output is explained on the page "Inspect Peano patch files"
(@ref documentation_tarch_visualisation_inspecting-data).

"""

import importlib.util
import os
import sys
import sysconfig

# The standard library has a module inspect, too. If you run a script of this
# directory through its path, Python searches the directory first, i.e. any
# "import inspect" (numpy does one) ends up here. We then load the standard
# module and put it in our place.
if __name__ == "inspect":
    _spec = importlib.util.spec_from_file_location(
        "inspect", os.path.join(sysconfig.get_path("stdlib"), "inspect.py")
    )
    _standard_inspect = importlib.util.module_from_spec(_spec)
    sys.modules["inspect"] = _standard_inspect
    _spec.loader.exec_module(_standard_inspect)


import argparse

# Name of the documentation page which explains the output
DOCUMENTATION_PAGE = (
    'page "Inspect Peano patch files" in Peano\'s documentation (Technical '
    "Architecture (tarch) > Visualisation and data postprocessing)"
)

# Relative variation of the distances between neighbouring points up to which
# we consider data to be equidistant. Mappings are written with a few digits.
EQUIDISTANT_TOLERANCE = 1e-3


def read_snapshots(file_name):
    """!

    Read the snapshots of a meta file

    A file without any "begin dataset" line is a snapshot file itself. We
    then return one snapshot without a time stamp which consists of this file.

    @param file_name: str
      Meta file or snapshot file.

    ## Returns:

    A list of pairs (time stamp or None, list of partial files). The paths of
    the partial files are relative to the current working directory.

    """
    snapshots = []
    with open(file_name, "rb") as meta_file:
        for line in meta_file:
            words = line.decode("utf-8", errors="replace").split()
            if words[:2] == ["begin", "patch"]:
                break
            if words[:2] == ["begin", "dataset"]:
                snapshots.append([None, []])
            elif words and words[0] == "timestamp" and snapshots:
                snapshots[-1][0] = float(words[1])
            elif words and words[0] == "include" and snapshots:
                included_file = line.decode("utf-8").split('"')[1]
                snapshots[-1][1].append(
                    os.path.join(os.path.dirname(file_name), included_file)
                )
    if not snapshots:
        snapshots = [[None, [file_name]]]
    return snapshots


def read_header(file_name):
    """!

    Read the header of a snapshot file, i.e. everything in front of the first
    patch

    The header is plain text in ASCII and in binary files.

    @param file_name: str
      Snapshot file.

    ## Returns:

    A pair. The first entry is a dictionary with the entries "version",
    "format" and "dimensions". The second entry is a dictionary which maps the
    name of each data set onto a dictionary with the entries of its meta data
    block.

    """
    file_properties = {"version": "unknown", "format": "ASCII", "dimensions": None}
    data_sets = {}
    data_set = None
    within_meta_data_text = False

    with open(file_name, "rb") as patch_file:
        for raw_line in patch_file:
            line = raw_line.decode("utf-8", errors="replace").strip()
            words = line.split()
            if words[:2] == ["begin", "patch"]:
                break
            if words[:2] == ["end", "meta-data"]:
                within_meta_data_text = False
            elif within_meta_data_text:
                data_set["meta-data"].append(line)
            elif words[:2] == ["begin", "meta-data"]:
                within_meta_data_text = True
            elif words[:2] in (
                ["begin", "cell-metadata"],
                ["begin", "vertex-metadata"],
            ):
                data_set = {
                    "kind": words[1].split("-")[0],
                    "number-of-unknowns": 0,
                    "number-of-dofs-per-axis": 0,
                    "description": "",
                    "has-mapping": False,
                    "meta-data": [],
                }
                data_sets[line.split('"')[1]] = data_set
            elif words and words[0] in [
                "number-of-unknowns",
                "number-of-dofs-per-axis",
            ]:
                data_set[words[0]] = int(words[1])
            elif words and words[0] == "description":
                data_set["description"] = line[len("description") :].strip()
            elif words and words[0] == "mapping":
                data_set["has-mapping"] = True
            elif words and words[0] == "format":
                file_properties["format"] = words[1]
            elif words and words[0] == "dimensions":
                file_properties["dimensions"] = int(words[1])
            elif words[:2] == ["#", "Version"]:
                file_properties["version"] = words[2]

    return file_properties, data_sets


class PatchCollector:
    """!

    Collect offset and size of all patches of a file

    PatchFileParser calls a filter for every patch. As the filter rejects all
    of them, the parser does not convert any quantities, which makes it fast.

    """

    def __init__(self):
        self.offsets = []
        self.sizes = []

    def __call__(self, offset, size):
        self.offsets.append(offset)
        self.sizes.append(size)
        return False


def neighbour_distances(mapping, patch_size):
    """!

    Distances between neighbouring data points of one patch

    @param mapping: [float]
      Positions of the points within the unit square or cube as handed out by
      PatchFileParser, i.e. d entries per point, and the x-axis runs fastest.
      PatchFileParser creates the mapping of equidistant data if a file does
      not specify one.

    @param patch_size: (float,...)
      Size of the patch, one entry per dimension.

    ## Returns:

    A triple (smallest distance, largest distance, equidistant), or None if
    there is only one point per axis. The data are equidistant if the
    distances along each axis do not vary.

    """
    import numpy as np

    dimensions = len(patch_size)
    points = np.asarray(mapping, dtype=float).reshape(-1, dimensions)
    points_per_axis = round(len(points) ** (1.0 / dimensions))
    if points_per_axis < 2:
        return None
    grid = points.reshape((points_per_axis,) * dimensions + (dimensions,))
    grid = grid * np.asarray(patch_size)

    smallest = []
    largest = []
    equidistant = True
    for axis in range(dimensions):
        distances = np.linalg.norm(np.diff(grid, axis=axis), axis=-1)
        smallest.append(distances.min())
        largest.append(distances.max())
        if distances.max() - distances.min() > EQUIDISTANT_TOLERANCE * distances.max():
            equidistant = False
    return float(min(smallest)), float(max(largest)), equidistant


def format_size(size):
    """!

    One number if all entries of a size are the same, all of them otherwise

    """
    entries = [f"{entry:.6g}" for entry in size]
    if len(set(entries)) == 1:
        return entries[0]
    return " x ".join(entries)


def format_point(point):
    """!

    All entries of a position or of the edge lengths of a box

    """
    return " x ".join(f"{entry:.6g}" for entry in point)


def analyse_snapshot(partial_files):
    """!

    Analyse the partial files of one snapshot

    @param partial_files: [str]
      Snapshot files which together form one snapshot.

    ## Returns:

    A dictionary with the entries "files" (pairs of file properties and data
    sets as returned by read_header()), "patches", "lower-corner" and
    "upper-corner" of the box around all patches, "smallest-size",
    "largest-size", "mesh-sizes" and "problems". "mesh-sizes" maps the name of
    a data set onto a triple as returned by neighbour_distances(), taken over
    all patches.

    """
    from tarch.plotter.api.input.PatchFileParser import PatchFileParser

    result = {
        "files": [],
        "patches": 0,
        "lower-corner": None,
        "upper-corner": None,
        "smallest-size": None,
        "largest-size": None,
        "mesh-sizes": {},
        "problems": [],
    }

    for file_number, file_name in enumerate(partial_files):
        if not os.path.exists(file_name):
            result["problems"].append(f"file {file_name} does not exist")
            continue

        collector = PatchCollector()
        parser = PatchFileParser(file_name, "", file_number, patch_filter=collector)
        parser.parse_file()
        if not parser.parsed:
            result["problems"].append(f"file {file_name} could not be read")
            continue

        result["files"].append(read_header(file_name))
        result["patches"] += len(collector.sizes)
        if not collector.sizes:
            continue

        lower_corners = list(collector.offsets)
        upper_corners = [
            tuple(map(sum, zip(offset, size)))
            for offset, size in zip(collector.offsets, collector.sizes)
        ]
        if result["lower-corner"] is not None:
            lower_corners.append(result["lower-corner"])
            upper_corners.append(result["upper-corner"])
        result["lower-corner"] = tuple(map(min, zip(*lower_corners)))
        result["upper-corner"] = tuple(map(max, zip(*upper_corners)))

        sizes = collector.sizes + [
            size
            for size in [result["smallest-size"], result["largest-size"]]
            if size is not None
        ]
        result["smallest-size"] = tuple(map(min, zip(*sizes)))
        result["largest-size"] = tuple(map(max, zip(*sizes)))

        for name, data_set in parser.unknown_attributes.items():
            # A mesh has only few different patch sizes
            for size in set(collector.sizes):
                distances = neighbour_distances(data_set.mapping, size)
                if distances is None:
                    continue
                smallest, largest, equidistant = result["mesh-sizes"].get(
                    name, (float("inf"), 0.0, True)
                )
                result["mesh-sizes"][name] = (
                    min(smallest, distances[0]),
                    max(largest, distances[1]),
                    equidistant and distances[2],
                )

    return result


def print_data_sets(data_sets):
    """!

    Print the meta data of the data sets

    @param data_sets: [(str, dict)]
      Pairs of name and meta data block as returned by read_header().

    """
    from tarch.plotter.api.input.PatchFileParser import (
        unknown_names_from_description,
    )

    for name, data_set in data_sets:
        print(f'\nData set "{name}"')
        entities = {"cell": "cells", "vertex": "vertices"}[data_set["kind"]]
        print(f"  data are associated with      {entities}")
        print(f"  unknowns per data point       {data_set['number-of-unknowns']}")
        print(f"  data points per patch axis    {data_set['number-of-dofs-per-axis']}")
        print(f"  description                   {data_set['description'] or '-'}")
        unknown_names = unknown_names_from_description(
            data_set["description"], data_set["number-of-unknowns"]
        )
        if unknown_names is not None:
            print(f"  names of the unknowns         {', '.join(unknown_names)}")
        print(
            "  mapping of the data points    "
            + ("given by the file" if data_set["has-mapping"] else "none (equidistant)")
        )
        for line in data_set["meta-data"]:
            print(f"  meta-data                     {line}")


def inspect_file(file_name):
    """!

    Analyse a meta file or snapshot file and print the report

    @param file_name: str
      Meta file or snapshot file.

    """
    snapshots = read_snapshots(file_name)
    results = [analyse_snapshot(partial_files) for _, partial_files in snapshots]

    versions = set()
    formats = set()
    dimensions = set()
    data_sets = []
    for result in results:
        for file_properties, file_data_sets in result["files"]:
            versions.add(file_properties["version"])
            formats.add(file_properties["format"])
            dimensions.add(str(file_properties["dimensions"]))
            for data_set in file_data_sets.items():
                if data_set not in data_sets:
                    data_sets.append(data_set)

    print(f"File                            {file_name}")
    print(f"Version of the file format      {', '.join(sorted(versions)) or '-'}")
    print(f"Format of the quantities        {', '.join(sorted(formats)) or '-'}")
    print(f"Dimensions                      {', '.join(sorted(dimensions)) or '-'}")
    print(f"Number of snapshots             {len(snapshots)}")
    print_data_sets(data_sets)

    for number, ((time_stamp, partial_files), result) in enumerate(
        zip(snapshots, results)
    ):
        time = "unknown" if time_stamp is None else f"{time_stamp:.10g}"
        print(f"\nSnapshot {number}, time stamp {time}")
        print(f"  subpartitions (partial files) {len(partial_files)}")
        print(f"  patches (cells)               {result['patches']}")
        if result["patches"] > 0:
            extent = [
                upper - lower
                for lower, upper in zip(result["lower-corner"], result["upper-corner"])
            ]
            print(
                f"  offset of the data            {format_point(result['lower-corner'])}"
            )
            print(f"  maximum extent of the data    {format_point(extent)}")
            print(
                f"  smallest cell size            {format_size(result['smallest-size'])}"
            )
            print(
                f"  largest cell size             {format_size(result['largest-size'])}"
            )
        for name, (smallest, largest, equidistant) in result["mesh-sizes"].items():
            if equidistant:
                print(
                    f'  "{name}": equidistant, minimum effective mesh size {smallest:.6g}'
                )
            else:
                print(
                    f'  "{name}": not equidistant, h between neighbouring points '
                    f"from {smallest:.6g} to {largest:.6g}"
                )
        for problem in result["problems"]:
            print(f"  WARNING: {problem}")

    print(f"\nFor an explanation of these data, see {DOCUMENTATION_PAGE}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Peano 4 - Inspect Script. Print the meta data, snapshots, "
        "subpartitions and mesh sizes of a Peano patch file.",
        epilog=f"The output is explained on the {DOCUMENTATION_PAGE}.",
    )
    parser.add_argument(dest="filename", help="Meta file or single snapshot file")
    args = parser.parse_args()

    if not os.path.exists(args.filename):
        raise Exception(
            "Specified input file '{}' does not exist, exiting...".format(args.filename)
        )

    inspect_file(args.filename)
