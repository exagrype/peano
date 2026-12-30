# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from .Visualiser import Visualiser
from ..input.PatchFileParser import unknown_names_from_description, print_progress

import itertools
import numpy as np
import os
import re
import vtk
import time
import traceback
import multiprocessing
from vtk.util.numpy_support import vtk_to_numpy
from concurrent.futures import ProcessPoolExecutor, as_completed


def build_unstructured_grid(
    cell_type,
    cell_data,
    dimensions,
    dofs_in_patch_per_axis,
    unknowns,
    depth_scaling,
    description,
    is_data_associated_to_cell,
    mapping,
    show_progress,
    release_values,
):
    """!

    Turn a list of patches into an unstructured grid

    Each patch gets vertices of its own, i.e. patches share no points. We
    allocate the VTK arrays for all patches and then fill them through NumPy
    views, as setting points, cells and values one by one from Python is slow.

    ## Arguments:

    @param cell_type: int
      vtk.VTK_PIXEL or vtk.VTK_VOXEL.

    @param cell_data: list
      Patches with the file data.

    @param dimensions: int
      Two or three.

    @param dofs_in_patch_per_axis: int
      Number of cells per patch and axis.

    @param unknowns: int
      Number of unknowns per degree of freedom. We add the subdomain number.

    @param depth_scaling: float
      2d only: The z coordinate of a patch is its width times this factor.

    @param description: str
      Description of the unknowns, which becomes part of the array name.

    @param is_data_associated_to_cell: bool
      Whether the data is cell data or vertex data.

    @param mapping: list
      Relative coordinates of the vertices within a patch, one d-tuple per
      vertex.

    @param show_progress: bool
      Print a progress bar.

    @param release_values: bool
      Set the values of each patch to None once they are in the grid. The
      patches are unusable afterwards, but the memory footprint is lower.
      Dropping the whole list once the grid has been built does not work: In
      our measurements, the process then held on to the memory while the file
      was written.

    ## Returns:

    The vtk.vtkUnstructuredGrid.

    """
    vertices_per_axis = dofs_in_patch_per_axis + 1
    points_per_patch = vertices_per_axis**dimensions
    cells_per_patch = dofs_in_patch_per_axis**dimensions
    values_per_patch = (
        cells_per_patch if is_data_associated_to_cell else points_per_patch
    )
    corners_per_cell = 2**dimensions

    points = vtk.vtkPoints()
    points.SetNumberOfPoints(len(cell_data) * points_per_patch)
    point_view = vtk_to_numpy(points.GetData())

    data = vtk.vtkDoubleArray()
    data.SetNumberOfComponents(unknowns + 1)
    data.SetNumberOfTuples(len(cell_data) * values_per_patch)
    if description != "":
        data.SetName("Unknowns (" + description + ", subdomain)")
    else:
        data.SetName("Unknowns (..., subdomain)")
    data_view = vtk_to_numpy(data)

    relative_points = np.asarray(mapping, dtype=float)[
        : points_per_patch * dimensions
    ].reshape(points_per_patch, dimensions)

    for p, patch in enumerate(cell_data):
        first_point = p * points_per_patch
        patch_points = point_view[first_point : first_point + points_per_patch]
        patch_points[:, :dimensions] = np.asarray(patch.offset) + (
            relative_points * np.asarray(patch.size)
        )
        if dimensions == 2:
            patch_points[:, 2] = patch.size[0] * depth_scaling

        first_value = p * values_per_patch
        patch_values = data_view[first_value : first_value + values_per_patch]
        patch_values[:, :unknowns] = np.asarray(
            patch.values[: values_per_patch * unknowns], dtype=float
        ).reshape(values_per_patch, unknowns)
        patch_values[:, unknowns] = patch.subdomain_number
        if release_values:
            patch.values = None

        if show_progress:
            print_progress("Building grid", p + 1, len(cell_data))

    # Point indices of the corners of all cells of the first patch. The other
    # patches follow by shifting these indices.
    index = np.arange(points_per_patch).reshape((vertices_per_axis,) * dimensions)
    first_patch = np.stack(
        [
            index[tuple(slice(i, i + dofs_in_patch_per_axis) for i in corner)].ravel()
            for corner in itertools.product((0, 1), repeat=dimensions)
        ],
        axis=1,
    )

    number_of_cells = len(cell_data) * cells_per_patch
    connectivity = vtk.vtkIdTypeArray()
    connectivity.SetNumberOfValues(number_of_cells * corners_per_cell)
    connectivity_view = vtk_to_numpy(connectivity).reshape(
        len(cell_data), cells_per_patch, corners_per_cell
    )
    connectivity_view[:] = first_patch
    connectivity_view += (np.arange(len(cell_data)) * points_per_patch)[:, None, None]

    cell_offsets = vtk.vtkIdTypeArray()
    cell_offsets.SetNumberOfValues(number_of_cells + 1)
    vtk_to_numpy(cell_offsets)[:] = np.arange(number_of_cells + 1) * corners_per_cell

    cells = vtk.vtkCellArray()
    cells.SetData(cell_offsets, connectivity)

    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(points)
    grid.SetCells(cell_type, cells)

    if is_data_associated_to_cell:
        grid.GetCellData().SetScalars(data)
    else:
        grid.GetPointData().SetScalars(data)

    return grid


def prepare_2D_patches_unstructured_grid(
    cell_data,
    dof,
    unknowns,
    depth_scaling,
    description,
    is_data_associated_to_cell,
    mapping,
    show_progress=False,
    release_values=False,
):
    """!

    Prepare 2D patches in an unstructured grid for rendering

    ## Arguments:

    @param cell_data: list
      Patches with the file data.

    @param dof: int
      Number of degrees of freedom per axis, i.e. of cells or of vertices.

    @param unknowns: int
      Number of unknowns per degree of freedom.

    @param depth_scaling: float
      The z coordinate of a patch is its width times this factor.

    @param description: str
      Description of the unknowns, which becomes part of the array name.

    @param is_data_associated_to_cell: bool
      Whether the data is cell data or vertex data.

    @param mapping: list
      Relative coordinates of the vertices within a patch.

    @param show_progress: bool
      Print a progress bar.

    @param release_values: bool
      @see build_unstructured_grid()

    ## Returns:

    The vtk.vtkUnstructuredGrid.

    """
    return build_unstructured_grid(
        vtk.VTK_PIXEL,
        cell_data,
        2,
        dof if is_data_associated_to_cell else dof - 1,
        unknowns,
        depth_scaling,
        description,
        is_data_associated_to_cell,
        mapping,
        show_progress,
        release_values,
    )


def prepare_3D_patches_unstructured_grid(
    cell_data,
    dof,
    unknowns,
    description,
    is_data_associated_to_cell,
    mapping,
    show_progress=False,
    release_values=False,
):
    """!

    Prepare 3D patches in an unstructured grid for rendering

    ## Arguments:

    @param cell_data: list
      Patches with the file data.

    @param dof: int
      Number of degrees of freedom per axis, i.e. of cells or of vertices.

    @param unknowns: int
      Number of unknowns per degree of freedom.

    @param description: str
      Description of the unknowns, which becomes part of the array name.

    @param is_data_associated_to_cell: bool
      Whether the data is cell data or vertex data.

    @param mapping: list
      Relative coordinates of the vertices within a patch.

    @param show_progress: bool
      Print a progress bar.

    @param release_values: bool
      @see build_unstructured_grid()

    ## Returns:

    The vtk.vtkUnstructuredGrid.

    """
    return build_unstructured_grid(
        vtk.VTK_VOXEL,
        cell_data,
        3,
        dof if is_data_associated_to_cell else dof - 1,
        unknowns,
        0.0,
        description,
        is_data_associated_to_cell,
        mapping,
        show_progress,
        release_values,
    )


def group_unknown_names(names):
    """!

    Group the names of the unknowns into the arrays we write

    A name v[i] belongs to the vector v, all other names are scalars. Returns
    a list of (array name, list of indices of the unknowns), in the order in
    which the arrays first show up, e.g. ["p", "v[0]", "v[1]"] yields
    [("p", [0]), ("v", [1, 2])].

    """
    groups = {}
    for index, name in enumerate(names):
        match = re.fullmatch(r"(.+)\[\d+\]", name)
        groups.setdefault(match.group(1) if match else name, []).append(index)
    return list(groups.items())


def name_unknowns(
    grid, description, unknowns, is_data_associated_to_cell, split_unknowns
):
    """!

    Label the unknowns of a grid with their symbolic names

    If the description of the unknowns holds one name per unknown (@see
    unknown_names_from_description()), we name the components of the data
    array accordingly, plus the trailing subdomain component. Paraview then
    offers the names when you colour by the array. Otherwise, we leave the
    grid alone.

    split_unknowns: Boolean
      If set, we additionally add one array per variable, so filters such as
      Paraview's Calculator or Contour can address it by name. A scalar
      becomes an array with one component. The entries v[0], v[1], ... of a
      variable with multiplicity become one vector array v. As Paraview only
      treats arrays with three components as vectors, e.g. for glyphs, we
      pad a vector with two entries with a zero.

    """
    names = unknown_names_from_description(description, unknowns)
    if names is None:
        return

    field_data = (
        grid.GetCellData() if is_data_associated_to_cell else grid.GetPointData()
    )
    data = field_data.GetScalars()
    for index, name in enumerate(names):
        data.SetComponentName(index, name)
    data.SetComponentName(unknowns, "subdomain")

    if split_unknowns:
        for array_name, indices in group_unknown_names(names):
            array = vtk.vtkDoubleArray()
            array.SetName(array_name)
            array.SetNumberOfComponents(3 if len(indices) == 2 else len(indices))
            array.SetNumberOfTuples(data.GetNumberOfTuples())
            if len(indices) == 2:
                array.FillComponent(2, 0.0)
            for component, index in enumerate(indices):
                array.CopyComponent(component, data, index)
            field_data.AddArray(array)


class VTUUnstructuredGrid(Visualiser):
    """!
    The visualiser is first and foremost a persistency layer around
    datasets. It does not work on the command line.

    Use this class by feeding the patch meta file you want to render
    into render.py, which will call this class.

    Everything happens in either display() or display_single_file().
    Please see documentation of these functions for more info.
    """

    ## Compressors of the VTU files, mapped onto the writer routine which picks them
    COMPRESSORS = {
        "none": "SetCompressorTypeToNone",
        "lz4": "SetCompressorTypeToLZ4",
        "zlib": "SetCompressorTypeToZLib",
        "lzma": "SetCompressorTypeToLZMA",
    }

    ## Writes the fastest, see the documentation of the offline conversion
    DEFAULT_COMPRESSION = "none"

    def __init__(
        self,
        file_name,
        output_directory=".",
        strip_relative_paths=True,
        start=0,
        end=0,
        verbose=False,
        split_unknowns=False,
        compression=DEFAULT_COMPRESSION,
    ):
        """!

        @param split_unknowns: bool
          Write one additional array per (named) variable. @see name_unknowns()

        @param compression: str
          Compressor of the VTU files, a key of COMPRESSORS.

        """
        super(VTUUnstructuredGrid, self).__init__(file_name, start, end, verbose)
        self.split_unknowns = split_unknowns
        self.compression = compression
        self._tp = None
        self._grid = None
        self.output_directory = output_directory
        self.display_as_tree = False
        self._strip_relative_paths = strip_relative_paths

        # This is the standard header that we can put at the top of all pvd files. Don't overwrite it
        self.pvd_file = """<?xml version="1.0"?>
<VTKFile type="Collection" version="0.1"
         byte_order="LittleEndian"
         compressor="vtkZLibDataCompressor">
  <Collection>
"""

    def process_snapshot(self, snapshot, i):
        """
        Helper function to process a single snapshot.
        Calls parse_and_render_snapshot and returns the snapshot timestamp and filenames.
        """
        if self.verbose:
            print("==================================")
            print(f"Process snapshot {i}")
            print("==================================")
        written_filenames = self.parse_and_render_snapshot(snapshot, i)
        return snapshot.timestamp, written_filenames

    def display(self, max_workers=None):
        """
        Should be called only once.

        How does this work?

        - First, hand over to the superclass display() function.
          This reads the metadata file, which should be available
          as self._file_name. This will populate self.snapshots
          with a list of the Snapshots helper classes. This helper
          class just contains timestamp plus a list of all patch
          files to parse for this timestamp

        - Once the list of snapshots has been populated, we loop
          over each snapshot, calling parse_and_render_snapshot()

        For each unknown that we see on each cell/vertex, we
        produce an ordered list of VTUUnstructuredGrid files, and a PVD file
        to glue them together. We rewrite the PVD files after each snapshot
        (@ref write_pvd_files), so the output can be inspected while the
        conversion is still running.
        """

        super(VTUUnstructuredGrid, self).display()

        # This will be the file name that we output
        self._file_name = self._file_name.replace(".peano-patch-file", "")

        # Per-file progress bars (@see Visualiser.show_progress) only
        # produce clean output when this process is the only one parsing
        # files at any given time - true for max_workers==1 (render.py's
        # own default), but not once snapshots get farmed out to worker
        # processes below, where several processes would otherwise write
        # their own \r-updated line to the same shared terminal.
        self.show_progress = max_workers == 1

        start_time = time.time()
        # Filenames per snapshot index. Parallel workers finish in any order.
        results = {}
        total_snapshots = len(self.snapshots)
        any_relative_path_written = False

        def add_result(index, result):
            nonlocal any_relative_path_written
            results[index] = result
            filenames = {}
            for i in sorted(results):
                timestamp, written_filenames = results[i]
                for unknown_name, file_name in written_filenames.items():
                    filenames.setdefault(unknown_name, []).append(
                        (timestamp, file_name)
                    )
            any_relative_path_written = self.write_pvd_files(filenames)
            progress = (len(results) / total_snapshots) * 100
            print(
                f"Progress: {len(results)}/{total_snapshots} snapshots processed ({progress:.2f}%)"
            )

        try:
            if max_workers == 1:
                # A process pool with exactly one worker buys no parallelism,
                # and spinning one up at all touches Python's multiprocessing
                # machinery - including its resource-tracker helper process,
                # which is always forked regardless of start method (see the
                # comment on the ProcessPoolExecutor branch below). That is
                # reliably unsafe under pvpython, whose process already has
                # VTK/ParaView's C++ runtime initialised. So for the common,
                # default case of a single worker, just process every
                # snapshot directly in this process - no subprocess at all.
                workers_used = 1
                print("Processing snapshots sequentially (1 worker)")
                for i, snapshot in enumerate(self.snapshots):
                    add_result(i, self.process_snapshot(snapshot, i))
            else:
                # Explicitly use "spawn" rather than the platform default
                # ("fork" on Linux): render.py is frequently run through
                # pvpython, whose process already has VTK/ParaView's C++
                # runtime (and possibly MPI) fully initialised before this
                # script starts. Forking that process to create worker
                # processes inherits that half-initialised state and
                # reliably crashes the worker (BrokenProcessPool / heap
                # corruption). "spawn" starts genuinely fresh interpreters
                # instead. Note this does not protect against
                # multiprocessing's own resource-tracker helper process,
                # which is always forked regardless of context - real
                # (>1-worker) parallelism may therefore still be unsafe
                # under some pvpython builds; if so, run render.py through
                # plain python3 instead (with vtk installed from Peano's
                # requirements.txt), not through pvpython.
                with ProcessPoolExecutor(
                    max_workers=max_workers,
                    mp_context=multiprocessing.get_context("spawn"),
                ) as executor:
                    workers_used = executor._max_workers
                    print(
                        f"Processing snapshots in parallel using {workers_used} workers"
                    )
                    # Submit all snapshots to be processed in parallel
                    futures = {
                        executor.submit(self.process_snapshot, snapshot, i): i
                        for i, snapshot in enumerate(self.snapshots)
                    }
                    for future in as_completed(futures):
                        add_result(futures[future], future.result())

        except Exception as e:
            print("Got an exception: " + str(e))
            traceback.print_exc()
            print(
                f"Aborting: only {len(results)} of {total_snapshots} snapshots were "
                "rendered, and the .pvd file(s) only list these. Re-run once the "
                "underlying problem above is fixed."
            )
            return
        end_time = time.time()

        print(
            f"Completed in {end_time - start_time:.2f} seconds with {workers_used} workers"
        )
        print(f"Dumped {sum(len(v) for _, v in results.values())} datasets")

        if any_relative_path_written:
            print("""
WARNING: The conversion tool has processed a dataset stored in a different
directory. If the resulting .pvd file(s)
contains relative paths, you will have to copy it into the present working
directory before you load the outcome into ParaView. Otherwise, ParaView
will not be able to locate your actual data files.

Alternatively, you can rerun the postprocessing and eliminate relative
paths (see documentation/help of your conversion script).
""")

    def write_pvd_files(self, filenames):
        """!

        Write one PVD file per unknown, which glues its VTU files together

        We write into a temporary file first and then rename it, so a reader
        such as ParaView never sees a half-written PVD file.

        ## Arguments:

        @param filenames: dict
          Maps each unknown name onto a list of (timestamp, VTU file name),
          ordered by snapshot.

        ## Returns:

        True if a PVD file refers to a VTU file through a relative path.

        """
        any_relative_path_written = False
        for unknown_name, file_data in filenames.items():
            # Make a copy of self.pvd file
            pvd_file = self.pvd_file

            # Now we need to loop over all of the pairs of (timestamp, file_name)
            for timestamp, file_name in file_data:
                if self._strip_relative_paths:
                    file_name = file_name.split("/")[-1]
                elif "/" in file_name:
                    any_relative_path_written = True

                # Add the vtu filename to the pvd file.
                pvd_file += f"""
    <DataSet timestep=\"{timestamp}\" group=\"\" part=\"0\" file=\"{file_name}\" />
"""
            pvd_file += """
  </Collection>
</VTKFile>
"""
            pvd_file_name = (
                f"{self.output_directory}/{self._file_name}.{unknown_name}.pvd"
            )
            with open(pvd_file_name + ".tmp", "w") as meta_file:
                meta_file.write(pvd_file)
            os.replace(pvd_file_name + ".tmp", pvd_file_name)

        return any_relative_path_written

    def display_single_file(self):
        snapshot = super(VTUUnstructuredGrid, self).display_single_file()
        return self.parse_and_render_snapshot(snapshot)

    def write_vtu(self, unknown_name, grid_data, index=None):
        """!
        unknown_name should describe which unknown we are
        writing here.

        Add an index to be placed in the filename
        """
        if index is None:
            # We splice this number into the filename.
            # So as to avoid another if/else statement,
            # we make this the empty string if not
            # supplied any integer.
            index = ""
        else:
            index = f"-{index}"  # Add a dash in
        if self._file_name.endswith(".vtu"):
            # Strip the vtu off
            self._file_name = self._file_name[:-4]
        file_name = (
            f"{self.output_directory}/{self._file_name}.{unknown_name}{index}.vtu"
        )

        writer = vtk.vtkXMLUnstructuredGridWriter()
        # Raw appended data is faster to write and read, and smaller, than the
        # base64 encoded binary data within the XML elements
        writer.SetDataModeToAppended()
        writer.EncodeAppendedDataOff()
        getattr(writer, self.COMPRESSORS[self.compression])()
        writer.SetFileName(file_name)
        writer.SetInputData(grid_data)
        if self.show_progress:
            # VTK reports the fraction written so far while it compresses
            writer.AddObserver(
                "ProgressEvent",
                lambda caller, event: print_progress(
                    f"Writing {file_name}",
                    max(1, round(1000 * caller.GetProgress())),
                    1000,
                ),
            )
        writer.Write()
        del writer  # Explicitly destroy object to speed up things

        if self.verbose:
            print("Wrote file " + file_name)

        return file_name

    def parse_and_render_snapshot(self, snapshot, index=0):
        """!
        We want to call the method in superclass,
        and then process this data into VTUUnstructuredGrid.

        Returns the filenames that we wrote, for each
        unknown. We combine these into vtk at the end.
        """
        data_to_be_rendered = super(
            VTUUnstructuredGrid, self
        ).parse_and_render_snapshot(snapshot)

        written_filenames = {}

        # We drop each unknown's patches once they are in its grid, and the grid
        # once it is written, to keep the memory footprint low
        for unknown_name in list(data_to_be_rendered):
            unknown_data = data_to_be_rendered.pop(unknown_name)
            """
            Need to convert all of this data into 2d/3d patches
            """
            if unknown_data._cell_data != []:
                if unknown_data._dimensions == 2:
                    grid = prepare_2D_patches_unstructured_grid(
                        unknown_data._cell_data,
                        unknown_data._dof,
                        unknown_data._unknowns,
                        1.0 if self.display_as_tree else 0.0,
                        unknown_data._description,
                        unknown_data._is_data_associated_to_cell,
                        unknown_data._mapping,
                        self.show_progress,
                        release_values=True,
                    )
                else:
                    grid = prepare_3D_patches_unstructured_grid(
                        unknown_data._cell_data,
                        unknown_data._dof,
                        unknown_data._unknowns,
                        unknown_data._description,
                        unknown_data._is_data_associated_to_cell,
                        unknown_data._mapping,
                        self.show_progress,
                        release_values=True,
                    )
                unknown_data._cell_data = []
                name_unknowns(
                    grid,
                    unknown_data._description,
                    unknown_data._unknowns,
                    unknown_data._is_data_associated_to_cell,
                    self.split_unknowns,
                )
            else:
                assert False, "Found empty cell data"
                # Write this data to vtu, return the filename for later processing
            if grid is not None:
                written_filenames[unknown_name] = self.write_vtu(
                    unknown_name, grid, index
                )
                grid = None

        return written_filenames
