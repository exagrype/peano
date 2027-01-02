# This file is part of the ExaHyPE2 project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from typing import Optional

from peano4.api.taskgraph.FusedLoopBody import FusedLoopBody


class FusedUpdateCell(FusedLoopBody):
    """!

    Update the patches of a set of cells with one kernel call

    Counterpart of @ref exahype2.api.fv.actionsets.UpdateCell and
    UpdateCellWithDataMovement for fused tasks: It collects the patches of all
    tasks of the set in one exahype2::CellData object and calls the kernel once
    for all of them.

    Each task contributes pointers to its two patches, i.e. the patches are not
    copied. This does not work if the solver has auxiliary variables, as these
    are assembled with the unknowns into temporary arrays.

    """

    def __init__(
        self,
        solver,
        kernel_call: str,
        temporary_cell_data_structure: Optional[str] = None,
        device_guard: Optional[str] = None,
        host_kernel_call: str = "",
        host_temporary_cell_data_structure: Optional[str] = None,
    ):
        """!

        ## Arguments:

        @param solver: exahype2.api.Solver
          Has to have solver._patch and solver._patch_with_halo, and no
          auxiliary variables.

        @param kernel_call: str
          C++ call of the kernel. It gets `patchData`, or
          `temporaryPatchData` if temporary_cell_data_structure is set.

        @param temporary_cell_data_structure: str
          C++ class which the kernel takes instead of exahype2::CellData, or
          None. It has to offer copyBackAndDestroy().

        @param device_guard: str
          If set, kernel_call only runs if this C++ condition holds, and
          host_kernel_call otherwise.

        @param host_kernel_call: str
          Counterpart of kernel_call if device_guard does not hold.

        @param host_temporary_cell_data_structure: str
          Counterpart of temporary_cell_data_structure for host_kernel_call.

        """
        assert (
            not solver.auxiliary_variables
        ), f"Solver {solver.name}: fused cell updates do not support auxiliary variables"
        super().__init__()
        self._solver = solver
        self._kernel_call = kernel_call
        self._temporary_cell_data_structure = temporary_cell_data_structure
        self._device_guard = device_guard
        self._host_kernel_call = host_kernel_call
        self._host_temporary_cell_data_structure = host_temporary_cell_data_structure

    def get_argument_members(self):
        return """
      double* QIn;
      double* QOut;
      tarch::la::Vector<Dimensions,double> cellCentre;
      tarch::la::Vector<Dimensions,double> cellSize;
      double t;
      double dt;
"""

    def get_argument_initialisation(self):
        solver = self._solver
        instance = solver.get_name_of_global_instance()
        return f"""
      argument.QIn        = fineGridCell{solver._patch_with_halo.name}.value;
      argument.QOut       = fineGridCell{solver._patch.name}.value;
      argument.cellCentre = marker.x();
      argument.cellSize   = marker.h();
      argument.t          = repositories::{instance}.getMinTimeStamp();
      argument.dt         = repositories::{instance}.getMinTimeStepSize();
"""

    def _code_to_call_kernel(self, kernel_call, temporary_cell_data_structure):
        if temporary_cell_data_structure is None:
            return f"          {kernel_call}\n"
        solver = self._solver
        scheme = solver.numerical_scheme
        stride = solver.unknowns + solver.number_of_auxiliary_variables
        input_dofs = scheme.patch_size + 2 * scheme.halo_size
        return f"""
          constexpr int inputStride  = {stride} * (Dimensions==2 ? {input_dofs}*{input_dofs} : {input_dofs}*{input_dofs}*{input_dofs});
          constexpr int outputStride = {stride} * (Dimensions==2 ? {scheme.patch_size}*{scheme.patch_size} : {scheme.patch_size}*{scheme.patch_size}*{scheme.patch_size});
          {temporary_cell_data_structure} temporaryPatchData(patchData, inputStride, outputStride);
          {kernel_call}
          temporaryPatchData.copyBackAndDestroy();
"""

    def get_code(self):
        kernel = self._code_to_call_kernel(
            self._kernel_call, self._temporary_cell_data_structure
        )
        if self._device_guard is not None:
            host_kernel = self._code_to_call_kernel(
                self._host_kernel_call, self._host_temporary_cell_data_structure
            )
            kernel = f"""
          if ({self._device_guard}) {{
{kernel}
          }} else {{
{host_kernel}
          }}
"""
        return f"""
          ::exahype2::CellData<double,double> patchData(static_cast<int>(arguments.size()));
          for (int i=0; i<patchData.numberOfCells; i++) {{
            patchData.QIn[i]        = arguments[i]->QIn;
            patchData.QOut[i]       = arguments[i]->QOut;
            patchData.cellCentre[i] = arguments[i]->cellCentre;
            patchData.cellSize[i]   = arguments[i]->cellSize;
            patchData.t[i]          = arguments[i]->t;
            patchData.dt[i]         = arguments[i]->dt;
          }}
{kernel}
"""
