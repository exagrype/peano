# This file is part of the ExaHyPE2 project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from typing import Optional

from peano4.api.taskgraph.FusedLoopBody import FusedLoopBody


class FusedUpdateCell(FusedLoopBody):
    """!

    Update the patches of a set of cells with the fused task kernel

    Counterpart of @ref exahype2.api.fv.actionsets.UpdateCell and
    UpdateCellWithDataMovement, which call the single task kernel: It collects
    the patches of all tasks of the set in one exahype2::CellData object and
    calls the fused task kernel once for all of them.

    The user chooses both kernels (@ref exahype2.api.KernelVariants.KernelFusion). The single
    task kernel is called once per task of the set if the set holds one task
    only, or if the fused task kernel needs a device and the set has not been
    deployed to one.

    Each task contributes pointers to its two patches, i.e. the patches are not
    copied. This does not work if the solver has auxiliary variables, as these
    are assembled with the unknowns into temporary arrays.

    """

    def __init__(
        self,
        solver,
        fused_task_kernel_call: str,
        single_task_kernel_call: str,
        fused_task_kernel_needs_device: bool = False,
        fused_task_cell_data_structure: Optional[str] = None,
        single_task_cell_data_structure: Optional[str] = None,
    ):
        """!

        ## Arguments:

        @param solver: exahype2.api.Solver
          Has to have solver._patch and solver._patch_with_halo, and no
          auxiliary variables.

        @param fused_task_kernel_call: str
          C++ call of the fused task kernel. It gets `patchData`, or
          `temporaryPatchData` if fused_task_cell_data_structure is set.

        @param single_task_kernel_call: str
          Counterpart for the single task kernel, whose data holds one patch.

        @param fused_task_kernel_needs_device: bool
          The fused task kernel cannot run on the host.

        @param fused_task_cell_data_structure: str
          C++ class which the fused task kernel takes instead of
          exahype2::CellData, or None. It has to offer copyBackAndDestroy().

        @param single_task_cell_data_structure: str
          Counterpart for the single task kernel.

        """
        assert (
            not solver.auxiliary_variables
        ), f"Solver {solver.name}: fused cell updates do not support auxiliary variables"
        super().__init__()
        self._solver = solver
        self._fused_task_kernel_call = fused_task_kernel_call
        self._single_task_kernel_call = single_task_kernel_call
        self._fused_task_kernel_needs_device = fused_task_kernel_needs_device
        self._fused_task_cell_data_structure = fused_task_cell_data_structure
        self._single_task_cell_data_structure = single_task_cell_data_structure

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
        fused_task_kernel = self._code_to_call_kernel(
            self._fused_task_kernel_call, self._fused_task_cell_data_structure
        )
        single_task_kernel = self._code_to_call_kernel(
            self._single_task_kernel_call, self._single_task_cell_data_structure
        )
        condition = "arguments.size() > 1"
        if self._fused_task_kernel_needs_device:
            condition += " and targetDevice >= 0"
        return f"""
          const auto fillPatch = [](::exahype2::CellData<double,double>& patchData, int i, const FusedArgument& argument) {{
            patchData.QIn[i]        = argument.QIn;
            patchData.QOut[i]       = argument.QOut;
            patchData.cellCentre[i] = argument.cellCentre;
            patchData.cellSize[i]   = argument.cellSize;
            patchData.t[i]          = argument.t;
            patchData.dt[i]         = argument.dt;
          }};

          if ({condition}) {{
            ::exahype2::CellData<double,double> patchData(static_cast<int>(arguments.size()));
            for (int i=0; i<patchData.numberOfCells; i++) {{
              fillPatch(patchData, i, *arguments[i]);
            }}
{fused_task_kernel}
          }} else {{
            for (const FusedArgument* argument : arguments) {{
              ::exahype2::CellData<double,double> patchData(1);
              fillPatch(patchData, 0, *argument);
{single_task_kernel}
            }}
          }}
"""
