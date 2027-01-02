# This file is part of the ExaHyPE2 project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from .EvaluateRungeKuttaRightHandSide import EvaluateRungeKuttaRightHandSide


class EvaluateRungeKuttaRightHandSideWithDataMovement(EvaluateRungeKuttaRightHandSide):
    """!

    Variant of EvaluateRungeKuttaRightHandSide which copies the patch data into
    a temporary data structure around the kernel call, such as one on an
    accelerator or with another memory layout

    """

    def __init__(self, solver, stage, guard, temporary_cell_data_structure: str):
        """!

        @param solver: exahype2.api.Solver
          See EvaluateRungeKuttaRightHandSide.

        @param stage: int
          See EvaluateRungeKuttaRightHandSide.

        @param guard: str
          See EvaluateRungeKuttaRightHandSide.

        @param temporary_cell_data_structure: str
          C++ class which holds the copy of the patch data.

        """
        super().__init__(solver, stage, guard)
        self.temporary_cell_data_structure = temporary_cell_data_structure

    def _code_to_invoke_kernel(self, kernel_in: str) -> str:
        stride_per_dof = self._solver.unknowns + self._solver.number_of_auxiliary_variables
        input_dofs_per_axis = self._solver.numerical_scheme.patch_size + 2 * self._solver.numerical_scheme.halo_size
        output_dofs_per_axis = self._solver.numerical_scheme.patch_size
        return f"""#if Dimensions==2
  int inputStride = {stride_per_dof} * {input_dofs_per_axis} * {input_dofs_per_axis};
  int outputStride = {stride_per_dof} * {output_dofs_per_axis} * {output_dofs_per_axis};
  #else
  int inputStride = {stride_per_dof} * {input_dofs_per_axis} * {input_dofs_per_axis} * {input_dofs_per_axis};
  int outputStride = {stride_per_dof} * {output_dofs_per_axis} * {output_dofs_per_axis} * {output_dofs_per_axis};
  #endif
  {self._code_to_declare_patch_data(kernel_in)}
  {self.temporary_cell_data_structure} temporaryPatchData(patchData, inputStride, outputStride);
  {self._solver.single_task_kernel_call}
  temporaryPatchData.copyBackAndDestroy();"""

    def get_action_set_name(self):
        return __name__.replace(".py", "").replace(".", "_")
