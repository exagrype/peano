# This file is part of the ExaHyPE2 project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from .UpdateCell import UpdateCell

from exahype2.api.Solver import Solver


class UpdateCellWithDataMovement(UpdateCell):
    """!

    Variant of UpdateCell which copies the patch data into a temporary data
    structure around the kernel call, such as one with another memory layout

    """

    def __init__(self, solver: Solver, guard, temporary_cell_data_structure: str):
        """!

        @param solver: exahype2.api.Solver
          See UpdateCell.

        @param guard: str
          See UpdateCell.

        @param temporary_cell_data_structure: str
          C++ class which holds the copy of the patch data.

        """
        super().__init__(solver, guard)
        self.temporary_cell_data_structure = temporary_cell_data_structure

    def _code_to_invoke_kernel(self, kernel_in: str, kernel_out: str) -> str:
        return f"""{self._code_to_declare_strides()}
  {self._code_to_declare_patch_data(kernel_in, kernel_out)}
  {self.temporary_cell_data_structure} temporaryPatchData(patchData, inputStride, outputStride);
  {self._solver.compute_kernel_call}
  temporaryPatchData.copyBackAndDestroy();"""

    def get_action_set_name(self):
        return __name__.replace(".py", "").replace(".", "_")
