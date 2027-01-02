# This file is part of the ExaHyPE2 project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from .UpdateCell import UpdateCell

from exahype2.api.Solver import Solver


class UpdateCellGPU(UpdateCell):
    """!

    Variant of UpdateCell for accelerators

    The patch data are staged on the device around the kernel call. If the
    task graph compiler keeps the data on the device, it sets
    persistent_gpu_data_enabled, and the data of skeleton cells are moved to
    device 0 instead.

    """

    def __init__(self, solver: Solver, guard):
        """!

        See UpdateCell.

        """
        super().__init__(solver, guard)
        self.persistent_gpu_data_enabled = False

    def _code_to_invoke_kernel(self, kernel_in: str, kernel_out: str) -> str:
        persistent_gpu_data_prefix = f"""if (QDeviceNumber != 0 && marker.hasBeenSkeletonCell() && marker.willBeSkeletonCell()){{
    // Reallocate on device 0
    fineGridCell{self._solver._patch.name}.reallocateOnDevice(0);
    QDeviceNumber = 0;
  }}
  if (QWithHaloDeviceNumber != 0 && marker.hasBeenSkeletonCell() && marker.willBeSkeletonCell()){{
    // Reallocate on device 0
    double* originalQWithHaloPointer = {kernel_in};
    fineGridCell{self._solver._patch_with_halo.name}.reallocateOnDevice(0);
    tarch::memory::MemoryManager::getInstance().copyData({kernel_in}, originalQWithHaloPointer, inputStride * sizeof(double), 0, QWithHaloDeviceNumber);
    QWithHaloDeviceNumber = 0;
  }}
  {self._code_to_declare_patch_data(kernel_in, kernel_out)}
  ::exahype2::CopyCellDataGPU temporaryPatchData(patchData, inputStride, outputStride, 0, 0);"""
        non_persistent_gpu_data_prefix = f"""{self._code_to_declare_patch_data(kernel_in, kernel_out)}
  ::exahype2::CopyCellDataGPU temporaryPatchData(patchData, inputStride, outputStride, 0, tarch::accelerator::Device::HostDevice);"""
        persistent_gpu_data_suffix = ""
        non_persistent_gpu_data_suffix = "temporaryPatchData.copyBackAndDestroy();"
        return f"""{self._code_to_declare_strides()}
  {persistent_gpu_data_prefix if self.persistent_gpu_data_enabled else non_persistent_gpu_data_prefix}
  {self._solver.compute_kernel_call}
  {persistent_gpu_data_suffix if self.persistent_gpu_data_enabled else non_persistent_gpu_data_suffix}"""

    def get_action_set_name(self):
        return __name__.replace(".py", "").replace(".", "_")
