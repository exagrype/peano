# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from peano4.api.solversteps.ActionSet import ActionSet

from .PatchKernels import PatchKernel


class ProjectPatchOntoFaces(ActionSet):
  """!

  This class assumes that you have NxNxN patch within your block. It also
  assumes that you have an 2MxNxN patch on your faces. M<N. The code interprets
  these face-associated data as overlap with the patch, hooks into
  touchCellLastTime, and projects the cell's patch data onto the overlap
  (simple copy).

  The copy is done by a generated kernel
  (@ref api.PatchKernels.PatchKernel "toolbox.blockstructured.api.PatchKernels").


  # Attributes

  patch: peano4.api.datamodel.Patch
    This is the input data structure, i.e. the patch from which we extract
    the boundary data.

  patch_overlap: peano4.api.datamodel.Patch.
    Consult remark above about how the dimensions of this overlap patch have
    to match.

  """


  def __init__(self,patch,patch_overlap,guard,additional_includes, add_assertions = True):
    """!

    ## Arguments:

    @param patch: peano4.api.datamodel.Patch
      Cell data which is projected.

    @param patch_overlap: peano4.api.datamodel.Patch
      Face data into which it is projected.

    @param guard: str
      C++ boolean expression, evaluated per cell.

    @param additional_includes: str
      Further includes of the generated code, such as a solver's own ones.

    @param add_assertions: bool
      Whether debug builds check the projected values for NaNs.

    """
    super(ProjectPatchOntoFaces,self).__init__(descend_invocation_order=1,parallel=False)
    self.d = {}
    if patch_overlap.dim[0] % 2 != 0:
      print( "Error: Patch associated to face has to have even number of cells. Otherwise, it is not a symmetric overlap." )
      assert( patch_overlap.dim[0] % 2 == 0 )
    if patch.dim[0] != patch.dim[1]:
      print( "Error: Can only handle square patches." )
      assert( patch.dim[0] == patch.dim[1] )
    if patch_overlap.dim[1] != patch.dim[0]:
      print( "Error: Patch of overlap and patch of cell have to match" )
      assert( patch_overlap.dim[1] == patch.dim[0] )

    assert isinstance(patch.no_of_unknowns,int)
    assert isinstance(patch.dim[0],int)
    assert isinstance(patch_overlap.dim[0],int)

    self.kernel = PatchKernel(PatchKernel.PROJECT, patch.no_of_unknowns, patch.dim[0], int(patch_overlap.dim[0]/2))

    self.d[ "UNKNOWNS" ]           = str(patch.no_of_unknowns)
    self.d[ "DOFS_PER_AXIS" ]      = str(patch.dim[0])
    self.d[ "OVERLAP" ]            = str(int(patch_overlap.dim[0]/2))
    self.d[ "FACES_ACCESSOR" ]     = "fineGridFaces"  + patch_overlap.name
    self.d[ "CELL_ACCESSOR" ]      = "fineGridCell" + patch.name
    self.d[ "GUARD" ]              = guard
    self.d[ "KERNEL_2D" ]          = self.kernel.call_name(2)
    self.d[ "KERNEL_3D" ]          = self.kernel.call_name(3)
    if add_assertions:
      self.d[ "ASSERTION_PREFIX" ] = "false"
    else:
      self.d[ "ASSERTION_PREFIX" ] = "true"

    self.additional_includes = additional_includes
    self.persistent_gpu_data_enabled = False


  @property
  def guard(self):
      return self.d[ "GUARD" ]

  @guard.setter
  def guard(self,value):
    self.d[ "GUARD" ]              = value

  def construct_kernels(self, output):
    self.kernel.accelerator = self.persistent_gpu_data_enabled
    PatchKernel.register(output, self.kernel)


  def get_constructor_body(self):
    return ""


  def get_destructor_body(self):
    return ""


  def get_body_of_createGridControlEventsForNextTraversal(self):
    return "  return std::vector< peano4::grid::GridControlEvent >();\n"


  def get_action_set_name(self):
    return __name__.replace(".py", "").replace(".", "_")


  def user_should_modify_template(self):
    return False


  __Template_TouchCellLastTime_Preamble = """
    logTraceIn( "touchCellLastTime(...)---ProjectPatchOntoFaces" );
    #if PeanoDebug>0
    dfor(patchCell,{DOFS_PER_AXIS}) {{
      const int serialised = peano4::utils::dLinearised(patchCell,{DOFS_PER_AXIS});
      for (int j=0; j<{UNKNOWNS}; j++) {{
        assertion3(
          {ASSERTION_PREFIX} or {CELL_ACCESSOR}.value[serialised*{UNKNOWNS}+j]=={CELL_ACCESSOR}.value[serialised*{UNKNOWNS}+j],
          patchCell, j, marker.toString()
        );
      }}
    }}
    #endif
"""

  __Template_TouchCellLastTime_Core_persistent_data = """
    #if Dimensions==2
    constexpr int faceSize = {DOFS_PER_AXIS} * {OVERLAP} * {UNKNOWNS} * 2;
    #else
    constexpr int faceSize = {DOFS_PER_AXIS} * {DOFS_PER_AXIS} * {OVERLAP} * {UNKNOWNS} * 2;
    #endif
    if (QDeviceNumber >= 0) {{
      // The patch is on the device, the faces are on the host
      tarch::memory::MemoryManager& memoryManager = tarch::memory::MemoryManager::getInstance();
      double* faces = memoryManager.allocate<double>(2 * Dimensions * faceSize, QDeviceNumber);
      for (int i = 0; i < 2 * Dimensions; i++) {{
        memoryManager.copyData(faces + i * faceSize, {FACES_ACCESSOR}(i).value, sizeof(double) * faceSize, QDeviceNumber, -1);
      }}
      #if Dimensions==2
      {KERNEL_2D}(QDeviceNumber, {CELL_ACCESSOR}.value, faces, faces + faceSize, faces + 2 * faceSize, faces + 3 * faceSize);
      #else
      {KERNEL_3D}(QDeviceNumber, {CELL_ACCESSOR}.value, faces, faces + faceSize, faces + 2 * faceSize, faces + 3 * faceSize, faces + 4 * faceSize, faces + 5 * faceSize);
      #endif
      for (int i = 0; i < 2 * Dimensions; i++) {{
        memoryManager.copyData({FACES_ACCESSOR}(i).value, faces + i * faceSize, sizeof(double) * faceSize, -1, QDeviceNumber);
      }}
      memoryManager.free(faces, QDeviceNumber);
    }} else
"""

  __Template_TouchCellLastTime_Core = """
    {{
      #if Dimensions==2
      {KERNEL_2D}({CELL_ACCESSOR}.value, {FACES_ACCESSOR}(0).value, {FACES_ACCESSOR}(1).value, {FACES_ACCESSOR}(2).value, {FACES_ACCESSOR}(3).value);
      #else
      {KERNEL_3D}({CELL_ACCESSOR}.value, {FACES_ACCESSOR}(0).value, {FACES_ACCESSOR}(1).value, {FACES_ACCESSOR}(2).value, {FACES_ACCESSOR}(3).value, {FACES_ACCESSOR}(4).value, {FACES_ACCESSOR}(5).value);
      #endif
    }}
"""


  __Template_TouchCellLastTime_Epilogue = """
    logTraceOut( "touchCellLastTime(...)---ProjectPatchOntoFaces" );
"""


  def get_body_of_operation(self,operation_name):
    result = "\n"
    if operation_name==ActionSet.OPERATION_TOUCH_CELL_LAST_TIME:
      result  = self.__Template_TouchCellLastTime_Preamble.format(**self.d)
      if self.persistent_gpu_data_enabled:
        result += self.__Template_TouchCellLastTime_Core_persistent_data.format(**self.d)
      result += self.__Template_TouchCellLastTime_Core.format(**self.d)
      result += self.__Template_TouchCellLastTime_Epilogue.format(**self.d)
    return result


  def get_guard_of_operation(self,operation_name):
    if operation_name==ActionSet.OPERATION_TOUCH_CELL_LAST_TIME:
      return self.d[ "GUARD" ]
    return "true"


  def get_attributes(self):
    return ""


  def get_includes(self):
    return f"""
#include "peano4/utils/Loop.h"
#include "tarch/memory/MemoryManager.h"
#include "{self.kernel.header}"
""" + self.additional_includes
