# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from peano4.api.solversteps.ActionSet import ActionSet

from .PatchKernels import PatchKernel


class ReconstructPatchWithHalo(ActionSet):
  """!

  Reconstruct a cell patch together with its halo into a separate,
  already-declared reconstructed_patch cell submodel.

  This class assumes that you have an NxNxN patch within your block. It also
  assumes that you have a 2MxNxN patch on your faces, M<N. The code
  interprets these face-associated data as overlap with the patch, hooks
  into touchCellFirstTime, and gathers the cell patch and its face-associated
  overlaps into reconstructed_patch - a real, separately-declared cell
  submodel of shape (N+2M)x(N+2M)x(N+2M)
  (@ref api.ProjectPatchOntoFaces.ProjectPatchOntoFaces "ProjectPatchOntoFaces" is the
  counterpart that fills the face-associated overlap patches in the first
  place).

  reconstructed_patch is not a scratch array this class allocates and frees
  itself - it is a proper Peano-managed cell submodel handed in directly by
  the caller (declared on the surrounding Task/Step the same way patch and
  patch_overlap are), so this class never has to choose where or how to
  allocate memory for it: it simply writes into reconstructed_patch's own
  accessor.

  The copy is done by a generated kernel
  (@ref api.PatchKernels.PatchKernel "toolbox.blockstructured.api.PatchKernels").

  @ref api.ReconstructPatchAndApplyFunctor.ReconstructPatchAndApplyFunctor "ReconstructPatchAndApplyFunctor" extends
  this with a functor which is invoked once the reconstruction is done.

  """

  def __init__(self,
               patch,
               patch_overlap,
               reconstructed_patch,
               guard="true",
               add_assertions_to_halo_exchange = True,
               additional_includes = ""
               ):
    """!

  ## Arguments:

  @param patch: peano4.api.datamodel.Patch
    Patch which is to be used.

  @param patch_overlap: peano4.api.datamodel.Patch
    Consult remark above about how the dimensions of this overlap
    patch have to match.

  @param reconstructed_patch: peano4.api.datamodel.Patch
    Where to write the reconstructed patch-plus-halo to - has to already be
    declared (use_cell()) on the surrounding Task/Step, just like patch and
    patch_overlap, and its dimensions have to be patch's plus twice
    patch_overlap's overlap width, per axis.

  @param guard: str
    C++ boolean expression, evaluated per cell.

  @param add_assertions_to_halo_exchange: bool
    Whether debug builds check the halo for NaNs, too.

  @param additional_includes: str
    Further includes this action set's generated code needs - e.g. a
    solver's own default and user includes.

  ## Data validation

  I use quite a lot of validitiy checks for the copied data via comparison to its self. This
  way, I can at least spot nans. I use the dictionary entries ASSERTION_WITH_X_ARGUMENTS to
  realise this, and they are, by default, set to Peano's assertion macros. You can redefine
  them.

    """
    super(ReconstructPatchWithHalo,self).__init__(descend_invocation_order=1,parallel=False)

    if patch_overlap.dim[0] % 2 != 0:
      print( "Error: Patch associated to face has to have even number of cells. Otherwise, it is not a symmetric overlap." )
      assert( patch_overlap.dim[0] % 2 == 0 )
    if patch.dim[0] != patch.dim[1]:
      print( "Error: Can only handle square patches." )
      assert( patch.dim[0] == patch.dim[1] )
    if patch_overlap.dim[1] != patch.dim[0]:
      print( "Error: Patch of overlap and patch of cell have to match" )
      assert( patch_overlap.dim[1] == patch.dim[0] )
    if reconstructed_patch.dim[0] != patch.dim[0] + patch_overlap.dim[0]:
      print( "Error: reconstructed_patch has to be patch's plus patch_overlap's full width per axis." )
      assert( reconstructed_patch.dim[0] == patch.dim[0] + patch_overlap.dim[0] )

    self.guard          = guard
    self.no_of_unknowns = int(patch.no_of_unknowns)
    self.dofs_per_axis  = int(patch.dim[0])
    self.total_overlap  = int(patch_overlap.dim[0])
    self.overlap_name   = patch_overlap.name
    self.patch_name     = patch.name
    self.reconstructed_patch_name = reconstructed_patch.name
    self.kernel         = PatchKernel(PatchKernel.RECONSTRUCT, self.no_of_unknowns, self.dofs_per_axis, int(self.total_overlap/2))

    self.add_assertions_to_halo_exchange = add_assertions_to_halo_exchange
    self.additional_includes = additional_includes
    self.persistent_gpu_data_enabled = False


  def _add_action_set_entries_to_dictionary(self,d):
    """!

    Befill dictionary

    If you inherit from this class and specialise this routine, you can add
    more entries to the dictionary. This is important if you change the
    actual compute kernels (templates) and use futher unknowns in there. If
    you specialise the function, i.e. overwrite it in a subclass, please
    ensure that you use the superclass still.

    """
    d[ "GUARD" ]              = self.guard

    assert isinstance(self.no_of_unknowns,int)
    assert isinstance(self.dofs_per_axis,int)
    assert isinstance(self.total_overlap,int)

    d[ "UNKNOWNS" ]           = str(self.no_of_unknowns)
    d[ "DOFS_PER_AXIS" ]      = str(self.dofs_per_axis)
    d[ "OVERLAP" ]            = str(int(self.total_overlap/2))
    d[ "NUMBER_OF_DOUBLE_VALUES_IN_ORIGINAL_PATCH_2D" ]      = str(self.no_of_unknowns * self.dofs_per_axis * self.dofs_per_axis)
    d[ "NUMBER_OF_DOUBLE_VALUES_IN_ORIGINAL_PATCH_3D" ]      = str(self.no_of_unknowns * self.dofs_per_axis * self.dofs_per_axis * self.dofs_per_axis)
    d[ "NUMBER_OF_DOUBLE_VALUES_IN_RECONSTRUCTED_PATCH_2D" ] = str(self.no_of_unknowns * (self.total_overlap + self.dofs_per_axis) * (self.total_overlap + self.dofs_per_axis))
    d[ "NUMBER_OF_DOUBLE_VALUES_IN_RECONSTRUCTED_PATCH_3D" ] = str(self.no_of_unknowns * (self.total_overlap + self.dofs_per_axis) * (self.total_overlap + self.dofs_per_axis) * (self.total_overlap + self.dofs_per_axis))
    d[ "FACES_ACCESSOR" ]     = "fineGridFaces"  + self.overlap_name
    d[ "CELL_ACCESSOR" ]      = "fineGridCell" + self.patch_name
    d[ "KERNEL_2D" ]          = self.kernel.call_name(2)
    d[ "KERNEL_3D" ]          = self.kernel.call_name(3)
    d[ "RECONSTRUCTED_PATCH_ACCESSOR" ] = "fineGridCell" + self.reconstructed_patch_name

    d[ "ASSERTION_WITH_1_ARGUMENTS" ] = "assertion1"
    d[ "ASSERTION_WITH_2_ARGUMENTS" ] = "assertion2"
    d[ "ASSERTION_WITH_3_ARGUMENTS" ] = "assertion3"
    d[ "ASSERTION_WITH_4_ARGUMENTS" ] = "assertion4"
    d[ "ASSERTION_WITH_5_ARGUMENTS" ] = "assertion5"
    d[ "ASSERTION_WITH_6_ARGUMENTS" ] = "assertion6"
    d[ "ASSERTION_WITH_7_ARGUMENTS" ] = "assertion7"

    if self.add_assertions_to_halo_exchange:
      d[ "ASSERTION_PREFIX_FOR_HALO" ] = "false"
    else:
      d[ "ASSERTION_PREFIX_FOR_HALO" ] = "true"


  def construct_kernels(self, output):
    self.kernel.accelerator = self.persistent_gpu_data_enabled
    PatchKernel.register(output, self.kernel)


  def get_constructor_body(self):
    return ""


  def get_action_set_name(self):
    return __name__.replace(".py", "").replace(".", "_")


  def user_should_modify_template(self):
    return False


  _Template_TouchCellFirstTime_Preamble = """
    logTraceInWith1Argument( "touchCellFirstTime(...)", marker.toString() );

    double* oldQWithHalo = {RECONSTRUCTED_PATCH_ACCESSOR}.value;
"""


  _Template_TouchCellFirstTime_Reconstruct_persistent_data = """
    #if Dimensions==2
    constexpr int faceSize = {DOFS_PER_AXIS} * {OVERLAP} * {UNKNOWNS} * 2;
    #else
    constexpr int faceSize = {DOFS_PER_AXIS} * {DOFS_PER_AXIS} * {OVERLAP} * {UNKNOWNS} * 2;
    #endif
    if (QWithHaloDeviceNumber >= 0) {{
      // The patch is on the device, the faces are on the host
      assertion2( QDeviceNumber==QWithHaloDeviceNumber, QDeviceNumber, QWithHaloDeviceNumber );
      tarch::memory::MemoryManager& memoryManager = tarch::memory::MemoryManager::getInstance();
      double* faces = memoryManager.allocate<double>(2 * Dimensions * faceSize, QWithHaloDeviceNumber);
      for (int i = 0; i < 2 * Dimensions; i++) {{
        memoryManager.copyData(faces + i * faceSize, {FACES_ACCESSOR}(i).value, sizeof(double) * faceSize, QWithHaloDeviceNumber, -1);
      }}
      #if Dimensions==2
      {KERNEL_2D}(QWithHaloDeviceNumber, oldQWithHalo, {CELL_ACCESSOR}.value, faces, faces + faceSize, faces + 2 * faceSize, faces + 3 * faceSize);
      #else
      {KERNEL_3D}(QWithHaloDeviceNumber, oldQWithHalo, {CELL_ACCESSOR}.value, faces, faces + faceSize, faces + 2 * faceSize, faces + 3 * faceSize, faces + 4 * faceSize, faces + 5 * faceSize);
      #endif
      memoryManager.free(faces, QWithHaloDeviceNumber);
    }} else
"""


  _Template_TouchCellFirstTime_Reconstruct = """
    {{
      #if Dimensions==2
      {KERNEL_2D}(oldQWithHalo, {CELL_ACCESSOR}.value, {FACES_ACCESSOR}(0).value, {FACES_ACCESSOR}(1).value, {FACES_ACCESSOR}(2).value, {FACES_ACCESSOR}(3).value);
      #else
      {KERNEL_3D}(oldQWithHalo, {CELL_ACCESSOR}.value, {FACES_ACCESSOR}(0).value, {FACES_ACCESSOR}(1).value, {FACES_ACCESSOR}(2).value, {FACES_ACCESSOR}(3).value, {FACES_ACCESSOR}(4).value, {FACES_ACCESSOR}(5).value);
      #endif
    }}
"""


  ## Check the volumes of the reconstructed patch which the kernel has
  ## written: the interior and, if requested, the halo behind the faces. The
  ## halo's edges and corners are not defined.
  _Template_TouchCellFirstTime_Validate = """
    #if PeanoDebug>0
    dfor(volume,{DOFS_PER_AXIS} + 2*{OVERLAP}) {{
      int haloAxes = 0;
      for (int d=0; d<Dimensions; d++) {{
        if (volume(d)<{OVERLAP} or volume(d)>={OVERLAP}+{DOFS_PER_AXIS}) haloAxes++;
      }}
      if (haloAxes==0 or (haloAxes==1 and not {ASSERTION_PREFIX_FOR_HALO})) {{
        const int serialised = peano4::utils::dLinearised(volume,{DOFS_PER_AXIS} + 2*{OVERLAP});
        // The patch might be on a device
        if ({HOST_GUARD}) {{
          for (int j=0; j<{UNKNOWNS}; j++) {{
            {ASSERTION_WITH_3_ARGUMENTS}(
              oldQWithHalo[serialised*{UNKNOWNS}+j]==oldQWithHalo[serialised*{UNKNOWNS}+j],
              volume, j, marker.toString()
            );
          }}
        }}
      }}
    }}
    #endif
"""


  _Template_TouchCellFirstTime_Epilogue = """
    logTraceOut( "touchCellFirstTime(...)" );
"""


  def _reconstruction_code(self, d):
    """!

    Code which declares oldQWithHalo and fills it through the kernel

    """
    d[ "HOST_GUARD" ] = "QWithHaloDeviceNumber < 0" if self.persistent_gpu_data_enabled else "true"
    result = self._Template_TouchCellFirstTime_Preamble.format(**d)
    if self.persistent_gpu_data_enabled:
      result += self._Template_TouchCellFirstTime_Reconstruct_persistent_data.format(**d)
    result += self._Template_TouchCellFirstTime_Reconstruct.format(**d)
    result += self._Template_TouchCellFirstTime_Validate.format(**d)
    return result


  def get_body_of_operation(self,operation_name):
    result = "\n"
    if operation_name==ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME:
      d = {}
      self._add_action_set_entries_to_dictionary(d)
      result  = self._reconstruction_code(d)
      result += self._Template_TouchCellFirstTime_Epilogue.format(**d)
    return result


  def get_guard_of_operation(self,operation_name):
    if operation_name==ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME:
      return self.guard
    return "true"


  def get_attributes(self):
    return ""


  def get_includes(self):
    return f"""
#include <functional>
#include "peano4/utils/Loop.h"
#include "tarch/memory/MemoryManager.h"
#include "tarch/multicore/Core.h"
#include "{self.kernel.header}"
""" + self.additional_includes
