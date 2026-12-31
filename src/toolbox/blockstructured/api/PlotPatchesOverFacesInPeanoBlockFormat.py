# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from peano4.api.solversteps.ActionSet import ActionSet

import jinja2


class PlotPatchesOverFacesInPeanoBlockFormat(ActionSet):
  """!
  
  Plotter of face structure
  @todo have not been implemented yet

  """
  
  def __init__(self,
               filename,
               patch,
               dataset_name, 
               description, time_stamp_evaluation, 
               plot_cell_data=True, 
               metadata = "", 
               mapping = [], 
               guard="true", 
               additional_includes="", 
               precision=3,
               select_dofs = None,
               dataType="double"):
    """!

    Construct the block plotter

    ## Arguments:

    @param filename: str
      Name of the output files, without counter and extension.

    @param patch: peano4.api.datamodel.Patch
      Face data of shape (2*overlap, n) or (2*overlap, n, n). The plot covers
      the whole of it (see toolbox::blockstructured::plotFaceCellData()).

    @param dataset_name: str
      Name of the face data in the generated code and in the output.

    @param description: str
      Description of the unknowns within the output file.

    @param time_stamp_evaluation: str
      C++ expression which yields the time stamp of a snapshot.

    @param plot_cell_data: bool
      Plot the volumes (True) or the dual grid, with the volume centres as
      vertices (False).

    @param metadata: str
      Metadata which are added to the output file.

    @param mapping: list
      Has to be empty. The parameter mirrors the one of the cell plotter.

    @param guard: str
      C++ predicate which selects the faces to plot.

    @param additional_includes: str
      Further includes of the generated action set.

    @param precision: int
      Number of digits of the values within the output.

    @param select_dofs: list of int or None
      Indices of the unknowns to plot. None plots all of them.

    @param dataType: str
      C++ type of the face data.

    """
    super(PlotPatchesOverFacesInPeanoBlockFormat,self).__init__(descend_invocation_order=1,parallel=False)

    valid_datatypes = {"float", "double", "long double", "_Float16", "std::float16_t", "__bf16", "std::bfloat16_t"}

    if len(mapping) > 0:
      raise ValueError("The face patch plotter writes one patch per volume and does not support a mapping")
    if len(set(patch.dim[1:])) != 1:
      raise ValueError("Face patch of shape " + str(patch.dim) + " is not of the form (2*overlap, n, n)")
    volumes_along_normal, volumes_per_axis = patch.dim[0], patch.dim[1]
    if not plot_cell_data and min(volumes_along_normal, volumes_per_axis) < 2:
      raise ValueError("A vertex plot needs at least two values along each axis")

    self._plot_cell_data           = plot_cell_data
    
    self.d = {}
    self.d[ "FILENAME" ]           = filename
    self.d[ "GUARD_PREDICATE" ]    = guard
    
    self.additional_includes       = additional_includes

    self.d[ "VOLUMES_PER_AXIS" ]     = volumes_per_axis
    self.d[ "VOLUMES_ALONG_NORMAL" ] = volumes_along_normal
    self.d[ "NODES_PER_AXIS" ]       = 1 if plot_cell_data else 2

    if select_dofs==None:     
      self.d[ "PLOTTED_UNKNOWNS" ]         = str(patch.no_of_unknowns)
    else:
      self.d[ "PLOTTED_UNKNOWNS" ]         = str(len(select_dofs))
    self.d[ "UNKNOWNS" ]           = str(patch.no_of_unknowns)
    self.d[ "SELECT_DOFS" ]        = select_dofs
    
    self.d[ "NAME" ]               = dataset_name
    self.d[ "DESCRIPTION" ]        = description
    self.d[ "METADATA" ]           = metadata
    if dataType not in valid_datatypes:
      raise Exception("Chosen datatype " + dataType + " for plotting of patches is not a recognized choice.")

    self.d[ "PRECISION" ]        = precision
    self.d[ "DATATYPE"  ]        = dataType
    self.d[ "TIMESTAMP" ]        = time_stamp_evaluation


  __Template_Constructor = """
  _writer      = nullptr;
  _dataWriter  = nullptr;
  _treeNumber  = treeNumber;
  
  logDebug( "PlotGrid2PlotGridInPeanoBlockFormat1()", "created tree instance for " << treeNumber );
"""


  def get_constructor_body(self):
    return self.__Template_Constructor.format(**self.d)


  __Template_EndTraversal = """
  ::tarch::plotter::griddata::blockstructured::closeSnapshotWriter(_writer, _dataWriter);
"""

    
  def get_destructor_body(self):
    return ""


  def get_body_of_createGridControlEventsForNextTraversal(self):
    return "  return std::vector< peano4::grid::GridControlEvent >();\n" 


  def get_action_set_name(self):
    return __name__.replace(".py", "").replace(".", "_")


  def user_should_modify_template(self):
    return False


  __Template_TouchFaceFirstTime_CellPlot = """
  assertion( _writer!=nullptr );
  assertion( _dataWriter!=nullptr );

  ::toolbox::blockstructured::plotFaceCellData(
    *_writer, *_dataWriter,
    marker.x(), marker.h(), marker.getSelectedFaceNumber() % Dimensions,
    {{VOLUMES_PER_AXIS}}, {{VOLUMES_ALONG_NORMAL}}, {{UNKNOWNS}},
    fineGridFace{{NAME}}.value{% if SELECT_DOFS is not none %},
    std::array<int, {{SELECT_DOFS|length}}>{ {{SELECT_DOFS|join(", ")}} }{% endif %}
  );
"""


  __Template_TouchFaceFirstTime_VertexPlot = """
  assertion( _writer!=nullptr );
  assertion( _dataWriter!=nullptr );

  ::toolbox::blockstructured::plotFaceVertexData(
    *_writer, *_dataWriter,
    marker.x(), marker.h(), marker.getSelectedFaceNumber() % Dimensions,
    {{VOLUMES_PER_AXIS}}, {{VOLUMES_ALONG_NORMAL}}, {{UNKNOWNS}},
    fineGridFace{{NAME}}.value{% if SELECT_DOFS is not none %},
    std::array<int, {{SELECT_DOFS|length}}>{ {{SELECT_DOFS|join(", ")}} }{% endif %}
  );
"""

  __Template_BeginTraversal_Generic = """
  tarch::mpi::Lock lock( _semaphore );
  
  static int counter = -1;
  counter++;

  _writer = ::tarch::plotter::griddata::blockstructured::createSnapshotWriter<::tarch::plotter::griddata::blockstructured::PeanoTextPatchFileWriter>(
    Dimensions, "{{FILENAME}}", counter,
    ::tarch::plotter::griddata::blockstructured::PeanoTextPatchFileWriter::IndexFileMode::AppendNewData,
    {{TIMESTAMP}}
  );
"""



  __Template_BeginTraversal_CellPlot = __Template_BeginTraversal_Generic + """
  _dataWriter = _writer->createCellDataWriter( "{{NAME}}", {{NODES_PER_AXIS}}, {{PLOTTED_UNKNOWNS}}, "{{DESCRIPTION}}", "{{METADATA}}", nullptr );
  _dataWriter->setPrecision( {{PRECISION}} );
"""


  __Template_BeginTraversal_VertexPlot = __Template_BeginTraversal_Generic + """
  _dataWriter = _writer->createVertexDataWriter( "{{NAME}}", {{NODES_PER_AXIS}}, {{PLOTTED_UNKNOWNS}}, "{{DESCRIPTION}}", "{{METADATA}}", nullptr );
  _dataWriter->setPrecision( {{PRECISION}} );
"""


  def get_body_of_operation(self,operation_name):
    result = "\n"
    if operation_name==ActionSet.OPERATION_TOUCH_FACE_FIRST_TIME and self._plot_cell_data:
      result = jinja2.Template( self.__Template_TouchFaceFirstTime_CellPlot ).render(**self.d)
    if operation_name==ActionSet.OPERATION_TOUCH_FACE_FIRST_TIME and not self._plot_cell_data:
      result = jinja2.Template( self.__Template_TouchFaceFirstTime_VertexPlot ).render(**self.d)
    if operation_name==ActionSet.OPERATION_BEGIN_TRAVERSAL and self._plot_cell_data:
      result = jinja2.Template( self.__Template_BeginTraversal_CellPlot ).render(**self.d)             
    if operation_name==ActionSet.OPERATION_BEGIN_TRAVERSAL and not self._plot_cell_data:
      result = jinja2.Template( self.__Template_BeginTraversal_VertexPlot ).render(**self.d)             
    if operation_name==ActionSet.OPERATION_END_TRAVERSAL:
      result = jinja2.Template( self.__Template_EndTraversal ).render(**self.d)             
    return result


  def get_guard_of_operation(self,operation_name):
    if operation_name==ActionSet.OPERATION_TOUCH_FACE_FIRST_TIME:
      return self.d[ "GUARD_PREDICATE" ]
    return "true"


  def get_attributes(self):
    if self._plot_cell_data:
      return """
    static tarch::mpi::BooleanSemaphore                                              _semaphore;
      
    int                _treeNumber;

    tarch::plotter::griddata::blockstructured::PeanoTextPatchFileWriter*                  _writer;
    tarch::plotter::griddata::blockstructured::PeanoTextPatchFileWriter::CellDataWriter*  _dataWriter;
"""
    else:
      return """
    static tarch::mpi::BooleanSemaphore                                              _semaphore;
    
    int                _treeNumber;

    tarch::plotter::griddata::blockstructured::PeanoTextPatchFileWriter*                    _writer;
    tarch::plotter::griddata::blockstructured::PeanoTextPatchFileWriter::VertexDataWriter*  _dataWriter;
"""


  def get_includes(self):
    return """
#include "tarch/plotter/griddata/blockstructured/PeanoTextPatchFileWriter.h"
#include "tarch/plotter/griddata/blockstructured/SnapshotWriter.h"
#include "toolbox/blockstructured/Plot.h"
#include "tarch/multicore/Lock.h"
#include "tarch/multicore/BooleanSemaphore.h"
#include "tarch/mpi/Lock.h"
#include "tarch/mpi/BooleanSemaphore.h"
#include "peano4/utils/Loop.h"
#include "peano4/parallel/SpacetreeSet.h"
""" + self.additional_includes


  def get_static_initialisations(self,full_qualified_classname):
    return """
tarch::mpi::BooleanSemaphore  """ + full_qualified_classname + """::_semaphore;
"""
    
