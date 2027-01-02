# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from peano4.api.FusionImplementation import create_orchestration_expression
import os
import peano4.api.output.Jinja2TemplatedHeaderImplementationFilePair

class DefaultSequence(object):
  """
    The default sequence sketches what Peano does if there's no main. You can 
    alter it. The project holds an instance of this object through its main 
    attribute. So it holds an instance of this class. As a consequence, you can
    either change this object's attributes or you can replace this object if
    the object of you choice.

    Most people who wanna redefine the main create a subclass of DefaultSequence
    and overwrite _get_header_file_template() and _get_implementation_file_template().
    Some also redefine the default overwrite policy by changing the attribute
    overwrite.
  """
  def __init__(self,project):
    self.project   = project
    self.overwrite = False
    self.d         = {}
    self.is_extended = False

  def _get_header_file_template(self):
    templatefile_prefix = os.path.realpath(__file__).replace( ".pyc", "" ).replace( ".py", "" )
    return templatefile_prefix+".template.h"

  def _get_implementation_file_template(self):
    templatefile_prefix = os.path.realpath(__file__).replace( ".pyc", "" ).replace( ".py", "" )
    return templatefile_prefix+".template.cpp"

  def construct_output(self,output,main_name):
    """
      Pass in a version of output

      main_name Is the name of you main file. By default, this might be
         Main.cpp, but you might want to have different main files for
         different experiments. Please do not give the file an extension.
    """
    output.makefile.add_h_file( main_name + ".h", generated=True )
    output.makefile.add_cpp_file( main_name + ".cpp", generated=True )

    header_file_template = self._get_header_file_template()
    cpp_file_template = self._get_implementation_file_template()
    self.d[ "MAIN_NAME" ] = main_name
    self.d[ "HEADER_FILE_TEMPLATE" ] = os.path.basename(header_file_template)
    self.d[ "CPP_FILE_TEMPLATE" ] = os.path.basename(cpp_file_template)
    self.d[ "PROJECT_NAME" ] = self.project.project_name
    fusion_implementation = self.project.fusion_implementation
    max_number_of_held_back_tasks = self.project.max_number_of_held_back_tasks
    self.d[ "MULTICORE_ORCHESTRATION" ] = ""
    if fusion_implementation is not None or max_number_of_held_back_tasks is not None:
      self.d[ "MULTICORE_ORCHESTRATION" ] = create_orchestration_expression(fusion_implementation, max_number_of_held_back_tasks)
    self.d[ "SUBNAMESPACE" ] = ""
    if self.project._subdirectory:
      self.d[ "SUBNAMESPACE" ] = self.project._subdirectory + "::"
    self.d[ "SUBDIRECTORY" ] = self.project.subdirectory
    self.d[ "SUBDIRECTORIES" ] = []
    if self.project.subdirectories:
      for subdirectory in self.project.subdirectories:
          self.d[ "SUBDIRECTORIES" ].append(subdirectory)
    
    generated_files = peano4.api.output.Jinja2TemplatedHeaderImplementationFilePair(
      header_file_template,
      cpp_file_template,
      main_name,
      self.project.rootnamespace,
      "./",
      self.d,
      self.overwrite)
    output.add(generated_files)

  def merge(self, main):
    """
      Make subproject's data a part of the project
      (will be extended)
    """

    self.is_extended = True