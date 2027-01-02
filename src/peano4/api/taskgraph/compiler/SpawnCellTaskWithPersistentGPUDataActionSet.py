# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from peano4.api.solversteps.ActionSet import ActionSet

from .CreateTask import code_to_create_task
from .TaskType import task_type_of_spawned_task


class SpawnCellTaskWithPersistentGPUDataActionSet(ActionSet):
    """!

    Producer-side wrapper around an action set, which spawns touchCellFirstTime() and touchCellLastTime() as tasks

    It differs from the non GPU variant in one major way: it loads the device numbers of the cell data (Q and QWithHalo) 
    from the cell's task labels, and writes them back after the task has terminated. Any action set that can be wrapped
    by this can access the device numbers via the QDeviceNumber and QWithHaloDeviceNumber variables that are inserted before
    the task launch. They must also set QDeviceNumber and QWithHaloDeviceNumber to the updated device status at the end of
    the action set, as this wrapper will use them to update the labels.

    """

    def __init__(
        self,
        action_set: ActionSet,
        task_labels_name: str,
        first_task_attribute_name: str,
        last_task_attribute_name: str,
        children_tasks_attribute_name: str,
        previous_first_task_attribute_name: str,
        previous_last_task_attribute_name: str,
        q_device_name: str,
        q_with_halo_device_name: str,
        face_enumerators: list = [],
        vertex_enumerators: list = [],
    ):
        """!

        @param action_set: peano4.api.solversteps.ActionSet
          The wrapped action set.

        @param task_labels_name: str
          Name of the DaStGen2 cell data type holding the task labels. The
          generated observer passes it into the event as fineGridCell<name>
          and coarseGridCell<name>.

        @param first_task_attribute_name: str
          Name of the attribute within the task labels which holds the number
          of the task spawned by touchCellFirstTime().

        @param last_task_attribute_name: str
          Name of the attribute which holds the number of the task spawned by
          touchCellLastTime().

        @param children_tasks_attribute_name: str
          Name of the integer array attribute of size 3^d. Each child holds
          its last task number in the entry which belongs to its position
          within its parent.

        @param previous_first_task_attribute_name: str or None
          Name of the attribute holding the first task number of the previous
          action set of the same producer. The first task depends on this
          task. If None, there is no such dependency.

        @param previous_last_task_attribute_name: str or None
          Counterpart of previous_first_task_attribute_name for the last tasks.

        @param face_enumerators: [str]
          Names of the face enumerators, e.g. fineGridFacesQ, which the task
          captures as peano4::datamanagement::FaceHeapDataEnumerator.

        @param vertex_enumerators: [str]
          Names of the vertex enumerators, e.g. fineGridVerticesQ, which the
          task captures as peano4::datamanagement::VertexHeapDataEnumerator.

        """
        super().__init__(
            descend_invocation_order=action_set.descend_invocation_order,
            parallel=action_set.parallel,
        )
        self.action_set = action_set
        self._task_labels_name = task_labels_name
        self._first_task_attribute_name = first_task_attribute_name
        self._last_task_attribute_name = last_task_attribute_name
        self._children_tasks_attribute_name = children_tasks_attribute_name
        self._previous_first_task_attribute_name = previous_first_task_attribute_name
        self._previous_last_task_attribute_name = previous_last_task_attribute_name
        self._face_enumerators = list(face_enumerators)
        self._vertex_enumerators = list(vertex_enumerators)
        self._q_device_name = q_device_name
        self._q_with_halo_device_name = q_with_halo_device_name
        # The action set of a CellTask delegates to its loop bodies
        for source in getattr(self.action_set, "loop_bodies", [self.action_set]):
            if hasattr(source, "persistent_gpu_data_enabled"):
                source.persistent_gpu_data_enabled = True
        
    def has_body_of(self, operation_name) -> bool:
        return self.action_set.get_body_of_operation(operation_name).strip() != ""

    def _lambda_captures(self) -> str:
        """!

        Capture list of the spawned task's lambda: Everything by value, and
        the vertex and face enumerators as copies of their data under the
        same name.

        """
        captures = ["="]
        captures += [
            f"{name} = peano4::datamanagement::FaceHeapDataEnumerator({name})"
            for name in self._face_enumerators
        ]
        captures += [
            f"{name} = peano4::datamanagement::VertexHeapDataEnumerator({name})"
            for name in self._vertex_enumerators
        ]
        return ", ".join(captures)

    def _accessor(self, attribute_name: str) -> str:
        return attribute_name[0].capitalize() + attribute_name[1:]

    def get_constructor_body(self):
        return self.action_set.get_constructor_body()

    def get_destructor_body(self):
        return self.action_set.get_destructor_body()

    def get_static_initialisations(self, full_qualified_classname):
        return self.action_set.get_static_initialisations(full_qualified_classname)

    def get_body_of_createGridControlEventsForNextTraversal(self):
        return (
            self.action_set.get_implementation_of_createGridControlEventsForNextTraversal()
        )

    def get_body_of_prepareTraversal(self):
        return self.action_set.get_implementation_of_prepareTraversal()

    def get_body_of_unprepareTraversal(self):
        return self.action_set.get_implementation_of_unprepareTraversal()

    def get_body_of_operation(self, operation_name):
        # Not used, as get_implementation_of_operation() is overwritten
        return ""

    def _spawn(self, operation_name: str, number: str, in_dependencies: str) -> str:
        statements, task_type = task_type_of_spawned_task(
            self.action_set, operation_name
        )
        fused_statements, task = code_to_create_task(
            self.action_set, operation_name, task_type, self._lambda_captures()
        )
        return f"""{statements}{fused_statements}
    tarch::multicore::spawnTask(
      {task},
      {in_dependencies},
      {number}
    );
"""

    def _touch_cell_first_time(self) -> str:
        fine = f"fineGridCell{self._task_labels_name}"
        coarse = f"coarseGridCell{self._task_labels_name}"
        first = self._accessor(self._first_task_attribute_name)
        last = self._accessor(self._last_task_attribute_name)
        q_device_number = self._accessor(self._q_device_name)
        q_with_halo_device_number = self._accessor(self._q_with_halo_device_name)
        children = self._accessor(self._children_tasks_attribute_name)
        no_number = "tarch::multicore::TaskEnumerator::NoNumber"
        result = f"""
  peano4::datamanagement::clearChildrenTasks( [&](int i, int value) {{ {fine}.set{children}( i, value ); }} );
"""
        if self.has_body_of(ActionSet.OPERATION_TOUCH_CELL_LAST_TIME):
            result += f"""
  {fine}.set{last}( {fine}.getTaskEnumerator().getNumber() );
  if ( const int childIndex = peano4::datamanagement::getIndexWithinParent( marker.getRelativePositionWithinFatherCell() ); childIndex>=0 ) {{
    {coarse}.set{children}( childIndex, {fine}.get{last}() );
  }}
"""
        else:
            result += f"  {fine}.set{last}( {no_number} );\n"
        if self.has_body_of(ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME):
            previous = (
                no_number
                if self._previous_first_task_attribute_name is None
                else f"{fine}.get{self._accessor(self._previous_first_task_attribute_name)}()"
            )
            result += f"""
  if ({self.action_set.get_guard_of_operation(ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME)}) {{
    const int taskNumber = {fine}.getTaskEnumerator().getNumber();
    {fine}.set{first}( taskNumber );
    const auto inDependencies = peano4::datamanagement::getInDependenciesOfFirstTask( {previous}, {coarse}.get{first}() );
    int QDeviceNumber = {fine}.get{q_device_number}();
    int QWithHaloDeviceNumber = {fine}.get{q_with_halo_device_number}();
{self._spawn(ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME, "taskNumber", "inDependencies")}
    {fine}.set{q_device_number}( QDeviceNumber );
    {fine}.set{q_with_halo_device_number}( QWithHaloDeviceNumber );
  }}
  else {{
    {fine}.set{first}( {no_number} );
  }}
"""
        else:
            result += f"  {fine}.set{first}( {no_number} );\n"
        return result

    def _touch_cell_last_time(self) -> str:
        fine = f"fineGridCell{self._task_labels_name}"
        first = self._accessor(self._first_task_attribute_name)
        last = self._accessor(self._last_task_attribute_name)
        children = self._accessor(self._children_tasks_attribute_name)
        previous = (
            "tarch::multicore::TaskEnumerator::NoNumber"
            if self._previous_last_task_attribute_name is None
            else f"{fine}.get{self._accessor(self._previous_last_task_attribute_name)}()"
        )
        return f"""
  const auto inDependencies = peano4::datamanagement::getInDependenciesOfLastTask(
    {fine}.get{first}(), {previous}, [&](int i) {{ return {fine}.get{children}( i ); }}
  );
  if ({self.action_set.get_guard_of_operation(ActionSet.OPERATION_TOUCH_CELL_LAST_TIME)}) {{
{self._spawn(ActionSet.OPERATION_TOUCH_CELL_LAST_TIME, f"{fine}.get{last}()", "inDependencies")}
  }}
  else {{
    peano4::datamanagement::spawnEmptyTask( inDependencies, {fine}.get{last}() );
  }}
"""

    def get_implementation_of_operation(self, operation_name):
        """!

        Delegate to the wrapped action set besides the events listed in the
        class description

        """
        fine = f"fineGridCell{self._task_labels_name}"
        if operation_name == ActionSet.OPERATION_CREATE_CELL:
            return (
                self.action_set.get_implementation_of_operation(operation_name)
                + f"\n  {fine}.set{self._accessor(self._first_task_attribute_name)}( tarch::multicore::TaskEnumerator::NoNumber );\n"
                + f"  {fine}.set{self._accessor(self._last_task_attribute_name)}( tarch::multicore::TaskEnumerator::NoNumber );\n"
            )
        elif operation_name == ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME:
            return self._touch_cell_first_time()
        elif (
            operation_name == ActionSet.OPERATION_TOUCH_CELL_LAST_TIME
            and self.has_body_of(operation_name)
        ):
            return self._touch_cell_last_time()
        else:
            return self.action_set.get_implementation_of_operation(operation_name)

    def get_action_set_name(self):
        return self.action_set.get_action_set_name()

    def user_should_modify_template(self):
        return False

    def get_attributes(self):
        return self.action_set.get_attributes()

    def construct_kernels(self, output):
        self.action_set.construct_kernels(output)

    def get_includes(self):
        return (
            self.action_set.get_includes()
            + """
#include <set>
#include "peano4/datamanagement/CellTaskDependencies.h"
#include "tarch/multicore/multicore.h"
#include "tarch/multicore/Task.h"
#include "peano4/parallel/parallel.h"
#include "tarch/multicore/TaskEnumerator.h"
#include "peano4/datamanagement/FaceHeapDataEnumerator.h"
#include "peano4/datamanagement/VertexHeapDataEnumerator.h"
"""
        )
