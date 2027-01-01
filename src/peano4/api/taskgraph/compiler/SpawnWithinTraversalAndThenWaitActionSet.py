# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from typing import List, Tuple

from peano4.api.solversteps.ActionSet import ActionSet

from .TaskType import task_type_of_spawned_task


class SpawnWithinTraversalAndThenWaitActionSet(ActionSet):
    """!

    Spawn the cell events of an action set as tasks and wait for them at the end of the very same mesh traversal

    The producer-consumer compilers use this wrapper for tasks which carry
    @ref peano4.api.taskgraph.Task.Task.may_spawn_tasks_within_traversal_but_has_to_wait_in_endTraversal. The
    wrapper sits in the traversal which waits for the tasks that the wrapped
    action set depends on, in front of this wait:

    - touchCellFirstTime() spawns the body of the wrapped
      touchCellFirstTime() or touchCellLastTime() as a task. The task depends
      on the cell's tasks of the action sets it depends on, i.e. the traversal
      does not wait before it spawns. The wrapper remembers the task number.
    - endTraversal() waits for these numbers only, releases them and then
      invokes the wrapped endTraversal().

    The set of numbers belongs to the action set object, i.e. to one tree and
    one mesh traversal. The task numbers stem from the enumerator of the task
    labels, as the numbers of two enumerators are not disjoint and the
    dependencies refer to numbers only.

    """

    def __init__(
        self,
        action_set: ActionSet,
        task_labels_name: str,
        dependencies: List[Tuple[str, str]],
    ):
        """!

        ## Arguments:

        @param action_set: peano4.api.solversteps.ActionSet
          The wrapped action set.

        @param task_labels_name: str
          Name of the cell data type holding the task labels.

        @param dependencies: [(str, str)]
          One entry (action set name, task label attribute) per task which the
          spawned task depends on.

        """
        super().__init__(
            descend_invocation_order=action_set.descend_invocation_order,
            parallel=False,
        )
        self.action_set = action_set
        self.dependencies = list(dependencies)
        self._task_labels_name = task_labels_name

    @staticmethod
    def spawned_operations(action_set: ActionSet) -> List[str]:
        """!

        The cell events of an action set which the wrapper turns into tasks

        ## Arguments:

        @param action_set: peano4.api.solversteps.ActionSet
          The action set to be wrapped.

        """
        return [
            operation
            for operation in (
                ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME,
                ActionSet.OPERATION_TOUCH_CELL_LAST_TIME,
            )
            if action_set.get_body_of_operation(operation).strip() != ""
        ]

    def _numbers(self) -> str:
        return f"_spawnedTaskNumbers{self._task_labels_name}"

    def _enumerator(self) -> str:
        return f"_taskEnumerator{self._task_labels_name}"

    def _spawn(self) -> str:
        labels = f"fineGridCell{self._task_labels_name}"
        result = f"\n  {self._enumerator()} = &{labels}.getTaskEnumerator();\n"
        for operation in self.spawned_operations(self.action_set):
            dependencies = "".join(
                f"""    if ( const int number = {labels}.get{attribute[0].upper() + attribute[1:]}(); number>=0 ) {{
      inDependencies.insert( number );
    }}
"""
                for _, attribute in self.dependencies
            )
            statements, task_type = task_type_of_spawned_task(
                self.action_set, operation
            )
            result += f"""
  if ({self.action_set.get_guard_of_operation(operation)}) {{{statements}
    std::set<int> inDependencies;
{dependencies}    const int taskNumber = {self._enumerator()}->getNumber();
    {self._numbers()}.insert( taskNumber );
    tarch::multicore::spawnTask(
      new tarch::multicore::TaskWithCopyOfFunctor(
        {task_type},
        tarch::multicore::Task::DefaultPriority,
        [=]() mutable {{
{self.action_set.get_body_of_operation(operation)}
        }}
      ),
      inDependencies,
      taskNumber
    );
  }}
"""
        return result

    def get_implementation_of_operation(self, operation_name):
        if operation_name == ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME:
            return self._spawn()
        if operation_name == ActionSet.OPERATION_TOUCH_CELL_LAST_TIME:
            return ""
        if operation_name == ActionSet.OPERATION_END_TRAVERSAL:
            return f"""
  tarch::multicore::waitForTasks( {self._numbers()} );
  for (const int number: {self._numbers()}) {{
    {self._enumerator()}->releaseNumber( number );
  }}
  {self._numbers()}.clear();
""" + self.action_set.get_implementation_of_operation(operation_name)
        return self.action_set.get_implementation_of_operation(operation_name)

    def get_body_of_operation(self, operation_name):
        # Not used, as get_implementation_of_operation() is overwritten
        return ""

    def get_body_of_createGridControlEventsForNextTraversal(self):
        return (
            self.action_set.get_implementation_of_createGridControlEventsForNextTraversal()
        )

    def get_body_of_prepareTraversal(self):
        return self.action_set.get_implementation_of_prepareTraversal()

    def get_body_of_unprepareTraversal(self):
        return self.action_set.get_implementation_of_unprepareTraversal()

    def get_constructor_body(self):
        return self.action_set.get_constructor_body()

    def get_destructor_body(self):
        return self.action_set.get_destructor_body()

    def get_static_initialisations(self, full_qualified_classname):
        return self.action_set.get_static_initialisations(full_qualified_classname)

    def construct_kernels(self, output):
        self.action_set.construct_kernels(output)

    def get_action_set_name(self):
        return self.action_set.get_action_set_name()

    def user_should_modify_template(self):
        return False

    def get_attributes(self):
        return self.action_set.get_attributes() + f"""
    std::set<int>                      {self._numbers()};
    tarch::multicore::TaskEnumerator*  {self._enumerator()} = nullptr;
"""

    def get_includes(self):
        return self.action_set.get_includes() + """
#include <set>
#include "tarch/multicore/multicore.h"
#include "tarch/multicore/Task.h"
#include "peano4/parallel/parallel.h"
#include "tarch/multicore/TaskEnumerator.h"
"""
