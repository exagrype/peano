# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from typing import Dict, List

from peano4.api.solversteps.ActionSet import ActionSet

from .SpawnCellTaskActionSet import SpawnCellTaskActionSet


class WaitForCellTaskActionSet(ActionSet):
    """!

    Consumer-side cousin of one or several
    @ref peano4.api.taskgraph.compiler.SpawnCellTaskActionSet.SpawnCellTaskActionSet

    The cousin realises the following events:

    - touchCellFirstTime() waits for the tasks of the cell whose task labels
      (first and last task per producer) hold valid task numbers. Afterwards,
      it returns the numbers to the task enumerator and resets the labels to
      tarch::multicore::TaskEnumerator::NoNumber. The last task depends on the
      first task and on the last tasks of the children, i.e. the cell waits
      for the whole subtree.
    - createCell() initialises the task labels with NoNumber.

    All other events are empty. The task enumerator is a static attribute of
    the task labels, i.e. the cousin returns the number to the enumerator
    from which the producer took it.

    If skip_implied_waits holds, the cousin does not wait for a task if a task
    which depends on it has been spawned for the cell, as that wait covers it
    (@ref peano4.api.taskgraph.compiler.WaitForCellTaskActionSet.WaitForCellTaskActionSet.implying_tasks()).
    Which tasks are spawned depends on the guards, i.e. the generated code
    checks this per cell. All numbers are returned after all waits, as a
    number must not be reused before its task has terminated.

    """

    def __init__(
        self,
        *producer_action_sets: SpawnCellTaskActionSet,
        skip_implied_waits: bool = False,
    ):
        """!

        ## Arguments:

        @param producer_action_sets: peano4.api.taskgraph.compiler.SpawnCellTaskActionSet.SpawnCellTaskActionSet
          The producer-side action sets this cousin belongs to, in their order
          within the producer. They use the same task labels.

        @param skip_implied_waits: bool
          Do not wait for tasks which other spawned tasks imply.

        """
        super().__init__(
            descend_invocation_order=producer_action_sets[0].descend_invocation_order,
            parallel=producer_action_sets[0].parallel,
        )
        self.producer_action_sets = producer_action_sets
        self.skip_implied_waits = skip_implied_waits

    def implying_tasks(self) -> Dict[str, List[str]]:
        """!

        For the task label of each task, the labels of the tasks which depend on it

        Two dependencies are certain to exist if the dependent task has been
        spawned, and only these are reported:

        - The last task of an action set depends on its first task.
        - The first task of an action set depends on the first task of the
          previous one. This requires that the producer invokes its action sets
          in the order of the list, i.e. that their descend_invocation_order
          does not decrease.

        The last tasks of two action sets are not reported: Peano invokes the
        action sets in reverse order in touchCellLastTime().

        @return Dict[str, List[str]]
          One entry per task label. The lists are empty unless
          skip_implied_waits holds.

        """
        result = {}
        for producer in self.producer_action_sets:
            result[producer._last_task_attribute_name] = []
            result[producer._first_task_attribute_name] = []

        if not self.skip_implied_waits:
            return result

        orders = [p.descend_invocation_order for p in self.producer_action_sets]
        previous = None
        for producer in self.producer_action_sets:
            if producer.has_body_of(ActionSet.OPERATION_TOUCH_CELL_LAST_TIME):
                result[producer._first_task_attribute_name].append(
                    producer._last_task_attribute_name
                )
            if (
                previous is not None
                and orders == sorted(orders)
                and producer.has_body_of(ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME)
                and producer._previous_first_task_attribute_name
                == previous._first_task_attribute_name
            ):
                result[previous._first_task_attribute_name].append(
                    producer._first_task_attribute_name
                )
            previous = producer
        return result

    def _task_label_accessor(self) -> str:
        return f"fineGridCell{self.producer_action_sets[0]._task_labels_name}"

    def _number(self, attribute_name: str) -> str:
        """!

        C++ which reads the task number from a task label

        @param attribute_name: str
          Name of the task label attribute.

        """
        accessor = self.producer_action_sets[0]._accessor(attribute_name)
        return f"{self._task_label_accessor()}.get{accessor}()"

    def get_constructor_body(self):
        return ""

    def get_destructor_body(self):
        return ""

    def get_body_of_createGridControlEventsForNextTraversal(self):
        return "  return std::vector< peano4::grid::GridControlEvent >();\n"

    def get_body_of_prepareTraversal(self):
        return "\n"

    def get_body_of_unprepareTraversal(self):
        return "\n"

    def get_body_of_operation(self, operation_name):
        # Not used, as get_implementation_of_operation() is overwritten
        return ""

    def get_implementation_of_operation(self, operation_name):
        task_label = self._task_label_accessor()
        no_number = "tarch::multicore::TaskEnumerator::NoNumber"
        labels = self.implying_tasks()

        def set_no_number(attribute_name):
            accessor = self.producer_action_sets[0]._accessor(attribute_name)
            return f"{task_label}.set{accessor}( {no_number} );"

        if operation_name == ActionSet.OPERATION_CREATE_CELL:
            return "\n" + "".join(f"  {set_no_number(label)}\n" for label in labels)

        elif operation_name == ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME:
            waits = ""
            releases = ""
            for label, implying in labels.items():
                number = self._number(label)
                condition = " and ".join(
                    [f"{number}>=0"]
                    + [f"{self._number(other)}<0" for other in implying]
                )
                waits += f"""  if ( {condition} ) {{
    tarch::multicore::waitForTask( {number} );
  }}
"""
                releases += f"""  if ( {number}>=0 ) {{
    {task_label}.getTaskEnumerator().releaseNumber( {number} );
    {set_no_number(label)}
  }}
"""
            return "\n" + waits + releases

        else:
            return ""

    def get_action_set_name(self):
        return self.producer_action_sets[0].get_action_set_name() + "_WaitForTask"

    def user_should_modify_template(self):
        return False

    def get_attributes(self):
        return ""

    def get_includes(self):
        return """
#include "tarch/multicore/multicore.h"
#include "tarch/multicore/TaskEnumerator.h"
"""
