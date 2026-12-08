# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from peano4.api.solversteps.ActionSet import ActionSet


class TaskAssemblyBarrierActionSet(ActionSet):
    """!

    Wait for all tasks of the task graph assembly at the end of a mesh traversal

    The task graph assembly with concatenation removes consumers, i.e. nobody
    waits for the tasks of their producers in a traversal of its own. This
    action set waits for all tasks in endTraversal() instead, which costs no
    mesh traversal. Peano invokes the endTraversal() of all action sets of all
    trees before any unprepareTraversal(), i.e. the global action sets of the
    traversal (e.g. the time step size) see the outcome of all tasks.

    In the last traversal of a graph, the barrier also hands all task numbers
    back to the enumerator in unprepareTraversal(). The consumers of the
    assembly with concatenation do not release them, as several consumers
    might wait for the same numbers.
    @ref src/peano4/api/taskgraph/adrs/0004-concatenation-realises-data-dependencies-in-one-traversal.md

    """

    def __init__(self, name: str, release_numbers: bool):
        """!

        @param name: str
          C++ class name of the action set.

        @param release_numbers: bool
          Reset the task enumerator in unprepareTraversal(). Only the last
          traversal of a graph may do so.

        """
        super().__init__(descend_invocation_order=0, parallel=False)
        self._name = name
        self.release_numbers = release_numbers

    def get_constructor_body(self):
        return ""

    def get_destructor_body(self):
        return ""

    def get_body_of_createGridControlEventsForNextTraversal(self):
        return "  return std::vector< peano4::grid::GridControlEvent >();\n"

    def get_body_of_prepareTraversal(self):
        return "\n"

    def get_body_of_unprepareTraversal(self):
        if not self.release_numbers:
            return "\n"
        return """
  tarch::multicore::waitForAllTasks();
  peano4::datamanagement::taskassembly::getTaskEnumerator().reset();
"""

    def get_body_of_operation(self, operation_name):
        if operation_name == ActionSet.OPERATION_END_TRAVERSAL:
            return "  tarch::multicore::waitForAllTasks();\n"
        return ""

    def get_action_set_name(self):
        return self._name

    def user_should_modify_template(self):
        return False

    def get_attributes(self):
        return ""

    def get_includes(self):
        return """
#include "tarch/multicore/multicore.h"
#include "tarch/multicore/TaskEnumerator.h"
#include "peano4/datamanagement/TaskAssemblyDependencies.h"
"""
