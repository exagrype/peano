# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org

from typing import Optional


class LoopBody:
    """!

    What a CellTask, FaceTask or VertexTask does with one mesh entity

    A loop body is the code which runs for one entity in one event, e.g.
    touchCellFirstTime(), together with its guard. The mesh traversal is the
    loop. Which event runs the body is a decision of the task which holds it
    (@ref peano4.api.taskgraph.EntityTask.EntityTask), i.e. the body does not
    know it. The code sees the arguments of the event, such as marker and the
    fineGridCell... data.

    Subclass and override the getters if the code depends on attributes which
    are set after the construction.

    """

    descend_invocation_order = 0
    """! @see peano4.api.solversteps.ActionSet.ActionSet"""

    def __init__(
        self,
        name: str,
        code: str = "",
        guard: str = "true",
        includes: str = "",
    ):
        """!

        ## Arguments:

        @param name: str
          Name of the generated C++ class, without its number. One word.

        @param code: str
          C++ statements, run for each entity for which the guard holds. They
          must not evaluate the guard themselves.

        @param guard: str
          C++ boolean expression.

        @param includes: str
          Include statements which the code needs.

        """
        self._name = name
        self._code = code
        self._guard = guard
        self._includes = includes

    def get_name(self) -> str:
        return self._name

    def get_code(self) -> str:
        return self._code

    def get_guard(self) -> str:
        return self._guard

    def get_includes(self) -> str:
        return self._includes

    def get_stateless_task_condition(self) -> Optional[str]:
        """!
        @see peano4.api.solversteps.ActionSet.ActionSet.get_stateless_task_condition()
        """
        return None

    def get_task_type_name(self) -> str:
        """!
        @see peano4.api.solversteps.ActionSet.ActionSet.get_task_type_name()
        """
        return self.get_name()

    def construct_kernels(self, output):
        """!
        @see peano4.api.solversteps.ActionSet.ActionSet.construct_kernels()
        """
