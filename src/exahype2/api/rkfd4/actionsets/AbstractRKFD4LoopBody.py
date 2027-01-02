# This file is part of the ExaHyPE2 project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from peano4.api.taskgraph.LoopBody import LoopBody

from .AbstractRKFD4ActionSet import AbstractRKFD4ActionSet


class AbstractRKFD4LoopBody(LoopBody):
    """!

    Base class of the loop bodies of the Runge-Kutta cell tasks

    Counterpart of @ref exahype2.api.rkfd4.actionsets.AbstractRKFD4ActionSet
    for code which a peano4.api.taskgraph.CellTask runs per cell.

    """

    PDE_TERMS = ()
    """! Kinds of PDE terms (PDETerm.NAME) which the code calls"""

    descend_invocation_order = 1

    def __init__(self, solver, guard):
        """!

        @param solver: exahype2.api.Solver
          The solver the body works for.

        @param guard: str
          C++ boolean expression, evaluated per cell.

        """
        super().__init__(name="", guard=guard)
        self._solver = solver
        self.guard = guard

    def get_guard(self):
        return self.guard

    def get_includes(self):
        return AbstractRKFD4ActionSet.get_includes_of_solver(self._solver)

    def get_stateless_task_condition(self):
        return self._solver.get_stateless_task_condition(self.PDE_TERMS)

    def get_task_type_name(self):
        return f"{self._solver.name}::{type(self).__name__}"
