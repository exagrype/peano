# This file is part of the ExaHyPE2 project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from peano4.api.solversteps.ActionSet import ActionSet


class AbstractRKFD4ActionSet(ActionSet):
    """!

    Base class of the action sets of @ref exahype2.api.rkfd4 which work
    against the solver

    It memorises the solver and provides the includes all of these action
    sets need.

    """

    PDE_TERMS = ()
    """! Kinds of PDE terms (PDETerm.NAME) which the events call"""

    def get_stateless_task_condition(self):
        """!

        Lets the tasks be fused if the solver holds a stateless variant of
        the PDE_TERMS, see
        @ref peano4.api.solversteps.ActionSet.ActionSet.get_stateless_task_condition().

        """
        return self._solver.get_stateless_task_condition(self.PDE_TERMS)

    def get_task_type_name(self):
        """!

        Adds the solver, such that statistics tell the tasks of two solvers
        apart, see
        @ref peano4.api.solversteps.ActionSet.ActionSet.get_task_type_name().

        """
        return f"{self._solver.name}::{type(self).__name__}"

    def __init__(self, solver):
        """!

        @param solver: exahype2.api.Solver
          The solver the action set works for.

        """
        super().__init__(descend_invocation_order=1, parallel=False)
        self._solver = solver

    def get_action_set_name(self):
        """!

        You should replicate this function in each subclass, so you get
        meaningful action set names (otherwise, it will be
        AbstractRKFD4ActionSet0,1,2,...).

        """
        return __name__.replace(".py", "").replace(".", "_")

    def user_should_modify_template(self):
        return False

    def get_includes(self):
        return self.get_includes_of_solver(self._solver)

    @staticmethod
    def get_includes_of_solver(solver):
        """!
        The includes cover the kernels the numerical scheme generates (@ref
        exahype2.api.rkfd4.CentralDifferencesWithRungeKutta), so all action
        sets can invoke them.
        """
        return (
            f"""
#include <algorithm>
#include <functional>
#include "exahype2/CellData.h"
#include "exahype2/Solver.h"
#include "exahype2/fv/rusanov/Functors.h"
#include "exahype2/fd/PatchUtils.h"
#include "tarch/timing/Measurement.h"
#include "tarch/timing/Watch.h"
#include "kernels/{solver.name}_fd4.h"
#include "kernels/rungekutta_linear_combination.h"
"""
            + solver._get_default_includes()
            + solver.user_solver_includes
        )
