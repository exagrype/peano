# This file is part of the ExaHyPE2 project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from peano4.api.solversteps.ActionSet import ActionSet


class AbstractFVActionSet(ActionSet):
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
        """

        solver: ADERDG
          Reference to creating class

        """
        super(AbstractFVActionSet, self).__init__(descend_invocation_order=1, parallel=False)
        self._solver = solver
        pass

    def get_action_set_name(self):
        """

         You should replicate this function in each subclass, so you get
         meaningful action set names (otherwise, it will be
         AbstractFVActionSet0,1,2,...).

        """
        return __name__.replace(".py", "").replace(".", "_")

    def user_should_modify_template(self):
        return False

    def get_includes(self):
        return self.get_includes_of_solver(self._solver)

    @staticmethod
    def get_includes_of_solver(solver):
        """! Includes of all Finite Volume code which works for solver"""
        return f"""
#include <functional>
#include <vector>
#include "exahype2/CellData.h"
#include "exahype2/fv/PatchUtils.h"
#include "kernels/{solver.name}_rusanov.h"
#include "kernels/{solver.name}_initialConditions.h"
""" + solver._get_default_includes() + solver.user_solver_includes
