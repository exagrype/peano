# This file is part of the ExaHyPE2 project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from .AbstractFVActionSet import AbstractFVActionSet

import peano4.api


class ComputeGlobalCFLCondition(AbstractFVActionSet):
    """!

    Derive the next global time step size from the CFL condition.

    exahype2.api.fv.actionsets.ComputeMaxEigenvalue stores the maximum
    eigenvalue of every patch per cell, and
    exahype2.api.fv.actionsets.ReduceMaxEigenvalue reduces these values into
    the solver. This action set acts in unprepareTraversal() only: it reads
    and resets the solver's reduced maximum eigenvalue, turns it into the
    next time step size, and feeds it into ::exahype2::Solver's own time
    step bookkeeping (updateCell()/finishTimeStep()/startTimeStep()). There
    is deliberately no separate, solver-level time stamp/time step size
    state on top of ::exahype2::Solver.

    The action set touches no mesh data. The task that hosts it hence is a
    GLOBAL_END_OF_STEP task (@ref peano4.api.taskgraph.Task.Task.GridEntity),
    which the task graph compiler fuses into the last traversal of the time
    step instead of spending a traversal on it.

    Global time stepping: all cells share one time stamp and time step
    size, which are taken from the solver (getMinTimeStamp() and
    getMinTimeStepSize()) rather than from per-cell bookkeeping.

    The kernel updates all dimensions in one explicit Euler step, so the CFL
    condition reads dt * sum_d lambda_d/h_d <= 1, i.e. the admissible time
    step size is cfl_constant * h / (Dimensions * lambda_max), with h the
    minimal volume size and lambda_max the maximum eigenvalue.

    As this is global time stepping, getMinTimeStamp()==getMaxTimeStamp()
    and getMinTimeStepSize()==getMaxTimeStepSize() always hold. Hence a
    single updateCell() call per time step, not one per cell, is enough to
    keep both the min and the max in sync.

    """

    def __init__(self, solver, cfl_constant, patch_size):
        """!

        @param solver: exahype2.api.Solver
          Has to host the reduction of the maximum eigenvalue (@ref
          exahype2.api.fv.MaxEigenvalueReduction).

        @param cfl_constant: float
          Safety factor the admissible time step size is scaled down by,
          relative to the theoretical CFL=1 stability limit (which already
          accounts for the number of dimensions, see class docstring) - @see
          exahype2.api.fv.RusanovWithExplicitEuler's own cfl_constant
          parameter, which this is meant to be passed straight through
          from.

        @param patch_size: int
          Number of Finite Volumes per patch and dimension. The CFL
          condition is evaluated over the volume size, i.e. the cell size
          divided by patch_size.

        """
        AbstractFVActionSet.__init__(self, solver)
        self.cfl_constant = cfl_constant
        self.patch_size = patch_size

    def get_body_of_unprepareTraversal(self):
        """!

        Called once per rank, after the sweep: the one safe place both to
        read the solver's reduced maximum eigenvalue (nothing can still be
        writing it) and to issue an MPI reduction. The CFL condition, the
        reduction over the ranks and the time step bookkeeping are C++
        routines, which the Runge-Kutta Finite Differences share (@ref
        exahype2.api.rkfd4.actionsets.ComputeTimeStepSize, exahype2.api ADR
        0002): exahype2::computeGlobalAdmissibleTimeStepSize() and
        exahype2::advanceGlobalTimeStep() in exahype2/TimeStepping.h document
        why they work the way they do.

        """
        instance = "repositories::" + self._solver.get_name_of_global_instance()
        return f"""
  ::exahype2::advanceGlobalTimeStep(
    {instance},
    ::exahype2::computeGlobalAdmissibleTimeStepSize( {instance}.getAndResetMaxEigenvalue(), {self.cfl_constant!r}, {self.patch_size} )
  );
"""

    def get_includes(self):
        return (
            AbstractFVActionSet.get_includes(self)
            + """
#include "exahype2/TimeStepping.h"
"""
        )

    def get_action_set_name(self):
        return __name__.replace(".py", "").replace(".", "_")
