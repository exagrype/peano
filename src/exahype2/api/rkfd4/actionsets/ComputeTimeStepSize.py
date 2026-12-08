# This file is part of the ExaHyPE2 project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from .AbstractRKFD4ActionSet import AbstractRKFD4ActionSet

import peano4.api


class ComputeTimeStepSize(AbstractRKFD4ActionSet):
    """!

    Determine the time step size of the next Runge-Kutta step and advance
    the solver's time stamp

    The action set supports two modes:

    - Fixed time step sizes: the next time step size is the one passed to
      the constructor.
    - Adaptive time step sizes: exahype2.api.rkfd4.actionsets.ComputeMaxEigenvalue
      reduces the maximum eigenvalue of every patch into the solver. The
      action set reads and resets it (getAndResetMaxEigenvalue()), takes the
      maximum over all ranks, and derives the next time step size from it
      through the CFL condition
      @f$ \\Delta t = C h / (d \\lambda _{max}) @f$, with h the minimal grid
      cell size, d the dimension and C the CFL constant.

    In both modes, unprepareTraversal() feeds the next time step size into
    ::exahype2::Solver's own time step bookkeeping
    (updateCell()/finishTimeStep()/startTimeStep()). The time stamp
    advances by the time step size the Runge-Kutta step has just used. The
    last time step is not truncated: it may overshoot MaxTerminalTime, and
    the simulation stops afterwards, i.e. MaxTerminalTime is a lower bound
    on the final time. The solver starts with a time step size of zero, so
    the very first Runge-Kutta step does not alter the solution: it only
    yields the first time step size.

    Global time stepping: all cells share one time stamp and time step size.
    As getMinTimeStamp()==getMaxTimeStamp() and
    getMinTimeStepSize()==getMaxTimeStepSize() always hold, a single
    updateCell() call per time step is enough.

    The action set only acts in unprepareTraversal() and touches no mesh data.
    The task that hosts it hence is a GLOBAL_END_OF_STEP task
    (@ref peano4.api.taskgraph.Task.Task.GridEntity), which the task graph
    compiler fuses into the last traversal of the time step instead of
    spending a traversal on it. Why the reduction over the cells happens
    elsewhere: a task that touches cells could not be of this kind.

    The class mirrors exahype2.api.fv.actionsets.ComputeGlobalCFLCondition,
    as rkfd4 does not depend on the Finite Volume package (exahype2.api ADR
    0002). Both call the same C++ routines in exahype2/TimeStepping.h, which
    document the reduction over the ranks.

    """

    def __init__(self, solver, patch_size, cfl_constant=None, time_step_size=None):
        """!

        @param solver: exahype2.api.Solver
          With adaptive time stepping, the solver has to host the reduction of
          the maximum eigenvalue (@ref exahype2.api.rkfd4.CentralDifferencesWithRungeKutta).

        @param patch_size: int
          Number of grid cells per patch and axis. The CFL condition is
          evaluated over the grid cell size, i.e. the mesh cell size divided
          by patch_size.

        @param cfl_constant: float or None
          CFL constant for adaptive time stepping.

        @param time_step_size: float or None
          Time step size for fixed time stepping. Exactly one of
          cfl_constant and time_step_size has to be set.

        """
        AbstractRKFD4ActionSet.__init__(self, solver)
        if (cfl_constant is None) == (time_step_size is None):
            raise ValueError("Set exactly one of cfl_constant and time_step_size")
        self.patch_size = patch_size
        self.cfl_constant = cfl_constant
        self.time_step_size = time_step_size

    @property
    def is_adaptive(self) -> bool:
        return self.cfl_constant is not None

    def get_body_of_unprepareTraversal(self):
        """!

        The CFL condition, the reduction over the ranks and the time step
        bookkeeping are C++ routines, which the Finite Volumes share (@ref
        exahype2.api.fv.actionsets.ComputeGlobalCFLCondition, exahype2.api ADR
        0002): exahype2::computeGlobalAdmissibleTimeStepSize() and
        exahype2::advanceGlobalTimeStep() in exahype2/TimeStepping.h.

        """
        instance = "repositories::" + self._solver.get_name_of_global_instance()
        if self.is_adaptive:
            new_time_step_size = f"::exahype2::computeGlobalAdmissibleTimeStepSize( {instance}.getAndResetMaxEigenvalue(), {self.cfl_constant!r}, {self.patch_size} )"
        else:
            new_time_step_size = f"{self.time_step_size!r}"
        return f"""
  ::exahype2::advanceGlobalTimeStep(
    {instance},
    {new_time_step_size}
  );
"""

    def get_includes(self):
        return (
            AbstractRKFD4ActionSet.get_includes(self)
            + """
#include "exahype2/TimeStepping.h"
"""
        )

    def get_action_set_name(self):
        return __name__.replace(".py", "").replace(".", "_")
