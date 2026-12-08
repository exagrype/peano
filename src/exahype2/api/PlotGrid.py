# This file is part of the ExaHyPE2 project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
import os

import peano4.api
import peano4.api.toolbox

from .Solver import Solver


class _PlotGridIfPlotterIsActive(peano4.api.toolbox.PlotGridInPeanoBlockFormat):
    """!

    PlotGridInPeanoBlockFormat which only does something if its plotter is
    active

    Same pattern as the plotters of the schemes: The guards of all operations
    are combined with the plotter's is<Name>Active(), and the plotter moves on
    to its next output in unprepareTraversal() (@ref
    exahype2.api.Solver.Solver.Plotter).

    """

    def __init__(self, is_active_predicate, finish_call, **kwargs):
        super().__init__(**kwargs)
        self._is_active_predicate = is_active_predicate
        self._finish_call = finish_call

    def get_guard_of_operation(self, operation_name):
        return (
            self._is_active_predicate
            + " and ("
            + super().get_guard_of_operation(operation_name)
            + ")"
        )

    def get_body_of_unprepareTraversal(self):
        return "  " + self._finish_call


class PlotGrid(Solver.Plotter):
    """!

    Plot the spacetree only, without any solver data

    The plotter writes one patch per cell of the spacetree, i.e. all levels:
    the coarse cells which have been refined, too. Each patch carries five
    markers: has-been-refined, will-be-refined, local, and whether the cell
    has been or will be an enclave cell. The files are plain Peano patch
    files (`mesh-SolverName-<counter>.peano-patch-file` by default) and thus
    can be read, merged and visualised with the scripts of tarch.plotter.api
    like the solution files. As no data is held or touched, the plot is cheap
    and can be written far more often than a solution or a checkpoint, and
    the grid is plotted independent of which cells the solver updates.

    The plotter is active in regular time intervals like
    @ref exahype2.api.fv.PlotAsVTKFile
    (@ref exahype2.api.Solver.Solver.Plotter). It does not depend on the
    numerical scheme, i.e. it works with all of them:

        solver.add_plotter(exahype2.api.PlotGrid(solver, time_in_between_plots=0.1))

    """

    def __init__(
        self,
        solver: Solver,
        first_plot_time_stamp=0.0,
        time_in_between_plots=0.1,
        output_path=".",
        filename="mesh",
        name: str = None,
        binary=True,
    ):
        """!

        @param solver: exahype2.api.Solver
          The solver whose time stamp steers the plotter. The mesh is shared
          among all solvers, so one grid plotter suffices per project.

        @param first_plot_time_stamp: float
          Time stamp of the first plot.

        @param time_in_between_plots: float
          Has to be positive.

        @param output_path: str
          Directory the plot files are written into.

        @param filename: str
          The plot files are called filename-SolverName. Plotters of the same
          solver have to use different file names or output paths.

        @param name: str or None
          Name of the plotter (@ref exahype2.api.Solver.Solver.Plotter).

        @param binary: bool
          Write the file with
          @ref tarch::plotter::griddata::blockstructured::PeanoBinaryPatchFileWriter
          instead of the text writer. The suffix is .peano-patch-file in both
          cases, and the header of the file says which format it has.

        """
        super().__init__(solver, name)

        if time_in_between_plots <= 0:
            raise Exception("Time in between plots has to be bigger than 0")
        self._first_plot_time_stamp = first_plot_time_stamp
        self._time_in_between_plots = time_in_between_plots
        self._output_path = output_path
        self._filename = filename
        self._binary = binary

    def output_file_prefix(self):
        return os.path.join(self._output_path, self._filename + "-" + self._solver.name)

    def construct_output(self, exahype2_project, peano_project, plot):
        """!

        Add one task to the plot graph which writes the spacetree

        The task holds no data. It acts in touchCellFirstTime(), i.e. it sees
        all cells including the refined ones.

        """
        peano4.api.Logger().log("Create plot task graph for the spacetree")

        self._add_time_interval_bookkeeping_to_solver(
            self._first_plot_time_stamp, self._time_in_between_plots
        )

        plot_grid_task = peano4.api.taskgraph.Task(
            name=f"{self._solver.name}_{self.name}_Write grid",
            entity=peano4.api.taskgraph.Task.GridEntity.CELL,
            may_spawn_background_tasks=False,
        )
        plot.add_task(plot_grid_task)
        plot_grid_task.add_action_set(
            _PlotGridIfPlotterIsActive(
                is_active_predicate=self.create_is_active_predicate(),
                finish_call=self.create_finish_call(),
                filename=self.output_file_prefix(),
                additional_includes="""
#include "../repositories/SolverRepository.h"
""",
                time_stamp_evaluation="0.5*(repositories::getMinTimeStamp()+repositories::getMaxTimeStamp())",
                binary=self._binary,
            )
        )

        if peano4.api.Logger().is_visualisation:
            plot.visualise(title="Plot task graph for {}".format(self._solver.name))
        if peano4.api.Logger().is_text:
            plot.log_as_text(title="Plot task graph for {}".format(self._solver.name))
