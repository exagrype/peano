"""Unit tests for the plotter which writes the spacetree only (@ref exahype2.api.PlotGrid)."""

import types

import peano4.api
import peano4.api.taskgraph
import exahype2.api
import pytest


def _solver():
    solver = exahype2.api.Solver("Probe", {"rho": 1, "j": 2, "E": 1})
    solver.add_pde_term(exahype2.api.Flux(implementation=""))
    solver.add_pde_term(exahype2.api.MaxEigenvalue(implementation=""))
    solver.add_pde_term(exahype2.api.InitPointWisely(implementation=""))
    solver.numerical_scheme = exahype2.api.fv.RusanovWithExplicitEuler(solver, 9)
    return solver


def _generate(solver, tmp_path):
    peano_project = peano4.api.Project(["probe"], "probe", directory=str(tmp_path))
    exahype2_project = types.SimpleNamespace(periodic_BC=[True] * 3)
    graph = peano4.api.taskgraph.Graph()
    for plotter in solver.plotters:
        plotter.construct_output(exahype2_project, peano_project, graph)
    return graph


def _action_set(graph):
    tasks = (
        [t for t in graph.tasks if "Write grid" in t.name]
        if hasattr(graph, "tasks")
        else []
    )
    assert len(tasks) == 1
    return tasks[0].action_sets[0]


@pytest.mark.parametrize("binary", [True, False])
def test_grid_plotter_picks_writer_and_suffix_free_file_name(tmp_path, binary):
    solver = _solver()
    solver.add_plotter(exahype2.api.PlotGrid(solver, binary=binary))
    graph = _generate(solver, tmp_path)
    action_set = _action_set(graph)
    begin = action_set.get_body_of_operation("beginTraversal")
    expected = "PeanoBinaryPatchFileWriter" if binary else "PeanoTextPatchFileWriter"
    other = "PeanoTextPatchFileWriter" if binary else "PeanoBinaryPatchFileWriter"
    assert expected + ">(" in begin
    assert other + ">(" not in begin
    assert "mesh-Probe" in begin
    assert expected + "::CellDataWriter" in action_set.get_attributes()
    assert ".peano-patch-file" not in begin


def test_grid_plotter_is_guarded_by_its_activity_and_finishes(tmp_path):
    solver = _solver()
    solver.add_plotter(exahype2.api.PlotGrid(solver, time_in_between_plots=0.5))
    graph = _generate(solver, tmp_path)
    action_set = _action_set(graph)
    for operation in ["beginTraversal", "touchCellFirstTime", "endTraversal"]:
        assert "isPlotGridActive()" in action_set.get_guard_of_operation(operation)
    assert "finishPlotGrid();" in action_set.get_body_of_unprepareTraversal()
    assert "double _nextPlotGridTimeStamp = 0.0;" in solver._abstract_solver_attributes


def test_grid_plotter_next_to_solution_plotter_and_checkpoint(tmp_path):
    solver = _solver()
    solver.add_plotter(exahype2.api.fv.PlotAsVTKFile(solver))
    solver.add_plotter(exahype2.api.PlotGrid(solver))
    solver.add_plotter(exahype2.api.fv.WriteCheckpoint(solver))
    assert [p.name for p in solver.plotters] == [
        "PlotAsVTKFile",
        "PlotGrid",
        "WriteCheckpoint",
    ]
    with pytest.raises(ValueError):
        solver.add_plotter(exahype2.api.PlotGrid(solver))


def test_grid_plotter_runs_at_its_own_interval_next_to_frequent_plotters(tmp_path):
    solver = _solver()
    solver.add_plotter(exahype2.api.fv.PlotAsVTKFile(solver, time_in_between_plots=0.1))
    solver.add_plotter(
        exahype2.api.PlotGrid(
            solver, first_plot_time_stamp=2.0, time_in_between_plots=1.0
        )
    )
    _generate(solver, tmp_path)
    solver._add_wants_to_plot_to_solver()
    assert (
        "double _nextPlotAsVTKFileTimeStamp = 0.0;"
        in solver._abstract_solver_attributes
    )
    assert "double _nextPlotGridTimeStamp = 2.0;" in solver._abstract_solver_attributes
    finish = [
        generator("probe::AbstractProbe")
        for declaration, generator in solver._abstract_solver_methods
        if declaration == "void finishPlotGrid();"
    ]
    assert len(finish) == 1 and "_nextPlotGridTimeStamp += 1.0;" in finish[0]
