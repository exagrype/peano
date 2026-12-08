"""Unit tests for the in-memory horizon finder (@ref exagrype.api.CollectRegion)."""

import types

import pytest

import peano4.api
import peano4.api.solversteps
import peano4.api.taskgraph

import exahype2.api
import exagrype.api
from exahype2.api.Quantities import resolve_quantities

BINARY = [(0.125, 0.0, 0.0, 0.46477), (-0.125, 0.0, 0.0, 0.46477)]


def _solver():
    solver = exagrype.api.FOCCZ4Solver("CCZ4")
    solver.numerical_scheme = exahype2.api.fv.RusanovWithExplicitEuler(solver, 6)
    return solver


def _collector(solver, tmp_path, project=None, **arguments):
    plotter = exagrype.api.CollectRegion(solver, **arguments)
    solver.add_plotter(plotter)
    peano_project = peano4.api.Project(["probe"], "probe", directory=str(tmp_path))
    if project is None:
        project = types.SimpleNamespace(periodic_BC=[False] * 3)
    graph = peano4.api.taskgraph.Graph()
    plotter.construct_output(project, peano_project, graph)
    (task,) = graph.tasks
    (action_set,) = task.action_sets
    return plotter, action_set


def _flat(code):
    return " ".join(code.split())


def test_collector_copies_the_fields_of_the_finder(tmp_path):
    solver = _solver()
    _, action_set = _collector(solver, tmp_path)
    selected = resolve_quantities(solver, ["G", "K", "Kex", "phi"])
    assert len(selected) == 14
    body = _flat(
        action_set.get_body_of_operation(
            peano4.api.solversteps.ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME
        )
    )
    assert (
        "constexpr int selected[] = {" + ", ".join(str(q) for q in selected) + "}"
    ) in body
    assert "RegionBuffer::getInstance().add(std::move(patch))" in body


def test_guard_asks_the_region_at_runtime(tmp_path):
    _, action_set = _collector(_solver(), tmp_path)
    guard = action_set.get_guard_of_operation(
        peano4.api.solversteps.ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME
    )
    assert guard.startswith("(repositories::instanceOfCCZ4.isCollectRegionActive())")
    assert guard.endswith(
        "::exagrype::horizons::RegionBuffer::getInstance().overlaps("
        "marker.x(), marker.h())"
    )


def test_configuration_reaches_the_tracker(tmp_path):
    _, action_set = _collector(
        _solver(),
        tmp_path,
        time_in_between=0.5,
        black_holes=[(0.0, 0.0, 0.0, 2.0)],
        lmax=6,
        follow=True,
        retry=True,
        output_path="out",
    )
    code = _flat(action_set.get_body_of_unprepareTraversal())
    assert ".blackHoles = {{0.0, 0.0, 0.0, 2.0}}" in code
    assert ".interval = 0.5" in code
    assert ".search = {.lMax = 6, .supportInVolumes = 2.5}" in code
    assert ".follow = true" in code
    assert ".retry = true" in code
    assert ".async = false" in code
    assert '.outputFilePrefix = "out/horizons-CCZ4"' in code
    assert "HorizonTracker::getInstance().collect(" in code
    # A retry keeps the collector active
    assert (
        "if (not ::exagrype::horizons::RegionBuffer::getInstance().retryRequested())"
        " { repositories::instanceOfCCZ4.finishCollectRegion(); }"
    ) in code


def test_box_starts_between_the_black_holes(tmp_path):
    plotter, action_set = _collector(
        _solver(), tmp_path, black_holes=BINARY, half_width=1.45
    )
    code = _flat(action_set.get_body_of_prepareTraversal())
    assert "initialiseBox( {0.0, 0.0, 0.0}, 1.45 )" in code
    assert ".supportInVolumes = 3.6" in _flat(
        action_set.get_body_of_unprepareTraversal()
    )
    assert plotter.output_file_prefix() == "./horizons-CCZ4"


@pytest.mark.parametrize(
    "arguments",
    [
        {"black_holes": []},
        {"black_holes": [(0.0, 0.0, 1.0)]},
        {"black_holes": [(float(i), 0.0, 0.0, 1.0) for i in range(5)]},
        {"lmax": 0},
        {"time_in_between": 0.0},
        {"retry": True, "black_holes": BINARY},
        {"retry": True, "async_search": True},
        {"half_width": 0.0},
        {"half_width": -1.0},
        {"half_width": float("inf")},
        {"centre": (0.0, 0.0)},
        {"centre": (0.0, float("nan"), 0.0)},
        {"black_holes": [(0.0, 0.0, 0.0, 0.0)]},
        {"black_holes": [(float("nan"), 0.0, 0.0, 1.0)]},
        {"max_half_width": float("nan")},
        {"max_half_width": 0.0},
    ],
)
def test_invalid_arguments_are_rejected(arguments):
    with pytest.raises(ValueError):
        exagrype.api.CollectRegion(_solver(), **arguments)


def test_unbounded_half_width_compiles(tmp_path):
    # repr(float("inf")) is inf, which is no C++ literal
    _, action_set = _collector(
        _solver(), tmp_path, auto_size=True, max_half_width=float("inf")
    )
    code = _flat(action_set.get_body_of_unprepareTraversal())
    assert ".maxHalfWidth = std::numeric_limits<double>::infinity()" in code
    assert "#include <limits>" in action_set.get_includes()


def test_one_collector_per_project(tmp_path):
    project = types.SimpleNamespace(periodic_BC=[False] * 3)
    _collector(_solver(), tmp_path, project=project)
    with pytest.raises(ValueError):
        _collector(_solver(), tmp_path, project=project, filename="other")
