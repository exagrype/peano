import inspect
import re
import types

import pytest

import peano4.api
import peano4.api.solversteps
import peano4.api.taskgraph

import exahype2.api
import exagrype.api
import toolbox.blockstructured.api


def _solver(quantities=None, sigma=8.0, rk_order=2, **options):
    solver = exagrype.api.FOCCZ4Solver("CCZ4")
    solver.numerical_scheme = exagrype.api.FD4WithKODissipation(
        solver,
        patch_size=5,
        rk_order=rk_order,
        kreiss_oliger_sigma=sigma,
        quantities=quantities,
        **options,
    )
    return solver


def _construct_time_step(solver, directory):
    """!
    Let the scheme construct the time step without the realisation of the
    solver, which registers the kernel terms first
    """
    solver._register_kernel_terms()
    exahype2_project = types.SimpleNamespace(
        periodic_BC=[True, True, True], _dimensions=3
    )
    peano_project = peano4.api.Project(["probe"], "probe", str(directory))
    time_step = peano4.api.taskgraph.Graph()
    solver.numerical_scheme.construct_output(exahype2_project, peano_project, time_step)
    return {task.name: task for task in time_step.tasks}


def _body(action_set):
    return action_set.get_body_of_operation(
        peano4.api.solversteps.ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME
    )


def test_scheme_widens_halo_to_three():
    solver = _solver()
    assert solver.numerical_scheme.overlap == 3
    assert solver._patch_with_halo.dim == (11, 11, 11)
    assert solver._patch_overlap_current_time_step.dim == (6, 5, 5)


def test_plain_fd4_keeps_halo_of_two():
    solver = exagrype.api.FOCCZ4Solver("CCZ4")
    scheme = exahype2.api.rkfd4.CentralDifferencesWithRungeKutta(
        solver, patch_size=5, rk_order=2
    )
    assert scheme.overlap == 2
    assert not hasattr(scheme, "kreiss_oliger_sigma")


def test_volume_size_bounds_reach_the_scheme():
    """!
    The scheme did not pass the volume size bounds to its base class, so a
    refinement criterion of the solver refined the mesh again in every time
    step until the run ran out of memory
    """
    solver = exagrype.api.FOCCZ4Solver("CCZ4")
    scheme = exagrype.api.FD4WithKODissipation(
        solver,
        patch_size=5,
        rk_order=2,
        kreiss_oliger_sigma=8.0,
        min_volume_size=0.1,
        max_volume_size=0.3,
    )
    assert scheme.min_volume_size == 0.1
    assert scheme.max_volume_size == 0.3


def test_inverted_volume_size_bounds_are_rejected():
    """!
    With the bounds forwarded, the base class checks them as for plain FD4
    """
    solver = exagrype.api.FOCCZ4Solver("CCZ4")
    with pytest.raises(AssertionError):
        exagrype.api.FD4WithKODissipation(
            solver,
            patch_size=5,
            rk_order=2,
            kreiss_oliger_sigma=8.0,
            min_volume_size=0.3,
            max_volume_size=0.1,
        )


def test_scheme_takes_every_parameter_of_plain_fd4():
    """!
    The scheme passes its parameters on to its base class one by one, so a
    parameter that the base class gains later has to be added here as well
    """
    plain = inspect.signature(
        exahype2.api.rkfd4.CentralDifferencesWithRungeKutta.__init__
    ).parameters
    with_dissipation = inspect.signature(
        exagrype.api.FD4WithKODissipation.__init__
    ).parameters
    assert [name for name in plain if name not in with_dissipation] == []
    for name in plain:
        assert with_dissipation[name].default == plain[name].default, name


def test_interpolation_of_hanging_faces_reaches_the_time_step(tmp_path):
    Interpolate = toolbox.blockstructured.api.InterpolateHangingFaces
    solver = _solver(interpolation=Interpolate.Scheme.PiecewiseConstant)
    tasks = _construct_time_step(solver, tmp_path)
    interpolations = [
        action_set
        for task in tasks.values()
        for action_set in task.action_sets
        if isinstance(action_set, Interpolate)
    ]
    assert len(interpolations) == 2  # One per Runge-Kutta stage
    for interpolation in interpolations:
        assert interpolation.scheme == Interpolate.Scheme.PiecewiseConstant


def test_restriction_of_hanging_faces_reaches_the_time_step(tmp_path):
    """!
    Injection supports a halo of one only, so the restriction rejects it for
    the halo of three of this scheme, instead of averaging silently
    """
    solver = _solver(
        restriction=toolbox.blockstructured.api.RestrictHangingFaces.Scheme.Inject
    )
    with pytest.raises(AssertionError, match="Injection supports an overlap of one"):
        _construct_time_step(solver, tmp_path)


def test_dissipation_applies_to_all_unknowns_by_default():
    solver = _solver()
    assert solver.numerical_scheme.dissipative_quantities == list(range(58))


def test_quantities_accept_names_and_indices():
    solver = _solver(quantities=["lapse", "G", 57, 0])
    assert solver.numerical_scheme.dissipative_quantities == [0, 1, 2, 3, 4, 5, 16, 57]


@pytest.mark.parametrize("quantities", [["lapsee"], ["K0"], [58], [-1], [1.5], []])
def test_invalid_quantities_are_rejected(quantities):
    with pytest.raises((ValueError, TypeError)):
        _solver(quantities=quantities)


def test_negative_sigma_is_rejected():
    with pytest.raises(ValueError):
        _solver(sigma=-1.0)


def test_dissipation_runs_after_right_hand_side_in_each_stage(tmp_path):
    solver = _solver(quantities=["lapse", "phi"], rk_order=2)
    tasks = _construct_time_step(solver, tmp_path)
    for stage in range(2):
        evaluation = tasks[f"CCZ4_Evaluate Runge-Kutta right hand side stage {stage}"]
        dissipation = tasks[f"CCZ4_Add Kreiss-Oliger dissipation stage {stage}"]
        assert [type(a) for a in evaluation.action_sets] == [
            exahype2.api.rkfd4.actionsets.EvaluateRungeKuttaRightHandSide
        ]
        assert [type(a) for a in dissipation.action_sets] == [
            exagrype.api.actionsets.AddKreissOligerDissipation
        ]
        assert dissipation.dependencies == [evaluation]
        body = _body(dissipation.action_sets[0])
        assert "::exagrype::ccz4::addKreissOligerDissipation(" in body
        assert "constexpr int dissipativeQuantities[] = { 16, 24 };" in body
        # Estimate slot of the stage: stage * 58 unknowns * 5^3 grid cells
        assert f"fineGridCellCCZ4QRhsEstimates.value + {stage * 58 * 125}," in body
        assert "    3,\n" in body
        assert "    8.0,\n" in body


def test_kernel_call_takes_no_dissipation_argument(tmp_path):
    solver = _solver()
    _construct_time_step(solver, tmp_path)
    # dslhype2 builds the halo of the scheme into the kernel (as H), i.e. the call
    # has no template arguments. The functors follow patchData directly.
    assert solver.numerical_scheme.overlap == 3
    assert re.search(r"\(\n    patchData,\n\s*\[&\]\(", solver.single_task_kernel_call)
