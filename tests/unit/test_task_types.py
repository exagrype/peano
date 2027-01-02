# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
"""!

Spawned tasks get a task type of their own if they can use stateless PDE terms

@see src/peano4/api/taskgraph/adrs/0006-stateless-tasks-get-a-task-type.md

"""
import pytest

import exahype2.api
from peano4.api.solversteps.ActionSet import ActionSet
from peano4.api.taskgraph.compiler.SpawnCellTaskActionSet import SpawnCellTaskActionSet
from peano4.api.taskgraph.compiler.SpawnWithinTraversalAndThenWaitActionSet import (
    SpawnWithinTraversalAndThenWaitActionSet,
)
from peano4.api.taskgraph.compiler.TaskType import task_type_of_spawned_task

DONT_FUSE = "tarch::multicore::Task::DontFuse"
OPERATION = ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME


class _ActionSet(ActionSet):
    def __init__(self, condition=None):
        super().__init__()
        self.condition = condition

    def get_stateless_task_condition(self):
        return self.condition

    def get_task_type_name(self):
        return "Solver::Probe"

    def get_action_set_name(self):
        return "probe"

    def get_body_of_operation(self, operation_name):
        return "x = 1;" if operation_name == OPERATION else ""

    def get_constructor_body(self):
        return ""

    def get_destructor_body(self):
        return ""

    def get_body_of_prepareTraversal(self):
        return ""

    def get_body_of_unprepareTraversal(self):
        return ""

    def user_should_modify_template(self):
        return False


def _solver(*stateless_variants, stateful=("flux",)):
    solver = exahype2.api.Solver("Probe", {"Q": 1})
    classes = {
        "flux": exahype2.api.Flux,
        "maxEigenvalue": exahype2.api.MaxEigenvalue,
    }
    for name in stateful:
        solver.add_pde_term(classes[name](implementation=""))
    for name in stateless_variants:
        solver.add_pde_term(classes[name](stateless=True, implementation=""))
    return solver


def test_condition_asks_the_solver_if_all_terms_have_a_stateless_variant():
    solver = _solver("flux", "maxEigenvalue", stateful=())
    condition = solver.get_stateless_task_condition(("flux", "maxEigenvalue"))
    assert "cellCanUseStatelessPDETerms(" in condition


@pytest.mark.parametrize(
    "solver",
    [
        _solver(),
        _solver("maxEigenvalue"),
    ],
    ids=["stateful", "one term without stateless variant"],
)
def test_no_condition_if_a_term_lacks_a_stateless_variant(solver):
    assert solver.get_stateless_task_condition(("flux", "maxEigenvalue")) is None


def test_no_condition_for_tasks_without_pde_terms():
    solver = _solver("flux", stateful=())
    assert solver.get_stateless_task_condition(()) is None
    assert solver.get_stateless_task_condition(("volumetricSource",)) is None


def test_task_is_not_fused_without_condition():
    assert task_type_of_spawned_task(_ActionSet(), OPERATION) == ("", DONT_FUSE)


def test_task_type_depends_on_the_condition():
    statements, task_type = task_type_of_spawned_task(_ActionSet("isOk()"), OPERATION)
    assert f'getTaskType("Solver::Probe::{OPERATION}")' in statements
    assert f"isOk() ? statelessTaskType : {DONT_FUSE}" in statements
    assert task_type == "taskType"


@pytest.mark.parametrize("condition", [None, "isOk()"])
def test_wrappers_spawn_with_the_task_type(condition):
    wrappers = [
        SpawnCellTaskActionSet(
            _ActionSet(condition), "Labels", "first", "last", "children", None, None
        ),
        SpawnWithinTraversalAndThenWaitActionSet(
            _ActionSet(condition), "Labels", []
        ),
    ]
    for wrapper in wrappers:
        code = wrapper.get_implementation_of_operation(OPERATION)
        expected = DONT_FUSE if condition is None else "        taskType,"
        assert expected in code
        assert ("getTaskType" in code) == (condition is not None)
