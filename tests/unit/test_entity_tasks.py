"""!Tests of the specialised tasks CellTask, FaceTask and VertexTask."""

import pytest

import exahype2.api
import peano4.api

from peano4.api.solversteps.ActionSet import ActionSet
from peano4.api.taskgraph import (
    CellTask,
    FaceTask,
    FusedLoopBody,
    LoopBody,
    Task,
    VertexTask,
)
from peano4.api.taskgraph.compiler.CreateTask import code_to_create_task
from peano4.api.taskgraph.compiler.ValidateTaskGraph import derive_marks_and_events


def _body(name="Probe", **kwargs):
    return LoopBody(name, code="work();", **kwargs)


CASES = [
    (
        CellTask,
        Task.GridEntity.CELL,
        ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME,
        ActionSet.OPERATION_TOUCH_CELL_LAST_TIME,
    ),
    (
        FaceTask,
        Task.GridEntity.FACE,
        ActionSet.OPERATION_TOUCH_FACE_FIRST_TIME,
        ActionSet.OPERATION_TOUCH_FACE_LAST_TIME,
    ),
    (
        VertexTask,
        Task.GridEntity.VERTEX,
        ActionSet.OPERATION_TOUCH_VERTEX_FIRST_TIME,
        ActionSet.OPERATION_TOUCH_VERTEX_LAST_TIME,
    ),
]


@pytest.mark.parametrize("task_class, entity, first, last", CASES)
def test_bodies_run_in_the_touch_events_of_the_entity(task_class, entity, first, last):
    task = task_class("Probe", touch_first_time=_body(guard="marker.x()(0)>0"))
    [action_set] = task.action_sets
    assert task.entity == entity
    assert action_set.get_body_of_operation(first) == "work();"
    assert action_set.get_guard_of_operation(first) == "marker.x()(0)>0"
    assert action_set.get_body_of_operation(last) == ""

    task.touch_last_time = _body()
    assert task.action_sets == [action_set]
    assert action_set.get_body_of_operation(last) == "work();"
    assert derive_marks_and_events(task.action_sets)[0] == entity
    assert len(task.events) == 2


@pytest.mark.parametrize("task_class, entity, first, last", CASES)
def test_task_without_bodies(task_class, entity, first, last):
    task = task_class("Probe")
    assert task.action_sets == []
    assert task.entity == entity


@pytest.mark.parametrize("task_class, entity, first, last", CASES)
def test_task_takes_no_action_sets(task_class, entity, first, last):
    with pytest.raises(TypeError):
        task_class("Probe").add_action_set(ActionSet())


def test_tasks_are_stateless_only_if_all_bodies_are():
    class Stateless(LoopBody):
        def __init__(self, condition):
            super().__init__("Probe", code="work();")
            self.condition = condition

        def get_stateless_task_condition(self):
            return self.condition

    task = CellTask("Probe", Stateless("a"), Stateless("a"))
    assert task.action_sets[0].get_stateless_task_condition() == "a"
    task.touch_last_time = Stateless("b")
    assert task.action_sets[0].get_stateless_task_condition() == "(a) and (b)"
    task.touch_last_time = Stateless(None)
    assert task.action_sets[0].get_stateless_task_condition() is None


def test_fused_body_is_handed_to_the_spawned_task():
    task = CellTask("Probe", touch_first_time=_body())
    [action_set] = task.action_sets
    operation = ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME

    statements, code = code_to_create_task(action_set, operation, "taskType", "=")
    assert statements == ""
    assert "FusedArgument" not in code

    task.fused_touch_first_time = FusedLoopBody(
        argument_members="int cell;",
        argument_initialisation="argument.cell = 1;",
        code="processAll(arguments, targetDevice);",
        includes='#include "Probe.h"\n',
    )
    statements, code = code_to_create_task(action_set, operation, "taskType", "=")
    assert "int cell;" in statements
    assert "argument.cell = 1;" in statements
    assert "work();" in code
    assert "processAll(arguments, targetDevice);" in code
    assert '#include "Probe.h"' in action_set.get_includes()
    assert "#include <memory>" in action_set.get_includes()


@pytest.mark.parametrize("stateless", [True, False])
def test_only_stateless_initial_conditions_have_a_device_branch(stateless):
    solver = exahype2.api.Solver("Probe", 2)
    solver.add_pde_term(
        exahype2.api.InitPointWisely(implementation="Q[0] = 0.0;", stateless=stateless)
    )
    action_set = exahype2.api.fv.actionsets.InitialCondition(solver, "true")
    body = action_set.get_body_of_operation(
        peano4.api.solversteps.ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME
    )
    assert ("OMPUnifiedSharedMemory" in body) == stateless
    assert "initPointWisely(x, I)" in body
