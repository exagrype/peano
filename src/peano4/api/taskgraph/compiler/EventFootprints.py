# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
"""!

Which data an event of a task uses, and whether two tasks can share a traversal if their data dependencies are tasks

The task graph assembly with concatenation
(@ref peano4.api.taskgraph.compiler.TaskGraphAssembly) realises the data
dependencies between tasks by task dependencies. This module decides which
dependencies it can realise within one mesh traversal. See
@ref src/peano4/api/taskgraph/adrs/0004-concatenation-realises-data-dependencies-in-one-traversal.md

"""
import dataclasses
import re
from typing import Dict, FrozenSet, List, Optional, Tuple

from peano4.api.solversteps.ActionSet import ActionSet

from ..Task import Task
from .ValidateTaskGraph import EVENTS_OF_OPERATIONS, events_of_action_set

VERTEX = "vertex"
FACE = "face"
CELL = "cell"
GLOBAL = "global"

ENTITY_OF_OPERATION: Dict[str, str] = {
    ActionSet.OPERATION_TOUCH_VERTEX_FIRST_TIME: VERTEX,
    ActionSet.OPERATION_TOUCH_VERTEX_LAST_TIME: VERTEX,
    ActionSet.OPERATION_CREATE_PERSISTENT_VERTEX: VERTEX,
    ActionSet.OPERATION_DESTROY_PERSISTENT_VERTEX: VERTEX,
    ActionSet.OPERATION_CREATE_HANGING_VERTEX: VERTEX,
    ActionSet.OPERATION_DESTROY_HANGING_VERTEX: VERTEX,
    ActionSet.OPERATION_TOUCH_FACE_FIRST_TIME: FACE,
    ActionSet.OPERATION_TOUCH_FACE_LAST_TIME: FACE,
    ActionSet.OPERATION_CREATE_PERSISTENT_FACE: FACE,
    ActionSet.OPERATION_DESTROY_PERSISTENT_FACE: FACE,
    ActionSet.OPERATION_CREATE_HANGING_FACE: FACE,
    ActionSet.OPERATION_DESTROY_HANGING_FACE: FACE,
    ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME: CELL,
    ActionSet.OPERATION_TOUCH_CELL_LAST_TIME: CELL,
    ActionSet.OPERATION_CREATE_CELL: CELL,
    ActionSet.OPERATION_DESTROY_CELL: CELL,
}
"""! The entity an event acts on. All other events act on the traversal as a whole (GLOBAL)."""

TOUCH_OPERATIONS = (
    ActionSet.OPERATION_TOUCH_VERTEX_FIRST_TIME,
    ActionSet.OPERATION_TOUCH_VERTEX_LAST_TIME,
    ActionSet.OPERATION_TOUCH_FACE_FIRST_TIME,
    ActionSet.OPERATION_TOUCH_FACE_LAST_TIME,
    ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME,
    ActionSet.OPERATION_TOUCH_CELL_LAST_TIME,
)
"""! The events which the task graph assembly spawns as tasks"""

LOWER_ENTITIES = {CELL: (FACE, VERTEX), FACE: (VERTEX,), VERTEX: ()}
"""! The entities whose first tasks the tasks of an entity depend on"""

_FIRST_EVENTS = {
    Task.TraversalEvent.VERTEX_FIRST,
    Task.TraversalEvent.FACE_FIRST,
    Task.TraversalEvent.CELL_FIRST,
}

_ACCESSORS = {
    CELL: (("fineGridCell",), ("coarseGridCell",)),
    FACE: (("fineGridFace", "fineGridFaces"), ("coarseGridFaces",)),
    VERTEX: (("fineGridVertex", "fineGridVertices"), ("coarseGridVertices",)),
}


@dataclasses.dataclass(frozen=True)
class DataUse:
    """!

    One submodel which an event uses

    @param kind: str
      CELL, FACE or VERTEX: where the submodel lives.

    @param coarse: bool
      True if the event accesses the submodel of the coarse mesh.

    """

    kind: str
    submodel: object
    coarse: bool
    reads: bool
    writes: bool


@dataclasses.dataclass(frozen=True)
class EventUse:
    """!

    One event of one action set of a task with the data it uses

    @param in_task: bool
      True if the event runs in a task which the producer spawns, False if
      it runs on the main thread when Peano invokes the event.

    """

    operation: str
    event: "Task.TraversalEvent"
    entity: str
    in_task: bool
    data: Tuple[DataUse, ...]


def _reads_and_writes(access: "Task.DataAccess") -> Tuple[bool, bool]:
    Access = Task.DataAccess
    if access == Access.READ_AND_DISCARD:
        return True, False
    if access == Access.WRITE:
        return False, True
    return True, True


def _submodels(task: Task):
    for kind, data, accesses in (
        (CELL, task.cell_data, task.cell_data_access),
        (FACE, task.face_data, task.face_data_access),
        (VERTEX, task.vertex_data, task.vertex_data_access),
    ):
        for submodel in data:
            yield kind, submodel, accesses[submodel]


def _code_of(action_set, operation: str) -> str:
    code = action_set.get_implementation_of_operation(operation)
    if operation in TOUCH_OPERATIONS or operation in ENTITY_OF_OPERATION:
        code += "\n" + str(action_set.get_guard_of_operation(operation) or "")
    return code


def data_used_by(task: Task, code: str) -> Tuple[DataUse, ...]:
    """!

    The submodels of the task which a code snippet names

    A snippet which names none of the task's submodels although the task
    declares data is assumed to use all of them, also on the coarse mesh.

    """
    result = []
    for kind, submodel, access in _submodels(task):
        reads, writes = _reads_and_writes(access)
        fine_accessors, coarse_accessors = _ACCESSORS[kind]
        for accessors, coarse in ((fine_accessors, False), (coarse_accessors, True)):
            if any(
                re.search(rf"\b{accessor}{re.escape(submodel.name)}\b", code)
                for accessor in accessors
            ):
                result.append(DataUse(kind, submodel, coarse, reads, writes))
    if not result:
        for kind, submodel, access in _submodels(task):
            reads, writes = _reads_and_writes(access)
            result.append(DataUse(kind, submodel, False, reads, writes))
            result.append(DataUse(kind, submodel, True, reads, writes))
    return tuple(result)


def event_uses(task: Task, spawnable, is_split: bool) -> List[EventUse]:
    """!

    The events of all action sets of the task with the data they use

    @param task: peano4.api.taskgraph.Task
      The original task, i.e. its action sets are not wrapped.

    @param spawnable: callable
      Predicate on an action set: does the assembly spawn its touch events
      as tasks?

    @param is_split: bool
      Is the task split into producer and consumer? Otherwise, all its
      events run on the main thread.

    """
    result = []
    for action_set in task.action_sets:
        original = getattr(action_set, "action_set", action_set)
        for operation in events_of_action_set(original):
            event = EVENTS_OF_OPERATIONS[operation]
            entity = ENTITY_OF_OPERATION.get(operation, GLOBAL)
            in_task = (
                is_split and operation in TOUCH_OPERATIONS and spawnable(original)
            )
            data = () if entity == GLOBAL else data_used_by(task, _code_of(original, operation))
            result.append(EventUse(operation, event, entity, in_task, data))
    return result


def _conflicts(earlier: EventUse, later: EventUse) -> List[Tuple[DataUse, DataUse]]:
    return [
        (a, b)
        for a in earlier.data
        for b in later.data
        if a.submodel is b.submodel and (a.writes or b.writes)
    ]


@dataclasses.dataclass
class Verdict:
    """!

    Can a task Y share a traversal with its ancestor X?

    @param compatible: bool
      True if all data dependencies of Y on X can be realised by task
      dependencies within one traversal.

    @param around: set of str
      FACE and/or VERTEX: The last tasks of Y on these entities have to
      wait for the cell tasks of X around them.

    @param reason: str
      Why not, if not compatible.

    @param order: str or None
      FORWARD if Y has to follow X in the action sets of a shared traversal, BACKWARD if
      it has to precede X, None if the order does not matter. Peano invokes the action
      sets in their order in the first events and in reverse order in the last events, i.e.
      a conflict in the same first event needs FORWARD, one in the same last event BACKWARD.

    """

    compatible: bool
    around: FrozenSet[str] = frozenset()
    reason: str = ""
    order: Optional[str] = None


FORWARD = "forward"
BACKWARD = "backward"


def _expressible(x: EventUse, y: EventUse, use_x: DataUse, use_y: DataUse) -> Tuple[bool, Optional[str]]:
    """!

    Can the dependency of event y of the later task on event x of the earlier one be a task dependency within one traversal?

    @return (bool, str or None)
      Whether it can, and the entity whose last task has to wait for the cells around it (or None).

    """
    if not x.in_task:
        # X has run on the main thread before Y's event is invoked
        return x.event < y.event, None
    if not y.in_task:
        # Y runs on the main thread, i.e. it does not wait for the task of X
        return False, None
    if use_x.coarse or use_y.coarse:
        return False, None
    kind = use_x.kind
    if x.entity == y.entity == kind:
        # Tasks of one entity follow each other. Within the same event, the order of the
        # action sets in the traversal matters (order_within_event())
        return x.event <= y.event, None
    if x.entity == kind and x.event in _FIRST_EVENTS and kind in LOWER_ENTITIES[y.entity]:
        # The tasks of an entity wait for the first tasks of its faces and vertices
        return True, None
    if (
        x.entity == CELL
        and y.entity == kind
        and kind in (FACE, VERTEX)
        and y.event not in _FIRST_EVENTS
    ):
        # The last task of a face or vertex waits for the cells around it
        return True, kind
    return False, None


def compare(x_uses: List[EventUse], y_uses: List[EventUse]) -> Verdict:
    """!

    Decide whether a task Y can share a traversal with its ancestor X

    See @ref src/peano4/api/taskgraph/adrs/0004-concatenation-realises-data-dependencies-in-one-traversal.md

    """
    around = set()
    orders = set()
    for x in x_uses:
        for y in y_uses:
            if x.entity == GLOBAL or y.entity == GLOBAL:
                continue
            for use_x, use_y in _conflicts(x, y):
                ok, wait_around = _expressible(x, y, use_x, use_y)
                if not ok:
                    return Verdict(
                        False,
                        reason=f"{y.operation} uses {use_y.submodel.name} after {x.operation}",
                    )
                if wait_around is not None:
                    around.add(wait_around)
                if x.event == y.event:
                    orders.add(FORWARD if x.event in _FIRST_EVENTS else BACKWARD)
    if len(orders) > 1:
        return Verdict(
            False,
            reason="the tasks conflict in a first and in a last event, i.e. no order of their action sets fits",
        )
    return Verdict(True, frozenset(around), order=next(iter(orders), None))


def face_or_vertex_conflict(x_uses: List[EventUse], y_uses: List[EventUse]) -> bool:
    """! True if two tasks use a face or vertex submodel and one of them writes it"""
    for x in x_uses:
        for y in y_uses:
            if any(
                use_x.kind in (FACE, VERTEX) for use_x, _ in _conflicts(x, y)
            ):
                return True
    return False


def main_thread_conflict(x_uses: List[EventUse], y_uses: List[EventUse]) -> bool:
    """!

    True if a main-thread event of Y uses data of X in a way which requires X's tasks to have finished

    """
    for x in x_uses:
        for y in y_uses:
            if y.in_task or x.entity == GLOBAL or y.entity == GLOBAL:
                continue
            if not x.in_task:
                continue
            if _conflicts(x, y):
                return True
    return False
