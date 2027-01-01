# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
import copy
import re
from typing import Dict, List, Optional, Tuple

import dastgen2

import peano4.api
import peano4.api.datamodel
import peano4.api.solversteps

from ..Graph import Graph
from ..Task import Task
from . import FuseSteps
from . import Sequential
from .CellTaskProducerConsumer import (
    _generator_name,
    _is_held_via_smart_pointer,
    _non_static_attribute_names,
    _SMART_POINTER_HINT,
)
from .SpawnTaskActionSet import (
    CELL,
    ENTITIES,
    FACE,
    SPECS,
    VERTEX,
    EntityAttributes,
    SpawnTaskActionSet,
)
from .ValidateTaskGraph import (
    derive_marks_and_events,
    validate,
)
from .WaitForTasksActionSet import WaitForTasksActionSet
from .TaskAssemblyBarrierActionSet import TaskAssemblyBarrierActionSet
from . import EventFootprints

PRODUCER_SUFFIX = " Producer"
CONSUMER_SUFFIX = " Consumer"
"""! Appended to the name of a task which is split """


def translate_with_sequential(
    graph: Graph,
    identifier: str,
    peano_project: "peano4.api.Project",
) -> List["peano4.api.solversteps.Step"]:
    """!

    Split every task into producer and consumer, spawn all six touch events as tasks, and map each task onto its own mesh traversal

    You can use this task graph compiler in your ExaHyPE 2 project through

    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    project.compiler = peano4.api.taskgraph.compiler.TaskGraphAssembly.translate_with_sequential
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    See @ref peano4.api.taskgraph.compiler.TaskGraphAssembly._translate()

    """
    return _translate(graph, identifier, peano_project, use_fusion=False)


def translate_with_fusion(
    graph: Graph,
    identifier: str,
    peano_project: "peano4.api.Project",
) -> List["peano4.api.solversteps.Step"]:
    """!

    Split every task into producer and consumer, spawn all six touch events as tasks, and fuse tasks into as few mesh traversals as possible

    You can use this task graph compiler in your ExaHyPE 2 project through

    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    project.compiler = peano4.api.taskgraph.compiler.TaskGraphAssembly.translate_with_fusion
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    The rewritten graph is handed over to @ref peano4.api.taskgraph.compiler.FuseSteps.translate(),
    which never fuses a producer with its consumer. See
    @ref peano4.api.taskgraph.compiler.TaskGraphAssembly._translate()

    """
    return _translate(graph, identifier, peano_project, use_fusion=True)


def translate_with_concatenation_and_sequential(
    graph: Graph,
    identifier: str,
    peano_project: "peano4.api.Project",
) -> List["peano4.api.solversteps.Step"]:
    """!

    Like translate_with_sequential(), but remove consumers whose wait can be a task dependency

    See @ref peano4.api.taskgraph.compiler.TaskGraphAssembly._translate() on concatenation.

    """
    return _translate(
        graph, identifier, peano_project, use_fusion=False, concatenate=True
    )


def translate_with_concatenation_and_fusion(
    graph: Graph,
    identifier: str,
    peano_project: "peano4.api.Project",
) -> List["peano4.api.solversteps.Step"]:
    """!

    Like translate_with_fusion(), but remove consumers whose wait can be a task dependency

    See @ref peano4.api.taskgraph.compiler.TaskGraphAssembly._translate() on concatenation.

    """
    return _translate(
        graph, identifier, peano_project, use_fusion=True, concatenate=True
    )


def _translate(
    graph: Graph,
    identifier: str,
    peano_project: "peano4.api.Project",
    use_fusion: bool,
    concatenate: bool = False,
) -> List["peano4.api.solversteps.Step"]:
    """!

    Task graph compiler which assembles the task graph of a mesh traversal dynamically (work in progress)

    Do not use this routine directly. Pick
    @ref peano4.api.taskgraph.compiler.TaskGraphAssembly.translate_with_sequential()
    or
    @ref peano4.api.taskgraph.compiler.TaskGraphAssembly.translate_with_fusion()
    instead.

    ## Producer and consumer

    Every task which acts on the mesh (it has events besides the global ones)
    is replaced by two tasks, unless the task opts out
    (@ref peano4.api.taskgraph.Task.Task.may_spawn_background_tasks is False), repeats, or holds action sets which the user
    has to modify. The producer holds the original action sets. Its
    non-empty touchVertexFirstTime(), touchVertexLastTime(), touchFaceFirstTime(),
    touchFaceLastTime(), touchCellFirstTime() and touchCellLastTime() events
    become tasks
    (@ref peano4.api.taskgraph.compiler.SpawnTaskActionSet.SpawnTaskActionSet).
    The consumer visits the entities in a mesh traversal of its own and waits for
    the tasks
    (@ref peano4.api.taskgraph.compiler.WaitForTasksActionSet.WaitForTasksActionSet).
    Tasks depending on the original task depend on the consumer. Producer and
    consumer are never fused. If a task has an action set which has to run on the main thread but acts in a
    touch event, the task is not split and the compiler writes a warning.

    The producer inherits the events of the original action sets, i.e. the
    fusion works with the events which the task graph states. The barriers
    which the producer adds (endTraversal, unprepareTraversal) do not alter
    them.

    ## Task numbers

    The compiler adds up to three data types to the data model: One for the
    vertices, one for the faces and one for the cells (<identifier>_VertexTaskLabels,
    <identifier>_FaceTaskLabels, <identifier>_CellTaskLabels). They hold, per
    wrapped action set and entity, two task numbers: One for the touch...FirstTime()
    task and one for the touch...LastTime() task. The two are independent, i.e.
    an action set might have only one of them. The labels are used by the
    steps that hold producers (WRITE) or consumers (READ_AND_DISCARD),
    or both (READ_AND_WRITE). They are
    added to the steps after the fusion, i.e. the face and vertex labels never keep the
    fusion from putting two producers into one traversal.

    ## Dependencies

    All of them follow from the order of the events within a traversal. See
    @ref peano4::datamanagement::taskassembly for a description.

    ## Concatenation

    The consumer of task A waits for the tasks of A. With concatenation, the consumer disappears
    if this wait can be a dependency: The task numbers of A stay in the task labels, and the
    tasks of the followers of A depend on them. A consumer is removed unless a follower of A
    is a mesh task which is not split (it runs on the main thread and would not wait). Several
    followers are fine. If a main-thread event of a later task uses data of A, the two never share
    a traversal, and the traversal of A ends with a barrier.

    Concatenation decides per pair of tasks whether their data dependencies can be task
    dependencies within one traversal
    (@ref peano4.api.taskgraph.compiler.EventFootprints.compare()). Where they can, the
    fusion sees producers without first or last event and without the face and vertex data
    which only such pairs share. The original data are restored once the steps exist. Within
    a traversal, a task never waits for a task whose event comes later, and the last tasks of
    faces and vertices wait for the cell tasks of earlier tasks around them. Instead of consumer
    traversals, barriers (@ref peano4.api.taskgraph.compiler.TaskAssemblyBarrierActionSet)
    wait for all tasks in endTraversal(): in the last traversal of the graph, and wherever face or
    vertex tasks run, face or vertex data are used by later traversals, or global tasks follow.
    Labels which no later traversal loads are TEMPORARY. See
    @ref src/peano4/api/taskgraph/adrs/0004-concatenation-realises-data-dependencies-in-one-traversal.md

    The tasks of a time step then form one task graph over as few mesh traversals as the event
    order permits, e.g. one for the explicit Finite Volume time step.

    @param graph: peano4.api.taskgraph.Graph
      The task graph to compile. Assumed to be acyclic.

    @param identifier: str
      @ref peano4.api.taskgraph.compiler.FuseSteps.translate()

    @param peano_project: peano4.api.Project
      Project the task labels are added to. If None, the labels are created
      but not added to any project (unit tests).

    @param use_fusion: bool
      If True, hand the rewritten graph over to FuseSteps, otherwise to
      Sequential.

    @param concatenate: bool
      See the section on concatenation.

    @return [peano4.api.solversteps.Step]
      @ref peano4.api.taskgraph.compiler.FuseSteps.translate()

    """
    validate(graph)
    graph = _merge_tasks_sharing_temporary_data(graph)
    assembly = _Assembly(graph, identifier, concatenate)
    assembly.build()

    if peano_project is not None:
        for kind, labels in assembly.labels.items():
            if assembly.has_attributes[kind]:
                {
                    VERTEX: peano_project.datamodel.add_vertex,
                    FACE: peano_project.datamodel.add_face,
                    CELL: peano_project.datamodel.add_cell,
                }[kind](labels)

    non_fusable_task_pairs = assembly.producer_consumer_pairs + assembly.hazard_pairs
    if use_fusion:
        steps = FuseSteps.translate(
            assembly.result, identifier, peano_project, non_fusable_task_pairs
        )
    else:
        steps = Sequential.translate(assembly.result, identifier, peano_project)
    assembly.order_action_sets(steps)
    assembly.restore_hidden_data(steps)
    assembly.add_labels_to_steps(steps)
    assembly.tell_wrappers_their_traversals(steps)
    assembly.add_barriers(steps)
    return steps


class _ProducerTask(Task):
    """!

    A task whose action sets are wrapped, but whose events are the ones of the original action sets

    The wrappers reset the arrays of the entities in the first touch of every entity, and thus
    seem to act in events in which the original action set does nothing. The fusion would
    treat the producer as if it acted in these events, too, and not fuse it with the tasks
    that it can be fused with.

    With concatenation, the first and the last event can be narrowed: A producer
    which only depends on tasks that it can share a traversal with
    (@ref peano4.api.taskgraph.compiler.EventFootprints.compare()) has no first event as far as
    the fusion is concerned, and one which only has such followers has no last event.

    """

    narrow_first = False
    narrow_last = False

    @property
    def first_event(self):
        return None if self.narrow_first else Task.first_event.fget(self)

    @property
    def last_event(self):
        return None if self.narrow_last else Task.last_event.fget(self)

    def _derived(self):
        key = tuple(id(action_set) for action_set in self.action_sets)
        if self._derived_cache is None or self._derived_cache[0] != key:
            originals = [
                getattr(action_set, "action_set", action_set)
                for action_set in self.action_sets
            ]
            self._derived_cache = (key, *derive_marks_and_events(originals))
        return self._derived_cache[1], self._derived_cache[2]


def _copy_task(task: Task, task_class=None) -> Task:
    """!

    Shallow copy of a task with its own lists and dictionaries, so we can alter the copy
    without touching the original graph. The action sets and the submodels are shared.

    """
    result = copy.copy(task)
    if task_class is not None:
        result.__class__ = task_class
    result.dependencies = []
    result.action_sets = list(task.action_sets)
    result.cell_data = list(task.cell_data)
    result.face_data = list(task.face_data)
    result.vertex_data = list(task.vertex_data)
    result.cell_data_access = dict(task.cell_data_access)
    result.face_data_access = dict(task.face_data_access)
    result.vertex_data_access = dict(task.vertex_data_access)
    result._derived_cache = None
    return result


_TOUCH_OPERATIONS = [
    operation
    for kind in ENTITIES
    for operation in (SPECS[kind].first_event, SPECS[kind].last_event)
]


def _touch_bodies(action_set) -> str:
    """! The bodies of the six touch events, concatenated"""
    return "\n".join(
        action_set.get_body_of_operation(operation) for operation in _TOUCH_OPERATIONS
    )


def _has_touch_body(action_set) -> bool:
    return any(
        action_set.get_body_of_operation(operation).strip() != ""
        for operation in _TOUCH_OPERATIONS
    )


def _is_spawnable(action_set) -> bool:
    """! True if one of the six touch events has a body and the action set may run in a task"""
    return (
        _has_touch_body(action_set)
        and action_set.may_run_in_background_task()
        and not action_set.user_should_modify_template()
    )


def _reason_not_to_split(task: Task) -> Optional[str]:
    """!

    Why the task is not split into producer and consumer, or None if it is split

    A task is not split silently if it does not act on the mesh, repeats, opts out, or has
    nothing to spawn. The compiler complains if an action set has to run on the main thread
    though it acts in a touch event: It would run while the tasks of the other action
    sets still run.

    """
    if task.entity.is_global or not task.entity.mesh_marks:
        return ""
    if task.may_spawn_background_tasks is False or task.has_to_repeat is not None:
        return ""
    if not any(_is_spawnable(action_set) for action_set in task.action_sets):
        return ""
    main_thread_action_sets = [
        action_set.get_action_set_name()
        for action_set in task.action_sets
        if _has_touch_body(action_set) and not _is_spawnable(action_set)
    ]
    if main_thread_action_sets:
        return (
            "the action sets "
            + ", ".join(main_thread_action_sets)
            + " have to run on the main thread but act in touch events"
        )
    return None


def _enumerators_used_by(task: Task, task_body: str) -> Tuple[List[str], List[str]]:
    """!

    Names of the vertex and face enumerators which a task body might use, as
    @ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._enumerators_used_by()

    @return ([str], [str])
      Names of the face enumerators and of the vertex enumerators.

    """
    faces = [
        f"{prefix}{submodel.name}"
        for prefix in ("fineGridFaces", "coarseGridFaces")
        for submodel in task.face_data
        if re.search(rf"\b{prefix}{submodel.name}\b", task_body)
    ]
    vertices = [
        f"{prefix}{submodel.name}"
        for prefix in ("fineGridVertices", "coarseGridVertices")
        for submodel in task.vertex_data
        if re.search(rf"\b{prefix}{submodel.name}\b", task_body)
    ]
    return faces, vertices


def _warn_about_unsafe_task(task: Task, action_set, task_body: str) -> bool:
    """!

    Issue the warnings about task bodies which might not be safe

    The tasks outlive the event. Data of the entity or the cell which is not
    held via a smart pointer is copied, and writes are lost. We do not inspect
    the code but only search the text for the names.
    @ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._warn_about_unsafe_task()

    The tasks might also use non-static attributes of the action set object,
    which Peano destroys after the traversal. We do not warn about these, but
    the wrapper waits for all tasks in endTraversal().

    @return bool
      True if the tasks use non-static attributes of the action set.

    """
    logger = peano4.api.Logger()
    description = f"action set {action_set.get_action_set_name()} of task {task.name}"
    for accessors, submodels in (
        (("fineGridCell", "coarseGridCell"), task.cell_data),
        (("fineGridFace",), task.face_data),
        (("fineGridVertex", "coarseGridVertex"), task.vertex_data),
    ):
        for accessor_name in accessors:
            for submodel in submodels:
                if re.search(
                    rf"\b{accessor_name}{submodel.name}\b", task_body
                ) and not _is_held_via_smart_pointer(submodel):
                    logger.warn_and_confirm(
                        f"The touch task of {description} might access {accessor_name}{submodel.name}. {submodel.name} is realised via the generator "
                        f"{_generator_name(submodel)}, which does not hold its data via a smart pointer. The task captures the data by value, "
                        f"i.e. it works on a copy, and all writes are lost. "
                        + _SMART_POINTER_HINT
                    )
    face_enumerators, vertex_enumerators = _enumerators_used_by(task, task_body)
    for enumerators, submodels, prefixes in (
        (face_enumerators, task.face_data, ("fineGridFaces", "coarseGridFaces")),
        (
            vertex_enumerators,
            task.vertex_data,
            ("fineGridVertices", "coarseGridVertices"),
        ),
    ):
        for submodel in submodels:
            for prefix in prefixes:
                if (
                    f"{prefix}{submodel.name}" in enumerators
                    and not _is_held_via_smart_pointer(submodel)
                ):
                    logger.warn_and_confirm(
                        f"The touch task of {description} might access {submodel.name} via {prefix}{submodel.name}. The task captures the enumerator "
                        f"as a copy of the data. {submodel.name} is realised via the generator {_generator_name(submodel)}, which does not hold its data "
                        f"via a smart pointer, i.e. the copies are deep and all writes are lost. "
                        + _SMART_POINTER_HINT
                    )
    return any(
        re.search(rf"\b{attribute_name}\b", task_body)
        for attribute_name in _non_static_attribute_names(action_set.get_attributes())
    )


MERGE_NAME_SEPARATOR = " to "
"""! Joins the names of the first and last task of two tasks that are merged, see _merge_tasks_sharing_temporary_data()"""


def _merge_access(first, last):
    """!

    Access to a submodel by two tasks which run one after the other: The
    merged task loads the submodel if the first task does and stores it if
    the last task does.

    """
    Access = Task.DataAccess
    loads = first in (Access.READ_AND_DISCARD, Access.READ_AND_WRITE)
    stores = last in (Access.WRITE, Access.READ_AND_WRITE)
    if loads and stores:
        return Access.READ_AND_WRITE
    if loads:
        return Access.READ_AND_DISCARD
    if stores:
        return Access.WRITE
    return Access.TEMPORARY


def _shared_temporary_data(first: Task, last: Task) -> bool:
    """! True if both tasks use the same face, vertex or cell submodel as TEMPORARY"""
    for accesses, further_accesses in (
        (first.cell_data_access, last.cell_data_access),
        (first.face_data_access, last.face_data_access),
        (first.vertex_data_access, last.vertex_data_access),
    ):
        for submodel, access in accesses.items():
            if (
                access == Task.DataAccess.TEMPORARY
                and further_accesses.get(submodel) == Task.DataAccess.TEMPORARY
            ):
                return True
    return False


def _merge_two_tasks(first: Task, last: Task) -> Task:
    """! The task which runs the action sets of first and then the ones of last. It depends on whatever first depends on and on the other dependencies of last."""
    merged = Task(
        name=first.name + MERGE_NAME_SEPARATOR + last.name,
        entity=first.declared_entity | last.declared_entity,
        may_spawn_background_tasks=(
            True
            if True
            in (first.may_spawn_background_tasks, last.may_spawn_background_tasks)
            else None
        ),
        tags=first.tags | last.tags,
    )
    merged.action_sets = list(first.action_sets) + list(last.action_sets)
    for declare, first_data, first_access, last_data, last_access in (
        (
            merged.use_cell,
            first.cell_data,
            first.cell_data_access,
            last.cell_data,
            last.cell_data_access,
        ),
        (
            merged.use_face,
            first.face_data,
            first.face_data_access,
            last.face_data,
            last.face_data_access,
        ),
        (
            merged.use_vertex,
            first.vertex_data,
            first.vertex_data_access,
            last.vertex_data,
            last.vertex_data_access,
        ),
    ):
        for submodel in first_data + [m for m in last_data if m not in first_data]:
            if submodel in first_access and submodel in last_access:
                declare(
                    submodel,
                    _merge_access(first_access[submodel], last_access[submodel]),
                )
            else:
                declare(
                    submodel,
                    (
                        first_access[submodel]
                        if submodel in first_access
                        else last_access[submodel]
                    ),
                )
    return merged


def _merge_tasks_sharing_temporary_data(graph: Graph) -> Graph:
    """!

    Merge tasks A and B into one task if B depends on A and both use a submodel as TEMPORARY

    Peano creates TEMPORARY data at the beginning of a mesh traversal and destroys them at the end,
    i.e. the tasks that use them have to run in one traversal. A producer and its consumer are
    never in the same traversal, and a task which depends on a split task depends on the consumer,
    i.e. it runs in a later traversal. A task which reads TEMPORARY data that a task in front of it
    has written reads uninitialised memory if we split them
    (@ref src/exahype2/api/rkfd4/adrs/0002-eigenvalue-follows-projection.md).
    We merge them into one task and thus one producer and one consumer.

    A and B are merged if B depends on A, A has no further dependents, and neither task repeats.
    The merge repeats for chains. The graph passed in remains untouched.

    @param graph: peano4.api.taskgraph.Graph

    @return peano4.api.taskgraph.Graph
      A new graph with copies of the tasks.

    """
    copies = {task: _copy_task(task) for task in graph.tasks}
    for task, copy_of_task in copies.items():
        copy_of_task.dependencies = [copies.get(d, d) for d in task.dependencies]
    result = Graph()
    result.tasks = list(copies.values())

    merged_something = True
    while merged_something:
        merged_something = False
        for last in result.tasks:
            for first in last.dependencies:
                if (
                    first not in result.tasks
                    or first.has_to_repeat is not None
                    or last.has_to_repeat is not None
                    or first.entity.is_global
                    or last.entity.is_global
                    or not _shared_temporary_data(first, last)
                    or [
                        task
                        for task in result.tasks
                        if first in task.dependencies and task is not last
                    ]
                ):
                    continue
                merged = _merge_two_tasks(first, last)
                merged.dependencies = list(first.dependencies) + [
                    d
                    for d in last.dependencies
                    if d is not first and d not in first.dependencies
                ]
                for task in result.tasks:
                    task.dependencies = [
                        merged if d is last else d for d in task.dependencies
                    ]
                result.tasks[result.tasks.index(last)] = merged
                result.tasks.remove(first)
                merged_something = True
                break
            if merged_something:
                break
    return result


def _conflict_on_shared_data(first: Task, second: Task) -> bool:
    """!

    True if one of the tasks writes a face or vertex submodel which the other one reads or writes

    TEMPORARY uses are ignored. Cell data is not shared between cells and does not count.

    """
    writing = (Task.DataAccess.WRITE, Task.DataAccess.READ_AND_WRITE)
    using = (
        Task.DataAccess.READ_AND_DISCARD,
        Task.DataAccess.WRITE,
        Task.DataAccess.READ_AND_WRITE,
    )

    def submodels(task, accesses):
        return {
            (kind, submodel)
            for kind, access_of_submodel in (
                ("face", task.face_data_access),
                ("vertex", task.vertex_data_access),
            )
            for submodel, access in access_of_submodel.items()
            if access in accesses
        }

    return bool(
        (submodels(first, writing) & submodels(second, using))
        or (submodels(second, writing) & submodels(first, using))
    )


def _stem(task: Task, action_set_index: int) -> str:
    """!

    CamelCase version of the task's name followed by ActionSet and the action set's index

    """
    words = re.split(r"[^A-Za-z0-9]+", task.name)
    return (
        "".join(word[:1].upper() + word[1:] for word in words if word)
        + f"ActionSet{action_set_index}"
    )


class _Assembly:
    """!

    The rewrite of the task graph and the creation of the task labels

    """

    def __init__(self, graph: Graph, identifier: str, concatenate: bool = False):
        self.graph = graph
        self.identifier = identifier
        self.concatenate = concatenate
        self.carried_into: set = set()
        self._removed: set = set()
        self._inherited: Dict[Task, List[SpawnTaskActionSet]] = {}
        self.result = Graph()
        self.producer_consumer_pairs: List[Tuple[Task, Task]] = []
        self.hazard_pairs: List[Tuple[Task, Task]] = []
        self.labels: Dict[str, "peano4.api.datamodel.DaStGen2"] = {}
        self.has_attributes: Dict[str, bool] = {kind: False for kind in ENTITIES}
        self._wrappers_of_task: Dict[Task, List[SpawnTaskActionSet]] = {}
        self._consumer_of_task: Dict[Task, Task] = {}
        self._producer_of_task: Dict[Task, Task] = {}
        self._uses: Dict[Task, list] = {}
        self._verdicts: Dict[Tuple[Task, Task], "EventFootprints.Verdict"] = {}
        self._ancestor_cache: Dict[Task, List[Task]] = {}
        self._stripped: Dict[Task, Dict[object, Tuple[str, "Task.DataAccess"]]] = {}
        self._main_thread_hazards: List[Tuple[Task, Task]] = []

    def _create_labels(self):
        for kind, name in (
            (VERTEX, "VertexTaskLabels"),
            (FACE, "FaceTaskLabels"),
            (CELL, "CellTaskLabels"),
        ):
            labels = peano4.api.datamodel.DaStGen2(f"{self.identifier}_{name}")
            self.labels[kind] = labels

    @staticmethod
    def _ancestors(task: Task) -> List[Task]:
        result = []
        for dependency in task.dependencies:
            for ancestor in _Assembly._ancestors(dependency) + [dependency]:
                if ancestor not in result:
                    result.append(ancestor)
        return result

    def _cached_ancestors(self, task: Task) -> List[Task]:
        if task not in self._ancestor_cache:
            self._ancestor_cache[task] = self._ancestors(task)
        return self._ancestor_cache[task]

    def _verdict(self, earlier: Task, later: Task) -> "EventFootprints.Verdict":
        """!

        Can later share a traversal with its ancestor earlier, i.e. can all data dependencies be task dependencies?

        Global tasks do not act on the mesh and are always compatible.

        """
        if earlier.entity.is_global or later.entity.is_global:
            return EventFootprints.Verdict(True)
        key = (earlier, later)
        if key not in self._verdicts:
            self._verdicts[key] = EventFootprints.compare(
                self._uses[earlier], self._uses[later]
            )
        return self._verdicts[key]

    def _around_needed_by_descendants(self, task: Task, ordered: List[Task]) -> set:
        """! Entities on which the last tasks of a later task wait for the cell tasks of task"""
        result = set()
        if not self.concatenate:
            return result
        for other in ordered:
            if task in self._cached_ancestors(other):
                verdict = self._verdict(task, other)
                if verdict.compatible:
                    result |= set(verdict.around)
        return result

    def build(self):
        self._create_labels()
        ordered = self.graph.ordered_tasks()
        split = {}
        for task in ordered:
            # Without concatenation, the consumer would wait in a later traversal
            if (
                task.may_spawn_tasks_within_traversal_but_has_to_wait_in_endTraversal
                and not self.concatenate
            ):
                continue
            reason = _reason_not_to_split(task)
            if reason is None:
                split[task] = True
            elif reason != "":
                peano4.api.Logger().log(
                    f"Warning: Task {task.name} is not split into a producer and a consumer task, as {reason}.",
                    peano4.api.LoggerPrintOption.ALWAYS_PRINT,
                )
        self._split = split
        for task in ordered:
            self._uses[task] = EventFootprints.event_uses(
                task, _is_spawnable, task in split
            )

        for task in ordered:
            producer = _copy_task(task, _ProducerTask)
            self._producer_of_task[task] = producer
            if task in split:
                producer.name = f"{task.name}{PRODUCER_SUFFIX}"

        for task in ordered:
            if task in split:
                self._wrap(task, ordered)

        self._inherited = {task: [] for task in ordered}
        if self.concatenate:
            self._remove_consumers(ordered)
        for task in ordered:
            if task in split and task not in self._removed:
                self._create_consumer(task)

        for task in ordered:
            producer = self._producer_of_task[task]
            for dependency in task.dependencies:
                producer.add_dependency(
                    self._consumer_of_task.get(
                        dependency, self._producer_of_task[dependency]
                    )
                )
            self.result.add_task(producer)
            if task in self._consumer_of_task:
                consumer = self._consumer_of_task[task]
                consumer.add_dependency(producer)
                self.result.add_task(consumer)
                self.producer_consumer_pairs.append((producer, consumer))
        self._add_hazard_pairs(ordered)
        self.hazard_pairs += [
            (self._producer_of_task[task], self._producer_of_task[descendant])
            for task, descendant in self._main_thread_hazards
        ]
        if self.concatenate:
            self._prepare_fusion_view(ordered)

    def _prepare_fusion_view(self, ordered: List[Task]):
        """!

        Narrow the events and hide the data of the producers whose dependencies are task dependencies

        FuseSteps applies the rules of the sequential execution of the events. These rules do
        not hold for producers, whose tasks run asynchronously: Either the task dependencies
        realise the data dependencies between two producers within one traversal
        (compatible pair), or the two must not share a traversal at all (non-fusable pair). A
        producer without consumers among its ancestors has no first event as far as the
        fusion is concerned, and one without consumers among its descendants has no last event. A face or vertex submodel is hidden from the fusion if some
        two tasks that use it, one of them writing, form such a pair. All other pairs which
        conflict on it become non-fusable pairs, i.e. the fusion keeps them apart as it would
        have done because of the data. The steps get the hidden data back after the fusion
        (restore_hidden_data()).
        @ref src/peano4/api/taskgraph/adrs/0004-concatenation-realises-data-dependencies-in-one-traversal.md

        """
        task_of_producer = {
            producer: task for task, producer in self._producer_of_task.items()
        }
        consumers = set(self._consumer_of_task.values())

        result_ancestors: Dict[Task, set] = {}

        def ancestors_in_result(task: Task) -> set:
            if task not in result_ancestors:
                result = set()
                for dependency in task.dependencies:
                    result.add(dependency)
                    result |= ancestors_in_result(dependency)
                result_ancestors[task] = result
            return result_ancestors[task]

        def compatible(earlier: Task, later: Task) -> bool:
            if earlier.entity.is_global or later.entity.is_global:
                return True
            if earlier in consumers or later in consumers:
                return False
            return self._verdict(
                task_of_producer[earlier], task_of_producer[later]
            ).compatible

        mesh_tasks = [
            task
            for task in self.result.tasks
            if task not in consumers and not task.entity.is_global
        ]
        for task in mesh_tasks:
            ancestors = [
                ancestor
                for ancestor in ancestors_in_result(task)
                if not ancestor.entity.is_global
            ]
            descendants = [
                other
                for other in self.result.tasks
                if task in ancestors_in_result(other) and not other.entity.is_global
            ]
            task.narrow_first = not any(ancestor in consumers for ancestor in ancestors)
            task.narrow_last = not any(other in consumers for other in descendants)
            # Asynchronous tasks which the task dependencies cannot order within a traversal must not share it
            self.hazard_pairs += [
                (ancestor, task)
                for ancestor in ancestors
                if ancestor not in consumers and not compatible(ancestor, task)
            ]

        def related_and_compatible(a: Task, b: Task) -> bool:
            if a in ancestors_in_result(b):
                return compatible(a, b)
            if b in ancestors_in_result(a):
                return compatible(b, a)
            return False

        writing = (Task.DataAccess.WRITE, Task.DataAccess.READ_AND_WRITE)
        Event = Task.TraversalEvent
        events_of_kind = {
            FACE: {Event.FACE_FIRST, Event.FACE_LAST},
            VERTEX: {Event.VERTEX_FIRST, Event.VERTEX_LAST},
        }
        global_tasks = [task for task in self.result.tasks if task.entity.is_global]
        for kind, data_attribute, access_attribute in (
            (FACE, "face_data", "face_data_access"),
            (VERTEX, "vertex_data", "vertex_data_access"),
        ):
            users: Dict[object, List[Task]] = {}
            for task in mesh_tasks:
                for submodel, access in getattr(task, access_attribute).items():
                    if access != Task.DataAccess.TEMPORARY:
                        users.setdefault(submodel, []).append(task)
            for submodel, tasks in users.items():
                if any(
                    submodel in getattr(task, access_attribute) for task in global_tasks
                ):
                    continue

                def conflicts_for_fusion(a: Task, b: Task) -> bool:
                    # What FuseSteps._have_conflicting_data() would see for this submodel
                    if not (
                        getattr(a, access_attribute)[submodel] in writing
                        or getattr(b, access_attribute)[submodel] in writing
                    ):
                        return False
                    for earlier, later in ((a, b), (b, a)):
                        if earlier in ancestors_in_result(later):
                            return not earlier.events <= events_of_kind[kind]
                    return True

                hazards = [
                    (a, b)
                    for index, a in enumerate(tasks)
                    for b in tasks[index + 1 :]
                    if conflicts_for_fusion(a, b) and not related_and_compatible(a, b)
                ]
                if len(hazards) == sum(
                    1
                    for index, a in enumerate(tasks)
                    for b in tasks[index + 1 :]
                    if conflicts_for_fusion(a, b)
                ):
                    # Nothing to gain
                    continue
                self.hazard_pairs += hazards
                for task in tasks:
                    self._stripped.setdefault(task, {})[submodel] = (
                        kind,
                        getattr(task, access_attribute)[submodel],
                    )
                    del getattr(task, access_attribute)[submodel]
                    getattr(task, data_attribute).remove(submodel)

    def _tasks_of_steps(
        self, steps: List["peano4.api.solversteps.Step"]
    ) -> List[List[Task]]:
        """! The tasks of the result graph per step, in the order of their action sets"""
        task_of_action_set = {}
        for task in self.result.tasks:
            for action_set in task.action_sets:
                task_of_action_set[id(action_set)] = task
        result = []
        for step in steps:
            tasks = []
            for action_set in step.action_sets:
                task = task_of_action_set.get(id(action_set))
                if task is not None and task not in tasks:
                    tasks.append(task)
            result.append(tasks)
        return result

    def order_action_sets(self, steps: List["peano4.api.solversteps.Step"]):
        """!

        Order the action sets of each traversal such that tasks of the same event see each other

        Peano invokes the action sets of a traversal in their order in the first events, and in
        reverse order in the last events. If a task Y depends on its ancestor X in the same
        last event (EventFootprints.Verdict.order is BACKWARD), the action sets of Y have to
        precede those of X, so that the task of X is spawned before the one of Y. The
        action sets of a task stay together and in their order. Among the remaining
        freedom, the order of the fusion is kept.

        """
        if not self.concatenate:
            return
        task_of_producer = {
            producer: task for task, producer in self._producer_of_task.items()
        }
        task_of_action_set = {
            id(action_set): task
            for task in self.result.tasks
            for action_set in task.action_sets
        }
        for step in steps:
            blocks: List[Tuple[Optional[Task], list]] = []
            for action_set in step.action_sets:
                owner = task_of_action_set.get(id(action_set))
                if blocks and blocks[-1][0] is owner:
                    blocks[-1][1].append(action_set)
                else:
                    blocks.append((owner, [action_set]))
            originals = {
                index: task_of_producer.get(owner)
                for index, (owner, _) in enumerate(blocks)
            }
            before = {index: set() for index in range(len(blocks))}
            backward = False
            for i, x in originals.items():
                for j, y in originals.items():
                    if x is None or y is None or x is y:
                        continue
                    if x not in self._cached_ancestors(y):
                        continue
                    order = self._verdict(x, y).order
                    if order == EventFootprints.BACKWARD:
                        before[i].add(j)
                        backward = True
                    elif order == EventFootprints.FORWARD:
                        before[j].add(i)
            if not backward:
                continue
            owners = [owner for owner, _ in blocks if owner is not None]
            assert len(owners) == len(
                set(owners)
            ), f"The action sets of a task are not contiguous in step {step.name}"
            ordered_blocks = []
            emitted = set()
            while len(ordered_blocks) < len(blocks):
                ready = [
                    index
                    for index in range(len(blocks))
                    if index not in emitted and before[index] <= emitted
                ]
                assert (
                    ready
                ), f"No order of the action sets of step {step.name} lets all tasks of an event see each other"
                emitted.add(ready[0])
                ordered_blocks.append(blocks[ready[0]])
            step.action_sets[:] = [
                action_set
                for _, action_sets in ordered_blocks
                for action_set in action_sets
            ]

    def restore_hidden_data(self, steps: List["peano4.api.solversteps.Step"]):
        """!

        Declare the data which _prepare_fusion_view() has hidden from the fusion

        Each step uses a hidden submodel with the access which FuseSteps would have
        derived from the tasks of the step in their order.

        """
        if not self._stripped:
            return
        for step, tasks in zip(steps, self._tasks_of_steps(steps)):
            accesses: Dict[object, Tuple[str, List["Task.DataAccess"]]] = {}
            for task in tasks:
                for submodel, (kind, access) in self._stripped.get(task, {}).items():
                    accesses.setdefault(submodel, (kind, []))[1].append(access)
            for submodel, (kind, task_accesses) in accesses.items():
                merged = FuseSteps._merge_data_access(task_accesses)
                if kind == FACE:
                    if submodel not in step.face_data:
                        step.use_face(submodel)
                    step.face_data_access[submodel] = merged
                else:
                    if submodel not in step.vertex_data:
                        step.use_vertex(submodel)
                    step.vertex_data_access[submodel] = merged

    def tell_wrappers_their_traversals(
        self, steps: List["peano4.api.solversteps.Step"]
    ):
        """!

        Let each wrapper know which wrappers share its traversal, and whose cells around a face or vertex it waits for

        A task never waits for the task of a wrapper of the same traversal whose event comes later:
        it has not been spawned yet. The last task of a face or vertex waits for the cell tasks of the
        earlier tasks which have announced them to the face or vertex (around). Their numbers are valid
        if the earlier task shares the traversal or if its numbers are carried (its consumer is gone).

        """
        for step in steps:
            wrappers = [
                action_set
                for action_set in step.action_sets
                if isinstance(action_set, SpawnTaskActionSet)
            ]
            peers = {id(wrapper): position for position, wrapper in enumerate(wrappers)}
            for wrapper in wrappers:
                wrapper.traversal_peers = peers
                wrapper.around_sources = [
                    earlier
                    for earlier in wrapper.earlier
                    if earlier.task is not wrapper.task
                    and (id(earlier) in peers or earlier.task in self._removed)
                    and any(
                        kind in earlier.attributes
                        and earlier.attributes[kind].around is not None
                        for kind in (FACE, VERTEX)
                    )
                ]

    def add_barriers(self, steps: List["peano4.api.solversteps.Step"]):
        """!

        Insert a barrier where the tasks of producers without consumer have to finish

        - The last traversal of the graph waits for all tasks and resets the task numbers.
        - A traversal waits for all tasks if it holds a producer without consumer
          - which spawns face or vertex tasks (Peano stores and exchanges face and vertex data
            at the end of the traversal),
          - which uses face or vertex data in conflict with a task of a later traversal (the tasks
            of the later task wait for the tasks of the same entity only, not for those of the
            neighbouring cells),
          - whose data a main-thread event of a later task uses (the two never share a traversal),
        - or if it holds a global task which depends on such a producer.

        """
        if not self.concatenate or not self._wrappers_of_task:
            return
        task_of_producer = {
            producer: task for task, producer in self._producer_of_task.items()
        }
        tasks_of_steps = self._tasks_of_steps(steps)
        step_of_task = {
            task_of_producer[task]: index
            for index, tasks in enumerate(tasks_of_steps)
            for task in tasks
            if task in task_of_producer
        }
        for index, (step, tasks) in enumerate(zip(steps, tasks_of_steps)):
            last = index == len(steps) - 1
            originals = [task_of_producer[t] for t in tasks if t in task_of_producer]
            needs_barrier = last
            for task in originals:
                if task in self._removed and any(
                    kind in wrapper.attributes
                    and (wrapper.spawns(kind, True) or wrapper.spawns(kind, False))
                    for wrapper in self._wrappers_of_task[task]
                    for kind in (FACE, VERTEX)
                ):
                    needs_barrier = True
                if task in self._removed and any(
                    step_of_task.get(other) != index
                    and EventFootprints.face_or_vertex_conflict(
                        self._uses[task], self._uses[other]
                    )
                    for other in self.graph.tasks
                    if task in self._cached_ancestors(other)
                ):
                    needs_barrier = True
                for earlier, descendant in self._main_thread_hazards:
                    if earlier is task:
                        assert (
                            step_of_task.get(descendant) != index
                        ), f"{descendant.name} uses data of {task.name} on the main thread within the same traversal"
                        needs_barrier = True
                if task.entity.is_global and any(
                    ancestor in self._removed
                    for ancestor in self._cached_ancestors(task)
                ):
                    needs_barrier = True
            if not needs_barrier:
                continue
            barrier = TaskAssemblyBarrierActionSet(
                re.sub(r"[^0-9A-Za-z_]+", "", f"{self.identifier}Barrier{index}"),
                release_numbers=last,
            )
            positions = [
                position
                for position, action_set in enumerate(step.action_sets)
                if isinstance(action_set, (SpawnTaskActionSet, WaitForTasksActionSet))
            ]
            step.action_sets.insert(
                positions[-1] + 1 if positions else len(step.action_sets), barrier
            )

    def _add_hazard_pairs(self, ordered: List[Task]):
        """!

        Keep the consumer of a task away from tasks that follow it and use the same face or vertex data

        The consumer waits for the tasks of a cell only when it enters the cell. A task which follows
        and which is fused into the consumer's traversal has spawned tasks on the faces and vertices of
        the cell by then. If the two work on the same face or vertex submodel and one of them writes it, the
        later task might overwrite what the earlier one still reads, or read what it still writes.
        FuseSteps checks this for tasks but cannot see it for the consumer, which does not declare any
        data: A consumer must not declare the data of its producer. Peano relays data from one traversal to the next
        in a strict alternation (@ref peano4.api.taskgraph.compiler.PropagateUseStatements), i.e. a
        declaration would store data that the producer has discarded, or load data that does not exist.

        """
        for task in ordered:
            if task not in self._consumer_of_task:
                continue
            consumer = self._consumer_of_task[task]
            for follower in ordered:
                if task in self._ancestors(follower) and _conflict_on_shared_data(
                    task, follower
                ):
                    self.hazard_pairs.append(
                        (consumer, self._producer_of_task[follower])
                    )

    def _wrap(self, task: Task, ordered: List[Task]):
        """! Replace the spawnable action sets of the producer by wrappers and create the consumer"""
        producer = self._producer_of_task[task]
        action_sets = task.action_sets
        spawnable = [_is_spawnable(action_set) for action_set in action_sets]
        indices = [index for index, flag in enumerate(spawnable) if flag]

        def spawns(index: int, kind: str, first: bool) -> bool:
            spec = SPECS[kind]
            return (
                action_sets[index]
                .get_body_of_operation(spec.first_event if first else spec.last_event)
                .strip()
                != ""
            )

        earlier: List[SpawnTaskActionSet] = []
        for ancestor in self._ancestors(task):
            earlier += self._wrappers_of_task.get(ancestor, [])

        own_wrappers: List[SpawnTaskActionSet] = []
        wrapped = []
        # Later tasks whose face or vertex last tasks wait for the cell tasks of this task (concatenation)
        around_for_later_tasks = self._around_needed_by_descendants(task, ordered)
        for index, action_set in enumerate(action_sets):
            if not spawnable[index]:
                wrapped.append(action_set)
                continue
            stem = _stem(task, index)
            attributes: Dict[str, EntityAttributes] = {}
            needs_around: Dict[str, bool] = {}
            spawns_cell = spawns(index, CELL, True) or spawns(index, CELL, False)
            for kind in ENTITIES:
                spawn_any = spawns(index, kind, True) or spawns(index, kind, False)
                last_later = (
                    any(
                        spawns(later, kind, False)
                        for later in indices
                        if later >= index
                    )
                    or kind in around_for_later_tasks
                )
                around = kind != CELL and last_later and spawns_cell
                needs_around[kind] = around
                if not (spawn_any or around):
                    continue
                attributes[kind] = EntityAttributes(
                    first=f"{stem}FirstTaskNumber",
                    last=f"{stem}LastTaskNumber",
                    around=f"{stem}TasksAround" if around else None,
                    children=(
                        f"{stem}ChildrenTaskNumbers"
                        if spawns(index, kind, False)
                        else None
                    ),
                )
            body = _touch_bodies(action_set)
            uses_attributes = _warn_about_unsafe_task(task, action_set, body)
            face_enumerators, vertex_enumerators = _enumerators_used_by(task, body)
            wrapper = SpawnTaskActionSet(
                action_set,
                {kind: labels.name for kind, labels in self.labels.items()},
                attributes,
                earlier + own_wrappers,
                needs_around,
                face_enumerators,
                vertex_enumerators,
                task=task,
            )
            wrapper.needs_end_barrier = uses_attributes
            own_wrappers.append(wrapper)
            wrapped.append(wrapper)
            self._add_attributes(attributes, needs_around)

        self._wrappers_of_task[task] = own_wrappers
        producer.action_sets = wrapped

    def _create_consumer(self, task: Task):
        """! The consumer of a split task: it waits for the tasks of the task and for the tasks of all tasks whose consumers were removed in front of it"""
        wrappers = self._wrappers_of_task[task] + self._inherited[task]
        consumer_action_set = WaitForTasksActionSet(
            re.sub(
                r"[^0-9A-Za-z_]+",
                "",
                f"{_stem(task, 0)[:-len('ActionSet0')]}WaitForTasks",
            ),
            wrappers,
            release=not self.concatenate,
        )
        entity = Task.GridEntity(0)
        for kind in consumer_action_set.kinds():
            entity |= {
                VERTEX: Task.GridEntity.VERTEX,
                FACE: Task.GridEntity.FACE,
                CELL: Task.GridEntity.CELL,
            }[kind]
        if entity == Task.GridEntity(0):
            # Only multiscale or neighbour bookkeeping, nothing to wait for
            entity = Task.GridEntity.CELL
        consumer = Task(name=f"{task.name}{CONSUMER_SUFFIX}", entity=entity)
        consumer.add_action_set(consumer_action_set)
        self._consumer_of_task[task] = consumer

    def _remove_consumers(self, ordered: List[Task]):
        """!

        Decide which consumers disappear, and hand their wait to the consumer of the follower

        @ref peano4.api.taskgraph.compiler.TaskGraphAssembly._translate() lists the rules.
        The tasks are visited in topological order, i.e. a chain A to B to C hands the numbers of A to B and
        those of A and B on to C.

        """
        for task in ordered:
            if task not in self._wrappers_of_task:
                continue
            followers = [other for other in ordered if task in other.dependencies]
            split_followers = [f for f in followers if f in self._wrappers_of_task]
            if any(
                f not in self._wrappers_of_task and not f.entity.is_global
                for f in followers
            ):
                # A mesh task on the main thread has to see the outcome of the tasks
                continue
            # A main-thread event of a later task which uses the data must not share the traversal, and the
            # traversal of the task ends with a barrier (add_barriers())
            for descendant in ordered:
                if (
                    descendant in self._wrappers_of_task
                    and task in self._cached_ancestors(descendant)
                    and EventFootprints.main_thread_conflict(
                        self._uses[task], self._uses[descendant]
                    )
                ):
                    self._main_thread_hazards.append((task, descendant))
            self._removed.add(task)
            for follower in split_followers:
                self._inherited[follower] += [
                    wrapper
                    for wrapper in self._wrappers_of_task[task] + self._inherited[task]
                    if wrapper not in self._inherited[follower]
                ]
                self.carried_into.add(follower)

    def _add_attributes(
        self, attributes: Dict[str, EntityAttributes], needs_around: Dict[str, bool]
    ):
        for kind, attribute in attributes.items():
            labels = self.labels[kind]
            self.has_attributes[kind] = True
            labels.data.add_attribute(
                dastgen2.attributes.Integer(name=attribute.first, initval="-1")
            )
            labels.data.add_attribute(
                dastgen2.attributes.Integer(name=attribute.last, initval="-1")
            )
            if attribute.around is not None:
                labels.data.add_attribute(
                    dastgen2.attributes.IntegerArray(
                        name=attribute.around,
                        cardinality="TwoPowerD" if kind == VERTEX else "2",
                    )
                )
            if attribute.children is not None:
                if kind == VERTEX:
                    labels.data.add_attribute(
                        dastgen2.attributes.Integer(
                            name=attribute.children, initval="-1"
                        )
                    )
                else:
                    labels.data.add_attribute(
                        dastgen2.attributes.IntegerArray(
                            name=attribute.children,
                            cardinality=(
                                "ThreePowerD" if kind == CELL else "(ThreePowerD/3)"
                            ),
                        )
                    )

    def add_labels_to_steps(self, steps: List["peano4.api.solversteps.Step"]):
        """!

        Let each step that holds a producer or a consumer use the task labels

        Producers write the labels, consumers read and discard them. A step which
        holds a consumer of one task and a producer of another one both reads
        and writes them: It has to load the numbers which it waits for, and
        store the numbers which its producers create.

        With concatenation, a step loads the labels if it consumes or if its
        producers depend on carried numbers, and it stores them only if a later
        step of the graph loads them. Otherwise, the labels are TEMPORARY: Peano
        relays stored data strictly from one traversal to the next, i.e. numbers
        which nobody loads must not be stored.

        """
        Access = Task.DataAccess
        usage = []
        for step in steps:
            produces = any(
                isinstance(action_set, SpawnTaskActionSet)
                for action_set in step.action_sets
            )
            consumes = any(
                isinstance(action_set, WaitForTasksActionSet)
                for action_set in step.action_sets
            )
            # Numbers of a removed consumer have to be loaded unless their producer runs in this very traversal
            wrappers_of_step = [
                action_set
                for action_set in step.action_sets
                if isinstance(action_set, SpawnTaskActionSet)
            ]
            loads_carried_numbers = any(
                earlier.task in self._removed and earlier not in wrappers_of_step
                for wrapper in wrappers_of_step
                for earlier in wrapper.earlier
            )
            usage.append(
                (
                    produces,
                    consumes,
                    consumes or loads_carried_numbers,
                    loads_carried_numbers,
                )
            )
        for index, (
            step,
            (produces, consumes, loads, loads_carried_numbers),
        ) in enumerate(zip(steps, usage)):
            if not (produces or consumes):
                continue
            if self.concatenate:
                stores = (produces or loads) and any(
                    later_loads for _, _, later_loads, _ in usage[index + 1 :]
                )
                access = {
                    (True, True): Access.READ_AND_WRITE,
                    (True, False): Access.READ_AND_DISCARD,
                    (False, True): Access.WRITE,
                    (False, False): Access.TEMPORARY,
                }[(loads, stores)]
            else:
                access = (
                    Access.READ_AND_WRITE
                    if (produces and consumes) or loads_carried_numbers
                    else (Access.WRITE if produces else Access.READ_AND_DISCARD)
                )
            for kind in ENTITIES:
                if not self.has_attributes[kind]:
                    continue
                labels = self.labels[kind]
                if kind == VERTEX:
                    step.use_vertex(labels)
                    step.vertex_data_access[labels] = access
                elif kind == FACE:
                    step.use_face(labels)
                    step.face_data_access[labels] = access
                else:
                    step.use_cell(labels)
                    step.cell_data_access[labels] = access
