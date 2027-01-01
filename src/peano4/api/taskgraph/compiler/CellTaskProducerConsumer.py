# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
import copy
import re
from typing import List, Tuple

import dastgen2

import peano4.api
import peano4.api.datamodel
import peano4.api.solversteps

from ..Graph import Graph
from ..Task import Task
from . import FuseSteps
from . import Sequential
from .SpawnCellTaskActionSet import SpawnCellTaskActionSet
from .SpawnWithinTraversalAndThenWaitActionSet import (
    SpawnWithinTraversalAndThenWaitActionSet,
)
from .ValidateTaskGraph import validate
from .WaitForCellTaskActionSet import WaitForCellTaskActionSet


def translate_with_sequential(
    graph: Graph,
    identifier: str,
    peano_project: "peano4.api.Project",
) -> List["peano4.api.solversteps.Step"]:
    """!

    Split tasks writing cell data into producer and consumer, and map each task onto its own mesh traversal

    You can use this task graph compiler in your ExaHyPE 2 project through

    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    project.compiler = peano4.api.taskgraph.compiler.CellTaskProducerConsumer.translate_with_sequential
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    The rewritten graph is handed over to
    @ref peano4.api.taskgraph.compiler.Sequential.translate(). See
    @ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._translate()
    for a description of the rewrite and of the parameters.

    """
    return _translate(graph, identifier, peano_project, use_fusion=False)


def translate_with_fusion(
    graph: Graph,
    identifier: str,
    peano_project: "peano4.api.Project",
) -> List["peano4.api.solversteps.Step"]:
    """!

    Split tasks writing cell data into producer and consumer, and fuse tasks into as few mesh traversals as possible

    You can use this task graph compiler in your ExaHyPE 2 project through

    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    project.compiler = peano4.api.taskgraph.compiler.CellTaskProducerConsumer.translate_with_fusion
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    The rewritten graph is handed over to
    @ref peano4.api.taskgraph.compiler.FuseSteps.translate(), which never
    fuses a producer with its consumer. See
    @ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._translate()
    for a description of the rewrite and of the parameters.

    """
    return _translate(graph, identifier, peano_project, use_fusion=True)


def translate_with_chains_and_fusion(
    graph: Graph,
    identifier: str,
    peano_project: "peano4.api.Project",
) -> List["peano4.api.solversteps.Step"]:
    """!

    Merge chains of cell tasks, then split them into producer and consumer, and fuse tasks into as few mesh traversals as possible

    You can use this task graph compiler in your ExaHyPE 2 project through

    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    project.compiler = peano4.api.taskgraph.compiler.CellTaskProducerConsumer.translate_with_chains_and_fusion
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    It behaves like @ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer.translate_with_fusion(),
    but merges chains of tasks first. See
    @ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._merge_chains().

    """
    return _translate(
        graph, identifier, peano_project, use_fusion=True, chain_tasks=True
    )


def translate_with_chains_and_sequential(
    graph: Graph,
    identifier: str,
    peano_project: "peano4.api.Project",
) -> List["peano4.api.solversteps.Step"]:
    """!

    Merge chains of cell tasks, then split them into producer and consumer, and map each task onto its own mesh traversal

    It behaves like @ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer.translate_with_sequential(),
    but merges chains of tasks first. See
    @ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._merge_chains().

    """
    return _translate(
        graph, identifier, peano_project, use_fusion=False, chain_tasks=True
    )


def _translate(
    graph: Graph,
    identifier: str,
    peano_project: "peano4.api.Project",
    use_fusion: bool,
    chain_tasks: bool = False,
) -> List["peano4.api.solversteps.Step"]:
    """!

    Task graph compiler which splits tasks writing cell data into a producer spawning tasks and a consumer waiting for them (work in progress)

    Do not use this routine directly. Pick
    @ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer.translate_with_sequential()
    or
    @ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer.translate_with_fusion()
    instead.

    This compiler adds a preamble which rewrites the task graph, and then
    hands the rewritten graph over to either
    @ref peano4.api.taskgraph.compiler.Sequential.translate() or
    @ref peano4.api.taskgraph.compiler.FuseSteps.translate().

    ## Preamble

    Every task which exclusively writes cell data is replaced by two tasks.
    A task exclusively writes cell data if it declares at least one cell
    submodel as WRITE or READ_AND_WRITE, but no face or vertex submodel as
    WRITE or READ_AND_WRITE (@ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._exclusively_writes_cell_data()). It may
    read face or vertex data. All other tasks are kept as they are.

    A task is only split if this is safe
    (@ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._has_events_after_touch_cell_first_time()):
    The producer spawns tasks which might still run after the producer's
    mesh traversal. If any action set of the task yields code for
    unprepareTraversal(), endTraversal() or one of the touch...LastTime()
    events, these events might be invoked before the spawned tasks have
    terminated. Such a task is hence not split, and the compiler writes a
    warning. You can enforce the split by setting the task's flag
    @ref peano4.api.taskgraph.Task.Task.may_spawn_background_tasks to True,
    which skips this check. If the flag is False, the task is never split,
    and the compiler writes no warning.

    The two tasks are:

    1. The producer, named after the original task plus "Producer". It
       inherits all action sets and data declarations of the original
       task.
    2. The consumer, named after the original task plus "Consumer". It
       works on cells, too, and depends on the producer. It declares every
       cell submodel that the producer writes (WRITE or READ_AND_WRITE) as
       READ_AND_WRITE.

    Every task that depended on the original task depends on the consumer
    instead. Producer and consumer are marked as non-fusable, i.e. if we
    use FuseSteps, it never puts them into the same mesh traversal. A
    consumer however might be fused with subsequent tasks. In an ExaHyPE 2
    setup, for example, the initial condition yields a producer and a
    consumer, and the latter is fused with the subsequent projection onto
    the faces.

    The preamble does not alter the graph passed in. It works on a copy of
    the graph's tasks.

    A task with
    @ref peano4.api.taskgraph.Task.Task.may_spawn_tasks_within_traversal_but_has_to_wait_in_endTraversal is
    never split. It may spawn tasks which the traversal hosting it waits for
    itself
    (@ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._spawn_within_traversals()).

    ## Spawning tasks

    If a peano_project is given, the producer spawns the touchCellFirstTime()
    and touchCellLastTime() events of its action sets as tasks, and the consumer waits for these
    tasks (@ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._spawn_tasks()):

    - Every action set of the producer whose touchCellFirstTime() or
      touchCellLastTime() has a non-empty body is wrapped into a
      @ref peano4.api.taskgraph.compiler.SpawnCellTaskActionSet.SpawnCellTaskActionSet.
      The wrapper evaluates the guards. If the guard of touchCellFirstTime()
      holds, the wrapper takes a new
      task number from the tarch, stores it in the cell's task label (see
      below), and spawns the body as a task with this number. The task
      depends on the task spawned by the previous wrapped action set of the
      same producer, so the bodies are executed in their original order.
      It also depends on the first task of the parent cell, if there is one.
    - The touchCellLastTime() body becomes a task, too. Its number is taken
      in touchCellFirstTime() and written into the parent's array of
      children tasks (3^d entries, reset in touchCellFirstTime()).
      The last task depends on the first task of the same cell and on the
      last tasks of all (up to 3^d) children, i.e. it runs after the cell's
      whole subtree.
    - Action sets whose touchCellFirstTime() and touchCellLastTime() have empty bodies, such as
      @ref exahype2.api.fv.actionsets.ApplyDirichletBoundaryConditions.ApplyDirichletBoundaryConditions, are not
      part of the producer-consumer pattern. They remain plain action sets
      of the producer, i.e. all their events are invoked by the producer.
    - The same holds for action sets which do not want to run in a task
      (@ref peano4.api.solversteps.ActionSet.ActionSet.may_run_in_background_task()),
      such as
      @ref exahype2.api.fv.actionsets.ReadjustTimeStepSizeForOptimisticGlobalTimestepping.ReadjustTimeStepSizeForOptimisticGlobalTimestepping.
      Their touchCellFirstTime() is invoked directly by the producer, i.e.
      possibly while tasks spawned by previous action sets of the same
      producer still run. They hence must not depend on these tasks.
    - The consumer is given a cousin
      @ref peano4.api.taskgraph.compiler.WaitForCellTaskActionSet.WaitForCellTaskActionSet
      per wrapped action set. If the cell's task labels hold valid task
      numbers, it waits for the tasks, returns the numbers to the task
      enumerator and resets the labels to NoNumber=-1.
      @ref peano4.api.taskgraph.Graph.Graph.prune_transitive_dependencies()
      then combines the cousins of a consumer and drops the waits which other
      waits imply.
    - All other events of the wrapped action sets remain within the
      producer.

    The spawned tasks outlive touchCellFirstTime(). The compiler therefore
    warns about constructs which might not be safe within a task. It does
    not inspect the code but only searches the generated C++ text for the
    names of data and attributes, i.e. the warnings state that a task
    might access something. Every warning names the generator which
    realises the data in question and suggests a fix. It has to be
    accepted or the generation is aborted
    (@ref peano4.api.Logger.Logger.warn_and_confirm()):

    - The task body might access fine or coarse grid cell data which is not
      held via a smart pointer, e.g. via @ref peano4.api.datamodel.PatchToDoubleArray or
      @ref peano4.api.datamodel.PatchToDoubleArrayOnHeap. The task copies
      the data, and writes to the copy are lost. The fix is a smart-pointer
      generator such as
      @ref peano4.api.datamodel.PatchToDoubleArrayWithSmartPointer.
      Heap-based generators do not suffice, as they deep-copy their data
      whenever Peano copies an object.
    - The task body might access vertex or face data via an enumerator
      whose data is not held via a smart pointer. The enumerators hold
      pointers to the objects on Peano's stacks, which are invalid once
      touchCellFirstTime() has terminated. The task therefore always
      captures them as peano4::datamanagement::FaceHeapDataEnumerator or
      peano4::datamanagement::VertexHeapDataEnumerator, which copy the
      faces or vertices. Without smart pointers, these copies are deep,
      i.e. writes are lost. With smart pointers, no warning is issued.
    - The task body might use a non-static attribute of the action set.
      The task accesses an object which is destroyed after the producer's
      mesh traversal.
    - An action set of the producer has to be modified by the user
      (@ref peano4.api.solversteps.ActionSet.ActionSet.user_should_modify_template()).
      Such a producer is not altered, i.e. it spawns no tasks.

    ## Task labels

    The compiler adds a new cell data type <identifier>_TaskLabels to the
    project's data model. It is modelled via DaStGen2 and holds, per producer
    action set, two integers (the number of the first and of the last task)
    and an array of 3^d integers (the last task numbers of the children).
    The names derive from the CamelCase version of the original task's name
    followed by ActionSet, the action set's index within the task and
    FirstTaskNumber, LastTaskNumber or ChildrenTaskNumbers,
    e.g. EulerFVSmoothInitialConditionActionSet0FirstTaskNumber
    (@ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._task_attribute_names()).
    The labels furthermore hold a static tarch::multicore::TaskEnumerator
    (getTaskEnumerator()), from which the producers take their task numbers
    and to which the consumers return them. The producer declares the task
    labels as WRITE, the consumer as READ_AND_DISCARD: The producer sets
    the label in every sweep, whether it spawns a task or not, so the
    consumer's reset does not have to be kept. If the consumer declared
    READ_AND_WRITE, a fused producer step that directly follows a consumer
    would read the labels, too
    (@ref peano4.api.taskgraph.compiler.PropagateUseStatements), and the
    labels would be relayed through steps of other phases which run before
    the labels are ever stored.

    @param graph: peano4.api.taskgraph.Graph
      The task graph to compile. Assumed to be acyclic.

    @param identifier: str
      @ref peano4.api.taskgraph.compiler.FuseSteps.translate()

    @param peano_project: peano4.api.Project
      Project the task labels are added to. If None, no task labels are
      added and the producers spawn no tasks.

    @param use_fusion: bool
      If True, hand the rewritten graph over to FuseSteps, otherwise to
      Sequential.

    @param chain_tasks: bool
      If True, merge chains of tasks before the split
      (@ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._merge_chains()).

    @return [peano4.api.solversteps.Step]
      @ref peano4.api.taskgraph.compiler.FuseSteps.translate()

    """
    validate(graph)
    original_graph = graph
    if chain_tasks:
        graph = _merge_chains(graph)
    producer_consumer_graph, split_tasks = _split_cell_tasks(graph)

    if peano_project is not None and split_tasks:
        task_labels = peano4.api.datamodel.DaStGen2(f"{identifier}_TaskLabels")
        task_labels.data.add_attribute(
            dastgen2.attributes.UserDefinedType(
                name="taskEnumerator",
                type="tarch::multicore::TaskEnumerator",
                include='#include "tarch/multicore/TaskEnumerator.h"',
                qualifier=dastgen2.attributes.Attribute.Qualifier.STATIC,
                user_type_has_toString_method=False,
            )
        )
        if _spawn_tasks(split_tasks, task_labels) > 0:
            peano_project.datamodel.add_cell(task_labels)
            producer_consumer_graph.prune_transitive_dependencies()

    non_fusable_task_pairs = [
        (producer, consumer) for _, producer, consumer in split_tasks
    ]

    def spawn_within_traversals(steps):
        if peano_project is not None:
            _spawn_within_traversals(original_graph, steps)

    if use_fusion:
        return FuseSteps.translate(
            producer_consumer_graph,
            identifier,
            peano_project,
            non_fusable_task_pairs,
            postprocess_steps=spawn_within_traversals,
        )
    else:
        return Sequential.translate(
            producer_consumer_graph,
            identifier,
            peano_project,
            postprocess_steps=spawn_within_traversals,
        )


def _ancestor_tasks(task: Task) -> List[Task]:
    """!
    All tasks which task depends on, directly or through other tasks

    ## Arguments:

    @param task: peano4.api.taskgraph.Task

    """
    result = []
    open_tasks = list(task.dependencies)
    while open_tasks:
        ancestor = open_tasks.pop()
        if ancestor not in result:
            result.append(ancestor)
            open_tasks += ancestor.dependencies
    return result


def _spawn_within_traversals(graph: Graph, steps):
    """!

    Let tasks which may spawn within one traversal do so in front of the wait for their dependencies

    A task with
    @ref peano4.api.taskgraph.Task.Task.may_spawn_tasks_within_traversal_but_has_to_wait_in_endTraversal is
    never split. Once the steps exist, we search for the step which hosts one
    of its action sets. If this step waits for tasks of an action set which the
    task depends on, we replace the action set by a
    @ref peano4.api.taskgraph.compiler.SpawnWithinTraversalAndThenWaitActionSet.SpawnWithinTraversalAndThenWaitActionSet
    and move it in front of the wait, so it can read the task labels before
    the wait releases them.

    The action set remains as it is, i.e. runs within the traversal, if

    - no such wait is part of the step,
    - the step also runs an action set of a task that the task depends on
      which is not spawned, as this might still alter the data,
    - its cell data is not held via a smart pointer, as the task would capture
      a copy before the data has been computed, or
    - it has code in other than the cell events that could run as task.

    ## Arguments:

    @param graph: peano4.api.taskgraph.Graph
      The task graph as handed over to the compiler.

    @param steps: [peano4.api.solversteps.Step]
      The compiled steps. Altered by this routine.

    """
    for task in graph.tasks:
        if not task.may_spawn_tasks_within_traversal_but_has_to_wait_in_endTraversal:
            continue
        ancestor_action_sets = [
            action_set
            for ancestor in _ancestor_tasks(task)
            for action_set in ancestor.action_sets
        ]
        direct_action_sets = [
            action_set
            for dependency in task.dependencies
            for action_set in dependency.action_sets
        ]
        for action_set in task.action_sets:
            if (
                not action_set.may_run_in_background_task()
                or not SpawnWithinTraversalAndThenWaitActionSet.spawned_operations(
                    action_set
                )
            ):
                continue
            body = "".join(
                action_set.get_body_of_operation(operation)
                for operation in SpawnWithinTraversalAndThenWaitActionSet.spawned_operations(
                    action_set
                )
            )
            if any(
                f"fineGridCell{submodel.name}" in body
                and not _is_held_via_smart_pointer(submodel)
                for submodel in task.cell_data
            ):
                continue
            for step in steps:
                if action_set not in step.action_sets or any(
                    other in step.action_sets for other in ancestor_action_sets
                ):
                    continue
                dependencies = []
                labels_name = None
                first_wait = None
                for other in step.action_sets:
                    if not isinstance(other, WaitForCellTaskActionSet):
                        continue
                    for producer in other.producer_action_sets:
                        if producer.action_set not in direct_action_sets:
                            continue
                        first_wait = first_wait or other
                        labels_name = producer._task_labels_name
                        name = producer.get_action_set_name()
                        for operation, attribute in (
                            (
                                peano4.api.solversteps.ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME,
                                producer._first_task_attribute_name,
                            ),
                            (
                                peano4.api.solversteps.ActionSet.OPERATION_TOUCH_CELL_LAST_TIME,
                                producer._last_task_attribute_name,
                            ),
                        ):
                            if producer.has_body_of(operation):
                                dependencies.append((name, attribute))
                if not dependencies:
                    continue
                wrapper = SpawnWithinTraversalAndThenWaitActionSet(
                    action_set, labels_name, dependencies
                )
                wrapper.descend_invocation_order = first_wait.descend_invocation_order
                step.action_sets.remove(action_set)
                step.action_sets.insert(step.action_sets.index(first_wait), wrapper)


def _task_number_attribute_name(task: Task, action_set_index: int) -> str:
    """!

    CamelCase version of the task's name followed by ActionSet, the action
    set index and TaskNumber. Words are separated by whitespace, underscores
    or any other character that is not allowed in a C++ identifier (such as
    the hyphen in "Runge-Kutta"), and only the first letter of each word is capitalised, so
    existing camel case and acronyms are preserved. "EulerFVSmooth_Update
    cell" with action set index 0 for example becomes
    EulerFVSmoothUpdateCellActionSet0TaskNumber.

    """
    words = re.split(r"[^A-Za-z0-9]+", task.name)
    return (
        "".join(word[:1].upper() + word[1:] for word in words if word)
        + f"ActionSet{action_set_index}TaskNumber"
    )


def _task_attribute_names(task: Task, action_set_index: int) -> Tuple[str, str, str]:
    """!

    Names of the task label attributes of one action set: the number of the
    task spawned by touchCellFirstTime(), the number of the task spawned by
    touchCellLastTime(), and the array of the children's last task numbers.
    They derive from _task_number_attribute_name().

    """
    stem = _task_number_attribute_name(task, action_set_index)[: -len("TaskNumber")]
    return (
        f"{stem}FirstTaskNumber",
        f"{stem}LastTaskNumber",
        f"{stem}ChildrenTaskNumbers",
    )


def _copy_task(task: Task) -> Task:
    """!

    Shallow copy of a task with its own lists and dictionaries, so we can
    alter the copy's dependencies without touching the original graph. The
    action sets and the submodels themselves are shared.

    """
    result = copy.copy(task)
    result.dependencies = []
    result.action_sets = list(task.action_sets)
    result.cell_data = list(task.cell_data)
    result.face_data = list(task.face_data)
    result.vertex_data = list(task.vertex_data)
    result.cell_data_access = dict(task.cell_data_access)
    result.face_data_access = dict(task.face_data_access)
    result.vertex_data_access = dict(task.vertex_data_access)
    return result


def _exclusively_writes_cell_data(task: Task) -> bool:
    """!

    True if task declares at least one cell submodel as WRITE or
    READ_AND_WRITE, and no face or vertex submodel as WRITE or
    READ_AND_WRITE. @ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._translate()

    """
    writing_accesses = (Task.DataAccess.WRITE, Task.DataAccess.READ_AND_WRITE)
    writes_cell_data = any(
        access in writing_accesses for access in task.cell_data_access.values()
    )
    writes_other_data = any(
        access in writing_accesses
        for access in list(task.face_data_access.values())
        + list(task.vertex_data_access.values())
    )
    return writes_cell_data and not writes_other_data


def _has_events_after_touch_cell_first_time(task: Task) -> List[str]:
    """!

    List the events which the task's action sets realise and which a
    producer would invoke before its spawned tasks have necessarily
    terminated: unprepareTraversal(), endTraversal() and the
    touchVertexLastTime() and touchFaceLastTime() events. The producer
    spawns touchCellLastTime() as a task. An event counts if the action set yields
    code for it.

    @return [str]
      One entry "<action set name>::<event>" per such event. The list is
      empty if the task can be split safely.

    """
    late_operations = (
        peano4.api.solversteps.ActionSet.OPERATION_END_TRAVERSAL,
        peano4.api.solversteps.ActionSet.OPERATION_TOUCH_VERTEX_LAST_TIME,
        peano4.api.solversteps.ActionSet.OPERATION_TOUCH_FACE_LAST_TIME,
    )
    result = []
    for action_set in task.action_sets:
        if action_set.get_implementation_of_unprepareTraversal().strip() != "":
            result.append(f"{action_set.get_action_set_name()}::unprepareTraversal")
        for operation_name in late_operations:
            if action_set.get_implementation_of_operation(operation_name).strip() != "":
                result.append(f"{action_set.get_action_set_name()}::{operation_name}")
    return result


CHAIN_NAME_SEPARATOR = " to "
"""! Joins the names of the first and last task of a merged chain, see _merge_chains()"""


def _can_be_split_and_merged(task: Task) -> bool:
    """!

    True if _split_cell_tasks() splits the task without a warning and if no
    action set asks for the user to modify it. A task that repeats is
    excluded, too.

    """
    if task.entity != Task.GridEntity.CELL or task.has_to_repeat is not None:
        return False
    if (
        not _exclusively_writes_cell_data(task)
        or task.may_spawn_background_tasks is False
    ):
        return False
    if any(action_set.user_should_modify_template() for action_set in task.action_sets):
        return False
    return (
        task.may_spawn_background_tasks is True
        or not _has_events_after_touch_cell_first_time(task)
    )


def _is_spawned_completely(task: Task) -> bool:
    """!

    True if _spawn_tasks() wraps every action set of the task into a task
    spawning wrapper, i.e. none of its action sets remains a plain action
    set of the producer.

    """
    return all(_is_spawnable(action_set) for action_set in task.action_sets)


def _is_spawnable(action_set: "peano4.api.solversteps.ActionSet") -> bool:
    """!

    True if the action set has a non-empty touchCellFirstTime() or
    touchCellLastTime() body and wants to run in a task.

    """
    return action_set.may_run_in_background_task() and any(
        action_set.get_body_of_operation(operation).strip() != ""
        for operation in (
            peano4.api.solversteps.ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME,
            peano4.api.solversteps.ActionSet.OPERATION_TOUCH_CELL_LAST_TIME,
        )
    )


def _merge_access(
    first: "Task.DataAccess", last: "Task.DataAccess"
) -> "Task.DataAccess":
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


def _merge_two_tasks(first: Task, last: Task) -> Task:
    """!

    Create the task which runs the action sets of first and then the ones of
    last. @ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._merge_chains()

    The merged task depends on whatever first depends on. It does not
    inherit the dependency of other tasks on last, i.e. the caller has to
    redirect them.

    """
    merged = Task(
        name=first.name + CHAIN_NAME_SEPARATOR + last.name,
        entity=Task.GridEntity.CELL,
        may_spawn_background_tasks=(
            True
            if True
            in (first.may_spawn_background_tasks, last.may_spawn_background_tasks)
            else None
        ),
        tags=first.tags | last.tags,
    )
    merged.dependencies = list(first.dependencies)
    merged.action_sets = first.action_sets + last.action_sets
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
        for submodel in first_data + [
            submodel for submodel in last_data if submodel not in first_data
        ]:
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


def _depends_on(task: Task, other: Task) -> bool:
    """!

    True if task depends on other, directly or through other tasks

    @param task: peano4.api.taskgraph.Task
    @param other: peano4.api.taskgraph.Task

    """
    return any(
        dependency is other or _depends_on(dependency, other)
        for dependency in task.dependencies
    )


def _move_marks_to_merged_task(graph: Graph, first: Task, last: Task, merged: Task):
    """!

    Let each task which may share a traversal with first or last share it with
    the merged task. @ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._merge_chains()

    A task which depends on first or last but does not name it keeps its
    marks, as the merged task stands for both. A task which does not depend on
    one of the two needs nothing from it. Has to run before the dependencies
    are redirected to the merged task.

    ## Arguments:

    @param graph: peano4.api.taskgraph.Graph
      The graph holding the tasks whose marks are updated.

    @param first: peano4.api.taskgraph.Task
      The first of the two merged tasks.

    @param last: peano4.api.taskgraph.Task
      The second of the two merged tasks.

    @param merged: peano4.api.taskgraph.Task
      The task which replaces first and last.

    """
    for task in graph.tasks:
        marked = [part for part in (first, last) if part in task.fusable_predecessors]
        if marked and all(
            part in marked or not _depends_on(task, part) for part in (first, last)
        ):
            task.fusable_predecessors = [
                p for p in task.fusable_predecessors if p not in marked
            ] + [merged]


def _merge_chains(graph: Graph) -> Graph:
    """!

    Merge chains of tasks A->B into one task, so the producer spawns the bodies of both

    Let A and B be tasks which the producer-consumer pattern would split, and
    let B depend on A. Without merging, we obtain
    A Producer -> A Consumer -> B Producer -> B Consumer, i.e. the traversal
    waits for A's task in each cell before it spawns B's task. This routine
    merges A and B into one task which holds the action sets of A followed by
    the action sets of B. The producer-consumer split then yields
    AB Producer -> AB Consumer: The producer spawns the bodies of A and B,
    and the body of B depends on the one of A, as
    @ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._spawn_tasks()
    makes each spawned body depend on the one of the previous action set. The
    consumer waits for both. The merged task is called like the first task,
    CHAIN_NAME_SEPARATOR and the last task.

    The routine first removes redundant edges
    (@ref peano4.api.taskgraph.Graph.Graph.remove_redundant_edges()), as an
    edge that skips a task would else prevent a merge. It then merges A and
    B if

    - A is the only task which B depends on. Otherwise, the merged task would
      have to wait for more than A waited for. Other tasks may depend on A,
      too: They wait for the merged task then, i.e. also for B, but B's task
      follows right after A's one and A's consumer had to wait anyway.
      Requiring B to be the only successor of A would keep a kernel such as
      the maximum eigenvalue in a producer of its own, which costs a traversal;
    - both tasks would be split into producer and consumer
      (@ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._can_be_split_and_merged()),
      and the merged task is still a task which exclusively writes cell
      data;
    - all action sets of B are wrapped into a task spawning wrapper. A plain
      action set of a producer is invoked while the spawned tasks still run.
      In the merged task it would hence run while the body of A runs, though
      it used to run after A has terminated. Plain action sets of A are fine.

    The merge repeats, i.e. a chain A->B->C becomes one task. If several tasks
    depend on A only, they are merged one after the other, and their spawned
    tasks run one after the other, too.

    Marks on a task C
    (@ref peano4.api.taskgraph.Task.Task.may_share_traversal_with()) move to the
    merged task if C names A or B and also names each of the two it depends on.
    The merged task itself carries no marks.

    Data is merged
    such that the merged task loads what A loads and stores what B stores
    (@ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._merge_access()).
    Faces and vertices are only read, i.e. B reads them when A is spawned, which
    is the same data, as A cannot write them.

    The graph passed in remains untouched. The routine works on copies.

    @param graph: peano4.api.taskgraph.Graph

    @return peano4.api.taskgraph.Graph
      A new graph. Tasks which are not merged are copies of the original tasks.

    """
    copies = {task: _copy_task(task) for task in graph.tasks}
    for task, copy_of_task in copies.items():
        copy_of_task.dependencies = [
            copies.get(dependency, dependency) for dependency in task.dependencies
        ]
        copy_of_task.fusable_predecessors = [
            copies.get(marked, marked) for marked in task.fusable_predecessors
        ]
    result = Graph()
    result.tasks = list(copies.values())

    merged_something = True
    while merged_something:
        merged_something = False
        result.remove_redundant_edges()
        for last in result.tasks:
            if len(last.dependencies) != 1 or last.dependencies[0] not in result.tasks:
                continue
            first = last.dependencies[0]
            if not (
                _can_be_split_and_merged(first)
                and _can_be_split_and_merged(last)
                and _is_spawned_completely(last)
            ):
                continue
            merged = _merge_two_tasks(first, last)
            if not _exclusively_writes_cell_data(merged):
                continue
            _move_marks_to_merged_task(result, first, last, merged)
            for task in result.tasks:
                task.dependencies = list(
                    dict.fromkeys(
                        merged if dependency in (first, last) else dependency
                        for dependency in task.dependencies
                    )
                )
            result.tasks[result.tasks.index(first)] = merged
            result.tasks.remove(last)
            merged_something = True
            break
    return result


def _split_cell_tasks(graph: Graph):
    """!

    Build the producer-consumer graph. @ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._translate()

    @return (peano4.api.taskgraph.Graph, [(Task, Task, Task)])
      The new graph and the list of (original task, producer, consumer)
      triples. Producer and consumer must not be fused.

    """
    producer_of_task = {}
    consumer_of_task = {}
    for task in graph.tasks:
        producer_of_task[task] = _copy_task(task)
        if (
            task.may_spawn_background_tasks is False
            or task.may_spawn_tasks_within_traversal_but_has_to_wait_in_endTraversal
            or not _exclusively_writes_cell_data(task)
        ):
            continue
        late_events = _has_events_after_touch_cell_first_time(task)
        if late_events and task.may_spawn_background_tasks is not True:
            peano4.api.Logger().log(
                f"Warning: Task {task.name} is not split into a producer and a consumer task, as a split-up might be unsafe: "
                f"The producer's spawned tasks might still run when the following events are invoked: "
                + ", ".join(late_events)
                + f". Set may_spawn_background_tasks=True on task {task.name} to enforce the split.",
                peano4.api.LoggerPrintOption.ALWAYS_PRINT,
            )
            continue
        producer_of_task[task].name = f"{task.name} Producer"
        consumer = Task(name=f"{task.name} Consumer", entity=Task.GridEntity.CELL)
        for submodel in task.cell_data:
            if task.cell_data_access[submodel] in (
                Task.DataAccess.WRITE,
                Task.DataAccess.READ_AND_WRITE,
            ):
                consumer.use_cell(submodel, Task.DataAccess.READ_AND_WRITE)
        consumer_of_task[task] = consumer

    result = Graph()
    for task in graph.tasks:
        producer = producer_of_task[task]
        # The marks name tasks of the incoming graph. A task runs after the
        # consumer of a split predecessor, i.e. this is what it may share a
        # traversal with
        producer.fusable_predecessors = [
            consumer_of_task.get(marked, producer_of_task.get(marked, marked))
            for marked in task.fusable_predecessors
        ]
        for dependency in task.dependencies:
            # Depend on whatever finishes the dependency: its consumer if
            # it has been split, otherwise the (copied) task itself
            producer.add_dependency(
                consumer_of_task.get(dependency, producer_of_task[dependency])
            )
        result.add_task(producer)
        if task in consumer_of_task:
            consumer = consumer_of_task[task]
            consumer.add_dependency(producer)
            result.add_task(consumer)

    split_tasks = [
        (task, producer_of_task[task], consumer_of_task[task])
        for task in graph.tasks
        if task in consumer_of_task
    ]
    return result, split_tasks


def _non_static_attribute_names(attributes: str) -> List[str]:
    """!

    Names of the non-static attributes declared in the C++ snippet returned
    by an action set's get_attributes(). This is a heuristic: We split the
    snippet into statements, skip all statements which are static or
    contain a bracket (functions), and take the last identifier before an
    optional array size or initialisation.

    """
    attributes = re.sub(r"/\*.*?\*/", "", attributes, flags=re.S)
    attributes = re.sub(r"//[^\n]*", "", attributes)
    result = []
    for statement in attributes.split(";"):
        words = statement.split()
        if not words or "static" in words or "(" in statement:
            continue
        match = re.search(
            r"([A-Za-z_]\w*)\s*(\[[^\]]*\]\s*)*(=.*)?$", statement.strip(), re.S
        )
        if match:
            result.append(match.group(1))
    return result


def _generator_name(submodel) -> str:
    """!

    Name of the generator class which realises the submodel in C++.

    """
    generator = getattr(submodel, "generator", None)
    return "no generator" if generator is None else type(generator).__name__


def _is_held_via_smart_pointer(submodel) -> bool:
    """!

    True if the submodel's generator holds the data via a smart pointer,
    i.e. if copies of a C++ object share the data rather than cloning it.

    """
    return "SmartPointer" in _generator_name(submodel)


_SMART_POINTER_HINT = (
    "Realise the data via a smart-pointer generator, e.g. peano4.api.datamodel.PatchToDoubleArrayWithSmartPointer. "
    "Heap-based generators such as peano4.api.datamodel.PatchToDoubleArrayOnHeap do not suffice, as they deep-copy "
    "their data whenever an object is copied, and Peano copies the objects when it moves them between its stacks."
)


def _enumerators_used_by(task: Task, task_body: str):
    """!

    Names of the vertex and face enumerators which a task body might use,
    i.e. which occur in the generated C++ text. They are realised as
    peano4::datamanagement::FaceEnumerator or
    peano4::datamanagement::VertexEnumerator and hold pointers into Peano's
    stacks, so the spawned task has to capture copies
    (@ref peano4.api.taskgraph.compiler.SpawnCellTaskActionSet.SpawnCellTaskActionSet).

    @return ([str], [str])
      Names of the face enumerators and of the vertex enumerators.

    """
    face_enumerators = [
        f"{prefix}{submodel.name}"
        for prefix in ("fineGridFaces", "coarseGridFaces")
        for submodel in task.face_data
        if re.search(rf"\b{prefix}{submodel.name}\b", task_body)
    ]
    vertex_enumerators = [
        f"{prefix}{submodel.name}"
        for prefix in ("fineGridVertices", "coarseGridVertices")
        for submodel in task.vertex_data
        if re.search(rf"\b{prefix}{submodel.name}\b", task_body)
    ]
    return face_enumerators, vertex_enumerators


def _warn_about_unsafe_task(
    task: Task,
    action_set_index: int,
    action_set: "peano4.api.solversteps.ActionSet",
    task_body: str,
):
    """!

    Issue the warnings about task bodies which might not
    be safe. @ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._translate()

    We do not inspect the code. We only search the generated C++ text for
    the names of data and attributes, i.e. the warnings say that a task
    might access something.

    """
    logger = peano4.api.Logger()
    description = f"action set {action_set_index} ({action_set.get_action_set_name()}) of task {task.name}"

    for accessor in ("fineGridCell", "coarseGridCell"):
        for submodel in task.cell_data:
            if (
                f"{accessor}{submodel.name}" in task_body
                and not _is_held_via_smart_pointer(submodel)
            ):
                logger.warn_and_confirm(
                    f"The touchCellFirstTime() task of {description} might access cell data {submodel.name} ({accessor}{submodel.name}). "
                    f"{submodel.name} is realised via the generator {_generator_name(submodel)}, which does not hold its data via a smart "
                    f"pointer. The task captures the cell data by value, i.e. it works on a copy, and all writes are lost. "
                    + _SMART_POINTER_HINT
                )

    face_enumerators, vertex_enumerators = _enumerators_used_by(task, task_body)
    for kind, submodels, enumerators, prefixes, enumerator_type in (
        (
            "face",
            task.face_data,
            face_enumerators,
            ("fineGridFaces", "coarseGridFaces"),
            "peano4::datamanagement::FaceHeapDataEnumerator",
        ),
        (
            "vertex",
            task.vertex_data,
            vertex_enumerators,
            ("fineGridVertices", "coarseGridVertices"),
            "peano4::datamanagement::VertexHeapDataEnumerator",
        ),
    ):
        for submodel in submodels:
            for enumerator in [
                f"{prefix}{submodel.name}"
                for prefix in prefixes
                if f"{prefix}{submodel.name}" in enumerators
            ]:
                if not _is_held_via_smart_pointer(submodel):
                    logger.warn_and_confirm(
                        f"The touchCellFirstTime() task of {description} might access {kind} data {submodel.name} via {enumerator}. "
                        f"The task therefore captures {enumerator} as {enumerator_type}, which copies the {kind}s. {submodel.name} is "
                        f"realised via the generator {_generator_name(submodel)}, which does not hold its data via a smart pointer, i.e. "
                        f"the copies are deep: The task reads the data as it was when the task has been spawned, and all writes are lost. "
                        + _SMART_POINTER_HINT
                    )

    for attribute_name in _non_static_attribute_names(action_set.get_attributes()):
        if re.search(rf"\b{attribute_name}\b", task_body):
            logger.warn_and_confirm(
                f"The touchCellFirstTime() task of {description} might use the non-static attribute {attribute_name}. The task then "
                f"accesses an action set object which is destroyed after the producer's mesh traversal."
            )


def _spawn_tasks(split_tasks, task_labels: "peano4.api.datamodel.DaStGen2"):
    """!

    Make the producers spawn tasks and the consumers wait for them, and add
    one task number per spawning action set to the task labels.
    @ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._translate()

    @param split_tasks: [(Task, Task, Task)]
      Triples of original task, producer and consumer.

    @param task_labels: peano4.api.datamodel.DaStGen2
      The task labels. This routine adds the attributes.

    @return int
      Number of attributes added to the task labels.

    """
    logger = peano4.api.Logger()
    number_of_task_numbers = 0
    for task, producer, consumer in split_tasks:
        user_action_sets = [
            action_set
            for action_set in task.action_sets
            if action_set.user_should_modify_template()
        ]
        if user_action_sets:
            logger.warn_and_confirm(
                f"Task {task.name} holds action sets which the user has to modify ("
                + ", ".join(
                    action_set.get_action_set_name() for action_set in user_action_sets
                )
                + "). The task is split into producer and consumer, but spawns no tasks."
            )
            continue

        producer_action_sets = []
        consumer_action_sets = []
        previous_first_task_attribute_name = None
        previous_last_task_attribute_name = None
        for action_set_index, action_set in enumerate(task.action_sets):
            if not _is_spawnable(action_set):
                # Nothing to spawn, or not worth spawning: The action set
                # remains a plain action set of the producer and is not part
                # of the producer-consumer pattern
                producer_action_sets.append(action_set)
                continue

            task_body = "\n".join(
                action_set.get_body_of_operation(operation)
                for operation in (
                    peano4.api.solversteps.ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME,
                    peano4.api.solversteps.ActionSet.OPERATION_TOUCH_CELL_LAST_TIME,
                )
            )
            _warn_about_unsafe_task(task, action_set_index, action_set, task_body)
            first_name, last_name, children_name = _task_attribute_names(
                task, action_set_index
            )
            print("Fist Name: ", first_name)
            task_labels.data.add_attribute(
                dastgen2.attributes.Integer(name=first_name, initval="-1")
            )
            task_labels.data.add_attribute(
                dastgen2.attributes.Integer(name=last_name, initval="-1")
            )
            task_labels.data.add_attribute(
                dastgen2.attributes.IntegerArray(
                    name=children_name, cardinality="ThreePowerD"
                )
            )
            number_of_task_numbers += 1

            face_enumerators, vertex_enumerators = _enumerators_used_by(task, task_body)
            producer_action_set = SpawnCellTaskActionSet(
                action_set,
                task_labels.name,
                first_name,
                last_name,
                children_name,
                previous_first_task_attribute_name,
                previous_last_task_attribute_name,
                face_enumerators,
                vertex_enumerators,
                task_name=task.name,
            )
            producer_action_sets.append(producer_action_set)
            consumer_action_sets.append(WaitForCellTaskActionSet(producer_action_set))
            previous_first_task_attribute_name = first_name
            if producer_action_set.has_body_of(
                peano4.api.solversteps.ActionSet.OPERATION_TOUCH_CELL_LAST_TIME
            ):
                previous_last_task_attribute_name = last_name

        producer.action_sets = producer_action_sets
        consumer.action_sets = consumer_action_sets

        if previous_first_task_attribute_name is not None:
            producer.use_cell(task_labels, Task.DataAccess.WRITE)
            # The consumer only reads the label. Its reset to NoNumber is not
            # needed downstream, as every producer sets the label in each
            # sweep. Declaring READ_AND_WRITE would make the labels persist
            # into the next producer and, through it, into unrelated steps.
            consumer.use_cell(task_labels, Task.DataAccess.READ_AND_DISCARD)

    return number_of_task_numbers
