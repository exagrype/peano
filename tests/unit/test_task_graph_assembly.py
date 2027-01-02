import pytest

import peano4.api.solversteps
from peano4.api.taskgraph import Graph, Task
from peano4.api.taskgraph.compiler import TaskGraphAssembly
from peano4.api.taskgraph.compiler import Compilers
from peano4.api.taskgraph.compiler.SpawnTaskActionSet import SpawnTaskActionSet
from peano4.api.taskgraph.compiler.WaitForTasksActionSet import WaitForTasksActionSet
from peano4.api.taskgraph.compiler.TaskAssemblyBarrierActionSet import (
    TaskAssemblyBarrierActionSet,
)

ActionSet = peano4.api.solversteps.ActionSet
Entity = Task.GridEntity
Operation = ActionSet


class _ActionSet:
    """! Duck-typed action set with a body per event"""

    def __init__(self, name, bodies=None, guards=None, may_run_in_task=True):
        self.name = name
        self.bodies = dict(bodies or {})
        self.guards = dict(guards or {})
        self.may_run_in_task = may_run_in_task
        self.descend_invocation_order = 0
        self.parallel = False

    def get_action_set_name(self):
        return self.name

    def get_stateless_task_condition(self):
        return None

    def get_fused_body_of_operation(self, operation_name):
        return None

    def get_body_of_operation(self, operation_name):
        return self.bodies.get(operation_name, "")

    def get_guard_of_operation(self, operation_name):
        return self.guards.get(operation_name, "true")

    def get_implementation_of_operation(self, operation_name):
        return self.get_body_of_operation(operation_name)

    def get_implementation_of_prepareTraversal(self):
        return ""

    def get_implementation_of_unprepareTraversal(self):
        return ""

    def get_body_of_prepareTraversal(self):
        return ""

    def get_body_of_unprepareTraversal(self):
        return ""

    def get_body_of_createGridControlEventsForNextTraversal(self):
        return ""

    def get_implementation_of_createGridControlEventsForNextTraversal(self):
        return ""

    def get_constructor_body(self):
        return ""

    def get_destructor_body(self):
        return ""

    def get_static_initialisations(self, full_qualified_classname):
        return ""

    def get_attributes(self):
        return ""

    def get_includes(self):
        return ""

    def may_run_in_background_task(self):
        return self.may_run_in_task

    def user_should_modify_template(self):
        return False


SIX_EVENTS = {
    Operation.OPERATION_TOUCH_VERTEX_FIRST_TIME: "vertexFirst();",
    Operation.OPERATION_TOUCH_VERTEX_LAST_TIME: "vertexLast();",
    Operation.OPERATION_TOUCH_FACE_FIRST_TIME: "faceFirst();",
    Operation.OPERATION_TOUCH_FACE_LAST_TIME: "faceLast();",
    Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "cellFirst();",
    Operation.OPERATION_TOUCH_CELL_LAST_TIME: "cellLast();",
}


def _task(name, bodies, entity=Entity.CELL, **kwargs):
    task = Task(name, entity)
    task.add_action_set(_ActionSet(f"{name}Actions", bodies, **kwargs))
    return task


def _compile(*tasks, fusion=False):
    graph = Graph()
    for task in tasks:
        graph.add_task(task)
    translate = (
        TaskGraphAssembly.translate_with_fusion
        if fusion
        else TaskGraphAssembly.translate_with_sequential
    )
    return translate(graph, "Probe", None)


def _wrappers(steps):
    return [
        action_set
        for step in steps
        for action_set in step.action_sets
        if isinstance(action_set, SpawnTaskActionSet)
    ]


def _wrapper_of(*tasks, **kwargs):
    return _wrappers(_compile(*tasks, **kwargs))[0]


def _code(wrapper, operation):
    return wrapper.get_implementation_of_operation(operation)


def test_every_mesh_task_is_split_into_producer_and_consumer():
    first = _task("First", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "a();"})
    second = _task("Second", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "b();"})
    second.add_dependency(first)
    steps = _compile(first, second)
    names = [step.name for step in steps]
    assert len(steps) == 4
    suffixes = (TaskGraphAssembly.PRODUCER_SUFFIX, TaskGraphAssembly.CONSUMER_SUFFIX)
    for task_name in ("First", "Second"):
        for suffix in suffixes:
            assert any(task_name in name and suffix.strip() in name for name in names)
    # The second task follows the consumer of the first one
    assert names.index("Probe_First_Consumer") < names.index("Probe_Second_Producer")


def test_each_of_the_six_events_is_spawned_as_task():
    wrapper = _wrapper_of(_task("All", SIX_EVENTS, entity=Entity.CELL))
    for operation, body in SIX_EVENTS.items():
        code = _code(wrapper, operation)
        assert "spawnTask" in code, operation
        assert body in code, operation


def test_first_and_last_event_hold_independent_numbers():
    wrapper = _wrapper_of(_task("Cells", SIX_EVENTS))
    attributes = wrapper.attributes[TaskGraphAssembly.CELL]
    assert attributes.first != attributes.last
    first = _code(wrapper, Operation.OPERATION_TOUCH_CELL_FIRST_TIME)
    last = _code(wrapper, Operation.OPERATION_TOUCH_CELL_LAST_TIME)
    # The last number is reserved in the first touch, as the parent needs it
    assert "set" + attributes.last[0].upper() + attributes.last[1:] in first
    assert "firstTaskNumber" in first
    assert attributes.last[0].upper() + attributes.last[1:] in last


def test_task_without_last_event_has_no_last_task():
    wrapper = _wrapper_of(
        _task("Cells", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "a();"})
    )
    assert "spawnTask" not in _code(wrapper, Operation.OPERATION_TOUCH_CELL_LAST_TIME)
    assert wrapper.attributes[TaskGraphAssembly.CELL].children is None


def test_last_task_is_empty_task_if_its_guard_fails():
    wrapper = _wrapper_of(
        _task(
            "Cells",
            {Operation.OPERATION_TOUCH_CELL_LAST_TIME: "a();"},
            guards={
                Operation.OPERATION_TOUCH_CELL_LAST_TIME: "marker.hasBeenRefined()"
            },
        )
    )
    code = _code(wrapper, Operation.OPERATION_TOUCH_CELL_LAST_TIME)
    assert "if (marker.hasBeenRefined())" in code
    assert "spawnEmptyTask" in code


def test_cells_depend_on_parent_and_children():
    wrapper = _wrapper_of(_task("Cells", SIX_EVENTS))
    attributes = wrapper.attributes[TaskGraphAssembly.CELL]
    first = _code(wrapper, Operation.OPERATION_TOUCH_CELL_FIRST_TIME)
    last = _code(wrapper, Operation.OPERATION_TOUCH_CELL_LAST_TIME)
    labels = wrapper.labels[TaskGraphAssembly.CELL]
    # Parent to child: the first task waits for the parent's first task
    assert f"coarseGridCell{labels}.get" in first
    # Child to parent: the child writes its last number into the parent
    assert f"coarseGridCell{labels}.set" in first
    assert "getIndexWithinParentCell" in first
    # The last task waits for all children
    assert attributes.children[0].upper() + attributes.children[1:] in last
    assert "ThreePowerD" in last


def test_faces_and_vertices_register_with_their_coarse_entities():
    wrapper = _wrapper_of(_task("Mesh", SIX_EVENTS))
    face = _code(wrapper, Operation.OPERATION_TOUCH_FACE_FIRST_TIME)
    vertex = _code(wrapper, Operation.OPERATION_TOUCH_VERTEX_FIRST_TIME)
    assert "coarseGridFaces" in face and "getIndexWithinParentFace" in face
    assert "coarseGridVertices" in vertex and "coincidesWithCoarseGridVertex" in vertex


def test_cell_depends_on_the_first_tasks_of_its_faces_and_vertices():
    wrapper = _wrapper_of(_task("Mesh", SIX_EVENTS))
    first = _code(wrapper, Operation.OPERATION_TOUCH_CELL_FIRST_TIME)
    assert "fineGridVertices" in first and "fineGridFaces" in first
    face = _code(wrapper, Operation.OPERATION_TOUCH_FACE_FIRST_TIME)
    assert "fineGridVertices" in face


def test_face_and_vertex_last_tasks_wait_for_the_cells_around():
    wrapper = _wrapper_of(_task("Mesh", SIX_EVENTS))
    for kind in (TaskGraphAssembly.VERTEX, TaskGraphAssembly.FACE):
        around = wrapper.attributes[kind].around
        assert around is not None
        assert around[0].upper() + around[1:] in _code(
            wrapper,
            Operation.OPERATION_TOUCH_VERTEX_LAST_TIME
            if kind == TaskGraphAssembly.VERTEX
            else Operation.OPERATION_TOUCH_FACE_LAST_TIME,
        )
    # The cell announces its tasks
    cell = _code(wrapper, Operation.OPERATION_TOUCH_CELL_FIRST_TIME)
    assert "getIndexOfCellAroundVertex" in cell
    assert "getIndexOfCellAroundFace" in cell


def test_no_bookkeeping_for_cells_if_nobody_waits_for_them():
    wrapper = _wrapper_of(
        _task("Cells", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "a();"})
    )
    assert TaskGraphAssembly.FACE not in wrapper.attributes
    assert TaskGraphAssembly.VERTEX not in wrapper.attributes
    assert "getIndexOfCellAround" not in _code(
        wrapper, Operation.OPERATION_TOUCH_CELL_FIRST_TIME
    )


def test_destroying_persistent_entities_waits_for_their_tasks():
    wrapper = _wrapper_of(
        _task(
            "Mesh",
            {
                **SIX_EVENTS,
                Operation.OPERATION_DESTROY_PERSISTENT_FACE: "destroyFace();",
                Operation.OPERATION_DESTROY_CELL: "destroyCell();",
            },
        )
    )
    for operation, body in (
        (Operation.OPERATION_DESTROY_PERSISTENT_FACE, "destroyFace();"),
        (Operation.OPERATION_DESTROY_CELL, "destroyCell();"),
    ):
        code = _code(wrapper, operation)
        assert "waitForAndReleaseTask" in code
        assert code.index("waitForAndReleaseTask") < code.index(body)


def test_new_cells_wait_for_the_first_tasks_of_the_parent_cell():
    wrapper = _wrapper_of(
        _task(
            "Mesh",
            {
                **SIX_EVENTS,
                Operation.OPERATION_CREATE_CELL: "interpolate();",
                Operation.OPERATION_DESTROY_CELL: "restrict();",
            },
        )
    )
    labels = wrapper.labels[TaskGraphAssembly.CELL]
    for operation, body in (
        (Operation.OPERATION_CREATE_CELL, "interpolate();"),
        (Operation.OPERATION_DESTROY_CELL, "restrict();"),
    ):
        code = _code(wrapper, operation)
        assert f"coarseGridCell{labels}" in code and "waitForTask(" in code
        assert code.index("waitForTask(") < code.index(body)


def test_global_events_wait_for_all_tasks():
    wrapper = _wrapper_of(
        _task(
            "Cells",
            {
                Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "a();",
                Operation.OPERATION_END_TRAVERSAL: "reduce();",
            },
        )
    )
    code = _code(wrapper, Operation.OPERATION_END_TRAVERSAL)
    assert "waitForAllTasks" in code
    assert code.index("waitForAllTasks") < code.index("reduce();")


def test_producer_keeps_the_events_of_the_original_action_sets():
    task = _task("Cells", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "a();"})
    steps = _compile(task)
    # The wrappers reset arrays in other events, but the compiler must not see these events
    producers = [
        step
        for step in steps
        if step.name.endswith(
            TaskGraphAssembly.PRODUCER_SUFFIX.strip().replace(" ", "_")
        )
    ]
    assert len(producers) == 1
    graph = Graph()
    graph.add_task(task)
    assembly = TaskGraphAssembly._Assembly(graph, "Probe")
    assembly.build()
    producer = [
        t
        for t in assembly.result.tasks
        if t.name.endswith(TaskGraphAssembly.PRODUCER_SUFFIX)
    ][0]
    assert producer.events == task.events
    assert producer.event_label == task.event_label


def test_consumer_waits_in_the_first_touch_of_every_entity():
    task = _task("Mesh", SIX_EVENTS)
    steps = _compile(task)
    consumer = [
        a
        for step in steps
        for a in step.action_sets
        if isinstance(a, WaitForTasksActionSet)
    ][0]
    for kind in (
        TaskGraphAssembly.VERTEX,
        TaskGraphAssembly.FACE,
        TaskGraphAssembly.CELL,
    ):
        assert kind in consumer.kinds()
    for operation in (
        Operation.OPERATION_TOUCH_VERTEX_FIRST_TIME,
        Operation.OPERATION_TOUCH_FACE_FIRST_TIME,
        Operation.OPERATION_TOUCH_CELL_FIRST_TIME,
    ):
        assert "waitForAndReleaseTask" in consumer.get_implementation_of_operation(
            operation
        )
    assert (
        consumer.get_implementation_of_operation(
            Operation.OPERATION_TOUCH_CELL_LAST_TIME
        )
        == ""
    )
    assert "return" in consumer.get_body_of_createGridControlEventsForNextTraversal()


def test_labels_are_written_by_producers_and_discarded_by_consumers():
    steps = _compile(_task("Mesh", SIX_EVENTS))
    producer, consumer = steps
    for step, access in (
        (producer, Task.DataAccess.WRITE),
        (consumer, Task.DataAccess.READ_AND_DISCARD),
    ):
        for accesses in (
            step.vertex_data_access,
            step.face_data_access,
            step.cell_data_access,
        ):
            assert list(accesses.values()) == [access]


def test_fused_step_with_consumer_and_producer_reads_and_writes_the_labels():
    first = _task("First", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "a();"})
    second = _task("Second", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "b();"})
    second.add_dependency(first)
    steps = _compile(first, second, fusion=True)
    fused = [
        step
        for step in steps
        if any(isinstance(a, WaitForTasksActionSet) for a in step.action_sets)
        and any(isinstance(a, SpawnTaskActionSet) for a in step.action_sets)
    ]
    assert len(fused) == 1
    assert list(fused[0].cell_data_access.values()) == [Task.DataAccess.READ_AND_WRITE]


def test_labels_do_not_keep_independent_face_tasks_from_fusing():
    first = _task(
        "First", {Operation.OPERATION_TOUCH_FACE_LAST_TIME: "a();"}, entity=Entity.FACE
    )
    second = _task(
        "Second", {Operation.OPERATION_TOUCH_FACE_LAST_TIME: "b();"}, entity=Entity.FACE
    )
    steps = _compile(first, second, fusion=True)
    producers = [
        step
        for step in steps
        if any(isinstance(a, SpawnTaskActionSet) for a in step.action_sets)
    ]
    assert len(producers) == 1
    assert (
        len([a for a in producers[0].action_sets if isinstance(a, SpawnTaskActionSet)])
        == 2
    )


def test_tasks_that_have_to_run_on_the_main_thread_are_not_split():
    repeating = Task("Repeating", Entity.CELL, task_has_to_repeat="true")
    repeating.add_action_set(
        _ActionSet("A", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "a();"})
    )
    main_thread = _task(
        "MainThread",
        {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "a();"},
        may_run_in_task=False,
    )
    opt_out = _task("OptOut", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "a();"})
    opt_out.may_spawn_background_tasks = False
    steps = _compile(repeating, main_thread, opt_out)
    assert len(steps) == 3
    assert not _wrappers(steps)


def test_later_task_depends_on_the_numbers_of_the_tasks_it_depends_on():
    first = _task(
        "First",
        {Operation.OPERATION_TOUCH_VERTEX_FIRST_TIME: "a();"},
        entity=Entity.VERTEX,
    )
    second = _task("Second", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "b();"})
    second.add_dependency(first)
    wrappers = _wrappers(_compile(first, second, fusion=True))
    assert len(wrappers) == 2
    code = _code(wrappers[1], Operation.OPERATION_TOUCH_CELL_FIRST_TIME)
    vertex_attribute = wrappers[0].attributes[TaskGraphAssembly.VERTEX].first
    assert vertex_attribute[0].upper() + vertex_attribute[1:] in code


def test_all_compilers_are_registered_under_their_names():
    assert (
        Compilers.COMPILERS["assembly"] is TaskGraphAssembly.translate_with_sequential
    )
    assert (
        Compilers.COMPILERS["assembly-fusion"]
        is TaskGraphAssembly.translate_with_fusion
    )
    assert "fusion" in Compilers.COMPILERS and "sequential" in Compilers.COMPILERS


def test_consumer_declares_no_data_but_stays_away_from_conflicting_followers():
    class _Submodel:
        def __init__(self, name):
            self.name = name
            self.generator = None

    faces = _Submodel("Q")
    reading = _task("Reading", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "a();"})
    reading.use_face(faces, Task.DataAccess.READ_AND_DISCARD)
    writing = _task("Writing", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "b();"})
    writing.use_face(faces, Task.DataAccess.WRITE)
    writing.add_dependency(reading)
    unrelated = _task("Unrelated", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "c();"})
    unrelated.add_dependency(reading)
    graph = Graph()
    for task in (reading, writing, unrelated):
        graph.add_task(task)
    assembly = TaskGraphAssembly._Assembly(graph, "Probe")
    assembly.build()
    consumers = [
        t
        for t in assembly.result.tasks
        if t.name.endswith(TaskGraphAssembly.CONSUMER_SUFFIX)
    ]
    # A declaration would load or store data which the producer discards: Peano relays data strictly alternating
    for consumer in consumers:
        assert not consumer.face_data and not consumer.vertex_data
    # The consumer of the reader must not share a traversal with the writer, but it can with the other follower
    assert len(assembly.hazard_pairs) == 1
    consumer, follower = assembly.hazard_pairs[0]
    assert consumer.name.startswith("Reading") and follower.name.startswith("Writing")
    steps = _compile(reading, writing, unrelated, fusion=True)
    for step in steps:
        names = step.name
        assert not ("Reading_Consumer" in names and "Writing_Producer" in names)


def test_tasks_sharing_temporary_data_are_merged_into_one_traversal():
    class _Submodel:
        def __init__(self, name):
            self.name = name
            self.generator = None

    update = _Submodel("Update")
    clearing = _task(
        "Clearing",
        {Operation.OPERATION_TOUCH_FACE_FIRST_TIME: "clear();"},
        entity=Entity.FACE,
    )
    clearing.use_face(update, Task.DataAccess.TEMPORARY)
    projection = _task(
        "Projection", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "project();"}
    )
    projection.use_face(update, Task.DataAccess.TEMPORARY)
    projection.add_dependency(clearing)
    follower = _task(
        "Follower", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "follow();"}
    )
    follower.add_dependency(projection)
    graph = Graph()
    for task in (clearing, projection, follower):
        graph.add_task(task)
    merged = TaskGraphAssembly._merge_tasks_sharing_temporary_data(graph)
    assert len(merged.tasks) == 2
    assert [t.name for t in merged.tasks][0] == (
        "Clearing" + TaskGraphAssembly.MERGE_NAME_SEPARATOR + "Projection"
    )
    # Clearing runs before the projection within one task
    assert [a.get_action_set_name() for a in merged.tasks[0].action_sets] == [
        "ClearingActions",
        "ProjectionActions",
    ]
    assert merged.tasks[0].face_data_access[update] == Task.DataAccess.TEMPORARY
    assert merged.tasks[1].dependencies == [merged.tasks[0]]
    # The original graph is untouched
    assert len(graph.tasks) == 3
    steps = _compile(clearing, projection, follower, fusion=True)
    producers = [
        s
        for s in steps
        if any(isinstance(a, SpawnTaskActionSet) for a in s.action_sets)
    ]
    first_producer = [
        a for a in producers[0].action_sets if isinstance(a, SpawnTaskActionSet)
    ]
    assert len(first_producer) == 2


def test_tasks_are_not_merged_if_somebody_else_depends_on_the_first_one():
    class _Submodel:
        def __init__(self, name):
            self.name = name
            self.generator = None

    update = _Submodel("Update")
    first = _task(
        "First", {Operation.OPERATION_TOUCH_FACE_FIRST_TIME: "a();"}, entity=Entity.FACE
    )
    first.use_face(update, Task.DataAccess.TEMPORARY)
    second = _task("Second", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "b();"})
    second.use_face(update, Task.DataAccess.TEMPORARY)
    second.add_dependency(first)
    third = _task("Third", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "c();"})
    third.add_dependency(first)
    graph = Graph()
    for task in (first, second, third):
        graph.add_task(task)
    assert len(TaskGraphAssembly._merge_tasks_sharing_temporary_data(graph).tasks) == 3


def test_all_entities_take_their_task_numbers_from_one_enumerator():
    # Different tarch::multicore::TaskEnumerator instances do not hand out disjoint
    # numbers: A face task and a cell task would get the same number and wait for each other
    wrapper = _wrapper_of(_task("Mesh", SIX_EVENTS))
    for operation in SIX_EVENTS:
        code = _code(wrapper, operation)
        assert ".getTaskEnumerator()" not in code.replace(
            "taskassembly::getTaskEnumerator()", ""
        ), operation
    assert "taskassembly::getTaskEnumerator().getNumber()" in _code(
        wrapper, Operation.OPERATION_TOUCH_FACE_FIRST_TIME
    )
    graph = Graph()
    graph.add_task(_task("Mesh", SIX_EVENTS))
    assembly = TaskGraphAssembly._Assembly(graph, "Probe")
    assembly.build()
    for labels in assembly.labels.values():
        assert "taskEnumerator" not in str(labels.data)


def _chain(*tasks):
    for earlier, later in zip(tasks, tasks[1:]):
        later.add_dependency(earlier)
    graph = Graph()
    for task in tasks:
        graph.add_task(task)
    return graph


def _cell_task(name, **kwargs):
    return _task(
        name,
        {
            Operation.OPERATION_TOUCH_CELL_FIRST_TIME: f"{name.lower()}();",
            Operation.OPERATION_TOUCH_CELL_LAST_TIME: f"{name.lower()}Last();",
        },
        **kwargs,
    )


def _concatenated(graph):
    return TaskGraphAssembly.translate_with_concatenation_and_sequential(
        graph, "Probe", None
    )


def _names(steps):
    return [step.name for step in steps]


def _barriers(step):
    return [
        a for a in step.action_sets if isinstance(a, TaskAssemblyBarrierActionSet)
    ]


def _consumers(steps):
    return [
        a for s in steps for a in s.action_sets if isinstance(a, WaitForTasksActionSet)
    ]


def test_consumers_of_a_chain_vanish_and_the_last_traversal_waits():
    first, second, third = (
        _cell_task("First"),
        _cell_task("Second"),
        _cell_task("Third"),
    )
    steps = _concatenated(_chain(first, second, third))
    assert _names(steps) == [
        "Probe_First_Producer",
        "Probe_Second_Producer",
        "Probe_Third_Producer",
    ]
    assert not _consumers(steps)
    # Cell tasks are carried from traversal to traversal, the last one waits for all and hands the numbers back
    assert not _barriers(steps[0]) and not _barriers(steps[1])
    (barrier,) = _barriers(steps[2])
    assert barrier.release_numbers
    assert "waitForAllTasks" in barrier.get_body_of_operation(
        Operation.OPERATION_END_TRAVERSAL
    )
    assert "getTaskEnumerator().reset()" in barrier.get_body_of_unprepareTraversal()


def test_without_concatenation_every_task_keeps_its_consumer():
    first, second = _cell_task("First"), _cell_task("Second")
    assert len(_compile(first, second)) == 4
    second.dependencies = []
    steps = TaskGraphAssembly.translate_with_sequential(
        _chain(_cell_task("A"), _cell_task("B")), "Probe", None
    )
    assert len(steps) == 4
    assert not any(_barriers(step) for step in steps)


def test_the_follower_depends_on_the_numbers_of_the_removed_consumer():
    first, second = _cell_task("First"), _cell_task("Second")
    steps = _concatenated(_chain(first, second))
    wrappers = _wrappers(steps)
    code = _code(wrappers[1], Operation.OPERATION_TOUCH_CELL_FIRST_TIME)
    first_attributes = wrappers[0].attributes[TaskGraphAssembly.CELL]
    assert first_attributes.first[0].upper() + first_attributes.first[1:] in code
    # The last task of the first task runs, too: Its consumer has gone
    assert first_attributes.last[0].upper() + first_attributes.last[1:] in code


def test_the_labels_carry_the_numbers_from_producer_to_producer():
    steps = _concatenated(_chain(_cell_task("First"), _cell_task("Second")))
    producer_of_first, producer_of_second = steps
    assert list(producer_of_first.cell_data_access.values()) == [Task.DataAccess.WRITE]
    # Nobody loads the labels after the last producer: Peano must not store them
    assert list(producer_of_second.cell_data_access.values()) == [
        Task.DataAccess.READ_AND_DISCARD
    ]


def test_labels_which_nobody_loads_are_temporary():
    steps = TaskGraphAssembly.translate_with_concatenation_and_fusion(
        _chain(_cell_task("First"), _cell_task("Second")), "Probe", None
    )
    assert len(steps) == 1
    assert list(steps[0].cell_data_access.values()) == [Task.DataAccess.TEMPORARY]


def test_a_consumer_vanishes_if_several_tasks_follow():
    first = _cell_task("First")
    second, third = _cell_task("Second"), _cell_task("Third")
    second.add_dependency(first)
    third.add_dependency(first)
    graph = Graph()
    for task in (first, second, third):
        graph.add_task(task)
    steps = _concatenated(graph)
    assert not _consumers(steps)
    wrappers = {w.task.name: w for w in _wrappers(steps)}
    # Both followers wait for the tasks of the first one
    for follower in ("Second", "Third"):
        assert wrappers["First"] in wrappers[follower].earlier


def test_a_global_follower_sees_a_barrier_instead_of_a_consumer():
    first = _cell_task("First")
    global_task = Task("Reduction", Entity.GLOBAL_END_OF_STEP)
    steps = _concatenated(_chain(first, global_task))
    assert not _consumers(steps)
    assert _barriers(steps[-1])


def _submodel(name):
    class _Submodel:
        def __init__(self, name):
            self.name = name
            self.generator = None

    return _Submodel(name)


def test_a_main_thread_action_set_of_a_follower_which_uses_the_data_gets_a_traversal_of_its_own():
    faces = _submodel("Q")
    first = _cell_task("First")
    first.use_face(faces, Task.DataAccess.READ_AND_WRITE)
    second = _cell_task("Second")
    second.use_face(faces, Task.DataAccess.READ_AND_DISCARD)
    second.add_action_set(
        _ActionSet(
            "Plain",
            {Operation.OPERATION_CREATE_HANGING_FACE: "interpolate(coarseGridFacesQ);"},
            may_run_in_task=False,
        )
    )
    steps = _concatenated(_chain(first, second))
    assert _names(steps) == ["Probe_First_Producer", "Probe_Second_Producer"]
    # The interpolation does not wait for the tasks of the first task: they finish with the traversal
    assert _barriers(steps[0])


def test_a_main_thread_action_set_of_a_follower_which_does_not_use_the_data_keeps_no_consumer():
    cells, faces = _submodel("Q"), _submodel("F")
    # Bodies which name no submodel use all the data of their task
    first = _task("First", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "a();"})
    first.use_cell(cells, Task.DataAccess.READ_AND_WRITE)
    second = _task("Second", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "b();"})
    second.use_cell(cells, Task.DataAccess.READ_AND_WRITE)
    second.use_face(faces, Task.DataAccess.READ_AND_WRITE)
    second.add_action_set(
        _ActionSet(
            "Plain",
            {Operation.OPERATION_CREATE_HANGING_FACE: "interpolate(coarseGridFacesF);"},
            may_run_in_task=False,
        )
    )
    assert "Probe_First_Consumer" not in _names(_concatenated(_chain(first, second)))


def test_a_traversal_ends_with_a_barrier_if_a_later_traversal_conflicts_on_face_data():
    faces = _submodel("Q")
    first = _cell_task("First")
    first.use_face(faces, Task.DataAccess.READ_AND_DISCARD)
    second = _cell_task("Second")
    third = _cell_task("Third")
    third.use_face(faces, Task.DataAccess.WRITE)
    steps = _concatenated(_chain(first, second, third))
    assert not _consumers(steps)
    # The third task writes faces which the cell tasks of the first one around them read
    assert _barriers(steps[0])
    assert not _barriers(steps[1])


def test_concatenating_compilers_are_registered():
    assert (
        Compilers.COMPILERS["assembly-concatenation"]
        is TaskGraphAssembly.translate_with_concatenation_and_sequential
    )
    assert (
        Compilers.COMPILERS["assembly-concatenation-fusion"]
        is TaskGraphAssembly.translate_with_concatenation_and_fusion
    )


def test_hanging_entities_wait_for_the_tasks_of_the_coarse_entity():
    wrapper = _wrapper_of(
        _task(
            "Mesh",
            {
                **SIX_EVENTS,
                Operation.OPERATION_CREATE_HANGING_FACE: "interpolate();",
                Operation.OPERATION_DESTROY_HANGING_VERTEX: "restrict();",
            },
        )
    )
    face = _code(wrapper, Operation.OPERATION_CREATE_HANGING_FACE)
    vertex = _code(wrapper, Operation.OPERATION_DESTROY_HANGING_VERTEX)
    assert "coarseGridFaces" in face and "waitForTask(" in face
    assert face.index("waitForTask(") < face.index("interpolate();")
    assert "coarseGridVertices" in vertex and "waitForTask(" in vertex
    assert vertex.index("waitForTask(") < vertex.index("restrict();")


def test_tasks_along_tree_and_resolution_boundaries_are_executed_sequentially():
    # Enclave tasking: Only enclave entities run as real background tasks. The others wait for
    # their task right after the spawn, i.e. they are tasks with all their dependencies, but sequential.
    # Cells need no serialisation along tree boundaries: they belong to one tree only
    wrapper = _wrapper_of(_task("Mesh", SIX_EVENTS))
    for operation, number_name, marker_query in (
        (
            Operation.OPERATION_TOUCH_CELL_FIRST_TIME,
            "firstTaskNumber",
            "isAdjacentToResolutionTransition",
        ),
        (
            Operation.OPERATION_TOUCH_FACE_FIRST_TIME,
            "firstTaskNumber",
            "isAdjacentToParallelBoundary",
        ),
        (
            Operation.OPERATION_TOUCH_VERTEX_FIRST_TIME,
            "firstTaskNumber",
            "isAdjacentToParallelDomainBoundary",
        ),
    ):
        code = _code(wrapper, operation)
        assert marker_query in code, operation
        assert f"waitForTask( {number_name} )" in code, operation
        assert code.index("spawnTask") < code.index(f"waitForTask( {number_name} )")
    for operation, marker_query in (
        (Operation.OPERATION_TOUCH_CELL_LAST_TIME, "isAdjacentToResolutionTransition"),
        (Operation.OPERATION_TOUCH_FACE_LAST_TIME, "isAdjacentToParallelBoundary"),
        (
            Operation.OPERATION_TOUCH_VERTEX_LAST_TIME,
            "isAdjacentToParallelDomainBoundary",
        ),
    ):
        code = _code(wrapper, operation)
        # The task and the empty task which the parent waits for
        assert code.count("waitForTask(") == 2, operation
        assert marker_query in code, operation


def test_no_barrier_before_the_end_of_the_traversal_is_needed_anymore():
    wrapper = _wrapper_of(_task("Mesh", SIX_EVENTS))
    assert _code(wrapper, Operation.OPERATION_END_TRAVERSAL) == ""
    assert wrapper.get_attributes() == ""


class PatchWithSmartPointer:
    """! Stands in for a generator which holds the data via a smart pointer"""


def _data(name):
    submodel = _submodel(name)
    submodel.generator = PatchWithSmartPointer()
    return submodel


def _fused(graph):
    return TaskGraphAssembly.translate_with_concatenation_and_fusion(
        graph, "Probe", None
    )


def _graph(*tasks):
    graph = Graph()
    for task in tasks:
        graph.add_task(task)
    return graph


def _finite_volume_like_tasks():
    """! Reconstruct, update and project as the explicit Finite Volumes do: one traversal is possible"""
    Access = Task.DataAccess
    solution, halo, update, faces, face_update = (
        _data("Q"),
        _data("QWithHalo"),
        _data("QNew"),
        _data("QFace"),
        _data("QFaceUpdate"),
    )
    reconstruct = _task(
        "Reconstruct",
        {
            Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "reconstruct(fineGridCellQ, fineGridFacesQFace, fineGridCellQWithHalo);"
        },
    )
    reconstruct.use_cell(solution, Access.READ_AND_WRITE)
    reconstruct.use_cell(halo, Access.WRITE)
    reconstruct.use_face(faces, Access.READ_AND_WRITE)
    update_cell = _task(
        "Update",
        {
            Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "update(fineGridCellQWithHalo, fineGridCellQNew);"
        },
    )
    update_cell.use_cell(halo, Access.READ_AND_DISCARD)
    update_cell.use_cell(update, Access.WRITE)
    project = _task(
        "Project",
        {
            Operation.OPERATION_TOUCH_FACE_FIRST_TIME: "clear(fineGridFaceQFaceUpdate);",
            Operation.OPERATION_TOUCH_CELL_LAST_TIME: "project(fineGridCellQNew, fineGridFacesQFaceUpdate);",
            Operation.OPERATION_TOUCH_FACE_LAST_TIME: "rollOver(fineGridFaceQFaceUpdate, fineGridFaceQFace);",
        },
    )
    project.use_cell(update, Access.READ_AND_WRITE)
    project.use_face(face_update, Access.TEMPORARY)
    project.use_face(faces, Access.READ_AND_WRITE)
    update_cell.add_dependency(reconstruct)
    project.add_dependency(update_cell)
    return reconstruct, update_cell, project


def test_a_finite_volume_like_time_step_needs_one_traversal():
    steps = _fused(_graph(*_finite_volume_like_tasks()))
    assert len(steps) == 1
    assert not _consumers(steps)
    (barrier,) = _barriers(steps[0])
    assert barrier.release_numbers


def test_fusion_without_concatenation_is_not_affected():
    # The other compilers keep their traversals: consumers and the event order of the sequential execution
    steps = TaskGraphAssembly.translate_with_fusion(
        _graph(*_finite_volume_like_tasks()), "Probe", None
    )
    assert len(steps) > 1
    assert _consumers(steps)
    assert not any(_barriers(step) for step in steps)


def test_the_fused_traversal_declares_the_data_of_the_tasks():
    reconstruct, update_cell, project = _finite_volume_like_tasks()
    (step,) = _fused(_graph(reconstruct, update_cell, project))
    faces = {submodel.name: access for submodel, access in step.face_data_access.items()}
    # The face data are hidden from the fusion and restored afterwards
    assert faces["QFace"] == Task.DataAccess.READ_AND_WRITE
    assert faces["QFaceUpdate"] == Task.DataAccess.TEMPORARY
    cells = {submodel.name: access for submodel, access in step.cell_data_access.items()}
    assert cells["Q"] == Task.DataAccess.READ_AND_WRITE
    # Written by the update and consumed within the traversal
    assert cells["QWithHalo"] == Task.DataAccess.TEMPORARY


def test_the_roll_over_waits_for_the_cells_around_the_face():
    steps = _fused(_graph(*_finite_volume_like_tasks()))
    wrappers = {w.task.name: w for w in _wrappers(steps)}
    project = wrappers["Project"]
    around_tasks = {source.task.name for source in project.around_sources}
    # The reconstruction reads the faces which the roll over writes
    assert "Reconstruct" in around_tasks
    around = wrappers["Reconstruct"].attributes[TaskGraphAssembly.FACE].around
    code = _code(project, Operation.OPERATION_TOUCH_FACE_LAST_TIME)
    assert f"get{around[0].upper()}{around[1:]}(i)" in code


def test_no_task_waits_for_a_later_event_of_its_traversal():
    steps = _fused(_graph(*_finite_volume_like_tasks()))
    wrappers = {w.task.name: w for w in _wrappers(steps)}
    # The update acts in touchCellFirstTime(), the projection in touchCellLastTime(): the first
    # task of the update must not wait for the last task of the projection, which does not exist yet
    code = _code(wrappers["Update"], Operation.OPERATION_TOUCH_CELL_FIRST_TIME)
    project_last = wrappers["Project"].attributes[TaskGraphAssembly.CELL].last
    assert project_last[0].upper() + project_last[1:] not in code


def test_independent_tasks_which_conflict_on_face_data_do_not_share_a_traversal():
    Access = Task.DataAccess
    faces = _data("F")
    writer = _task(
        "Writer", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "w(fineGridFacesF);"}
    )
    writer.use_face(faces, Access.READ_AND_WRITE)
    reader = _task(
        "Reader", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "r(fineGridFacesF);"}
    )
    reader.use_face(faces, Access.READ_AND_WRITE)
    assert len(_fused(_graph(writer, reader))) == 2


def test_two_cells_which_share_face_data_do_not_share_a_traversal():
    # A cell task cannot wait for the cell tasks of its neighbours: one traversal per stage
    Access = Task.DataAccess
    faces = _data("F")
    writer = _task(
        "Writer", {Operation.OPERATION_TOUCH_CELL_LAST_TIME: "w(fineGridFacesF);"}
    )
    writer.use_face(faces, Access.READ_AND_WRITE)
    reader = _task(
        "Reader", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "r(fineGridFacesF);"}
    )
    reader.use_face(faces, Access.READ_AND_WRITE)
    steps = _fused(_chain(writer, reader))
    assert len(steps) == 2
    assert not _consumers(steps)
    # Without consumer, the cell tasks of the writer finish with its traversal
    assert _barriers(steps[0])


def _last_event_pair():
    """! Y reads in touchCellLastTime() what X writes in touchCellLastTime()"""
    Access = Task.DataAccess
    cells = _data("C")
    x = _task("X", {Operation.OPERATION_TOUCH_CELL_LAST_TIME: "x(fineGridCellC);"})
    x.use_cell(cells, Access.READ_AND_WRITE)
    y = _task("Y", {Operation.OPERATION_TOUCH_CELL_LAST_TIME: "y(fineGridCellC);"})
    y.use_cell(cells, Access.READ_AND_WRITE)
    return x, y


def test_a_task_which_follows_in_the_same_last_event_precedes_in_the_traversal():
    x, y = _last_event_pair()
    (step,) = _fused(_chain(x, y))
    wrappers = [a for a in step.action_sets if isinstance(a, SpawnTaskActionSet)]
    # Peano invokes the action sets in reverse order in the last events: Y has to come first
    assert [w.task.name for w in wrappers] == ["Y", "X"]
    y_wrapper, x_wrapper = wrappers
    code = _code(y_wrapper, Operation.OPERATION_TOUCH_CELL_LAST_TIME)
    x_last = x_wrapper.attributes[TaskGraphAssembly.CELL].last
    assert x_last[0].upper() + x_last[1:] in code


def test_a_task_which_follows_in_the_same_first_event_follows_in_the_traversal():
    Access = Task.DataAccess
    cells = _data("C")
    x = _task("X", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "x(fineGridCellC);"})
    x.use_cell(cells, Access.READ_AND_WRITE)
    y = _task("Y", {Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "y(fineGridCellC);"})
    y.use_cell(cells, Access.READ_AND_WRITE)
    (step,) = _fused(_chain(x, y))
    wrappers = [a for a in step.action_sets if isinstance(a, SpawnTaskActionSet)]
    assert [w.task.name for w in wrappers] == ["X", "Y"]


def test_tasks_which_conflict_in_a_first_and_a_last_event_do_not_share_a_traversal():
    Access = Task.DataAccess
    cells = _data("C")
    bodies = {
        Operation.OPERATION_TOUCH_CELL_FIRST_TIME: "a(fineGridCellC);",
        Operation.OPERATION_TOUCH_CELL_LAST_TIME: "b(fineGridCellC);",
    }
    x = _task("X", bodies)
    x.use_cell(cells, Access.READ_AND_WRITE)
    y = _task("Y", bodies)
    y.use_cell(cells, Access.READ_AND_WRITE)
    assert len(_fused(_chain(x, y))) == 2
