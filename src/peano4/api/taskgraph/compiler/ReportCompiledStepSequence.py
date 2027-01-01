# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from typing import List

import peano4.api
import peano4.api.solversteps

from .SpawnCellTaskActionSet import SpawnCellTaskActionSet
from .SpawnWithinTraversalAndThenWaitActionSet import (
    SpawnWithinTraversalAndThenWaitActionSet,
)
from .WaitForCellTaskActionSet import WaitForCellTaskActionSet


def report_compiled_step_sequence(
    steps: List["peano4.api.solversteps.Step"], title: str = "Compiled task graph"
) -> None:
    """!

    Report the result of compiling a task graph into a linear sequence of
    Observers, through peano4.api.Logger() - the compiled-sequence
    counterpart to peano4.api.taskgraph.Graph.log_as_text()/visualise(),
    which report on the *pre*-compilation Graph/Task structure instead.

    Meant to be called right after a compiler (@see
    peano4.api.taskgraph.compiler.Sequential.translate) has derived its
    Observer sequence. Note that
    peano4.api.taskgraph.compiler.PropagateUseStatements.propagate_use_statements()
    runs as postprocessing after the compiler, i.e. any use_cell()/
    use_face()/use_vertex() declarations it adds later on are not part of
    this report.

    Each step's action sets are listed as an enumerated list in the order
    in which they are invoked ("<number>. do / <name>"). Action sets that
    may run in parallel share the same number and are told apart by
    letters ("1.a do / <name>", "1.b do / <name>", ...). The numbering
    follows the task groups of the generated observer - @ref
    peano4.api.taskgraph.compiler.ReportCompiledStepSequence._action_set_lines().

    ## Background tasks

    The producer-consumer compilers
    (@ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer) let a step
    spawn tasks which a later step waits for. The action sets doing so are
    marked with "«spawns task»" and "«waits»". The flow chart furthermore
    shows the tasks of one cell below the step spawning them: a dashed arrow
    from the step into each task, solid arrows along a chain of tasks
    (@ref peano4.api.taskgraph.compiler.CellTaskProducerConsumer._merge_chains())
    and a dashed arrow into the step which waits for them. A wait which
    another one implies has no arrow
    (@ref peano4.api.taskgraph.compiler.WaitForCellTaskActionSet.WaitForCellTaskActionSet.implying_tasks()).
    The text report lists the chains of each step.

    A step can also spawn tasks which it waits for itself in endTraversal()
    (@ref peano4.api.taskgraph.compiler.SpawnWithinTraversalAndThenWaitActionSet.SpawnWithinTraversalAndThenWaitActionSet).
    The flow chart shows them above the step: a dashed arrow from the step into
    the task, a second one back labelled with endTraversal(), and solid arrows
    from the tasks it depends on.

    Dispatches on peano4.api.Logger().verbosity exactly like
    Graph.log_as_text()/visualise() do: LoggerVerbosity.TEXT logs a plain
    listing of the sequence and, for each step, its action sets plus the
    cell/face/vertex submodels it uses;
    LoggerVerbosity.VISUALISATION draws a flow chart in the same UML state
    diagram style as Graph.visualise() - a top-to-bottom chain of states
    (one per step, in sequence order, since a compiled sequence has no
    dependency structure left to lay out - it already is the order),
    listing each step's action sets as enumerated "<number>. do / <name>"
    lines and the
    cell/face/vertex submodels it uses as "cell / <name> [<qualifier>]",
    "face / <name> [<qualifier>]", "vertex / <name> [<qualifier>]" lines -
    <qualifier> being the originating Task's Task.DataAccess
    (READ_AND_DISCARD, WRITE, READ_AND_WRITE or TEMPORARY), taken from the
    step's cell_data_access/face_data_access/vertex_data_access (@see
    peano4.api.taskgraph.compiler.Sequential.translate(), which populates
    them; a submodel missing from there - i.e. a Step built some other
    way than through that compiler - is simply listed without a
    qualifier) - self-loops for steps with has_to_repeat set, and
    initial/final pseudostates. Neither happens (this call is then a
    no-op) under any other verbosity.

    @param steps: [peano4.api.solversteps.Step]
      The compiled sequence to report on, exactly as the compiler is about
      to return it.

    @param title: str
      Used as-is as the text report's heading / the flow chart's title.

    """
    if peano4.api.Logger().is_visualisation:
        _visualise_compiled_step_sequence(steps, title)
    if peano4.api.Logger().is_text:
        _log_compiled_step_sequence_as_text(steps, title)


def _submodel_label(submodel, access) -> str:
    """!
    "<name>", or "<name> [<qualifier>]" if access (one of a Step's
    cell_data_access/face_data_access/vertex_data_access dicts) has a
    Task.DataAccess qualifier on file for this submodel.
    """
    qualifier = access.get(submodel)
    return (
        f"{submodel.name} [{qualifier.name}]"
        if qualifier is not None
        else submodel.name
    )


def _action_set_lines(step) -> List[str]:
    """!
    Enumerated list of the step's action sets in invocation order, i.e.
    "<number>. do / <name>". The numbers enumerate the task groups which
    the generated observer invokes one after the other
    (@ref peano4.api.solversteps.SynchroniseActionSets.get_task_groups()).
    The action sets of a group with more than one action set run in
    parallel. They share the number and get a letter each, i.e.
    "1.a do / <name>", "1.b do / <name>", ...
    """
    lines = []
    for number, group in enumerate(
        peano4.api.solversteps.get_task_groups(step.action_sets), start=1
    ):
        for letter_index, action_set in enumerate(group):
            label = (
                f"{number}.{chr(ord('a') + letter_index)}"
                if len(group) > 1
                else f"{number}."
            )
            line = f"{label} do / {action_set.get_action_set_name()}"
            if isinstance(action_set, SpawnCellTaskActionSet):
                line += " «spawns task»"
            elif isinstance(action_set, SpawnWithinTraversalAndThenWaitActionSet):
                line += " «spawns task, awaits it in endTraversal()»"
            elif isinstance(action_set, WaitForCellTaskActionSet):
                line += " «waits»"
            lines.append(line)
    return lines


def _spawned_task_chains(step) -> List[List[SpawnCellTaskActionSet]]:
    """!
    The step's action sets which spawn tasks, one list per task of the task
    graph. The tasks of one list depend on each other in the order of the list.

    ## Arguments:

    @param step: peano4.api.solversteps.Step
      The compiled step.
    """
    chains = {}
    for action_set in step.action_sets:
        if isinstance(action_set, SpawnCellTaskActionSet):
            chains.setdefault(action_set.task_name, []).append(action_set)
    return list(chains.values())


def _spawned_within(step) -> List[SpawnWithinTraversalAndThenWaitActionSet]:
    """!
    The step's action sets which spawn tasks that the step itself waits for.

    ## Arguments:

    @param step: peano4.api.solversteps.Step
      The compiled step.
    """
    return [
        action_set
        for action_set in step.action_sets
        if isinstance(action_set, SpawnWithinTraversalAndThenWaitActionSet)
    ]


def _short_name(action_set_name: str) -> str:
    """!
    The class name of an action set without its module, to label a task.

    ## Arguments:

    @param action_set_name: str
      As returned by get_action_set_name().
    """
    return action_set_name.split("_")[-1]


def _task_nodes(chain: List[SpawnCellTaskActionSet]) -> list:
    """!
    One entry (label, task label attribute, dependencies) per task which the
    chain spawns per cell, in an order where each task follows the ones it
    depends on. The dependencies are indices of entries. Dependencies on the
    tasks of parent and child cells are not part of the list.

    ## Arguments:

    @param chain: [SpawnCellTaskActionSet]
      One list of _spawned_task_chains().
    """
    nodes = []
    index_of = {}
    for operation, suffix in (
        (peano4.api.solversteps.ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME, ""),
        (
            peano4.api.solversteps.ActionSet.OPERATION_TOUCH_CELL_LAST_TIME,
            " (last touch)",
        ),
    ):
        previous = None
        for action_set in chain:
            if not action_set.has_body_of(operation):
                continue
            is_last = suffix != ""
            attribute = (
                action_set._last_task_attribute_name
                if is_last
                else action_set._first_task_attribute_name
            )
            dependencies = [previous] if previous is not None else []
            if is_last and action_set._first_task_attribute_name in index_of:
                dependencies.append(index_of[action_set._first_task_attribute_name])
            previous = index_of[attribute] = len(nodes)
            name = _short_name(action_set.get_action_set_name())
            nodes.append((name + suffix, attribute, dependencies))
    return nodes


def _wait_for(steps, producer: int, chain: List[SpawnCellTaskActionSet]):
    """!
    The index of the step after steps[producer] which waits for the tasks of
    the chain, and the task label attributes it actually waits for, i.e. whose
    wait no other wait implies. The index is None if no step waits.

    ## Arguments:

    @param steps: [peano4.api.solversteps.Step]
      The compiled sequence.

    @param producer: int
      Index of the step which spawns the tasks.

    @param chain: [SpawnCellTaskActionSet]
      One list of _spawned_task_chains().
    """
    for index in range(producer + 1, len(steps)):
        for action_set in steps[index].action_sets:
            if isinstance(action_set, WaitForCellTaskActionSet) and any(
                p in action_set.producer_action_sets for p in chain
            ):
                implying = action_set.implying_tasks()
                return index, [
                    label for label, others in implying.items() if not others
                ]
    return None, []


def _log_compiled_step_sequence_as_text(steps, title: str) -> None:
    if not steps:
        peano4.api.Logger().log(f"Compiled task graph '{title}' is empty.")
        return

    lines = [f"Compiled task graph '{title}':"]
    for step in steps:
        lines.append(f"- {step.name}")
        for line in _action_set_lines(step):
            lines.append(f"    {line}")
        for kind, submodels, access in (
            ("cell", step.cell_data, step.cell_data_access),
            ("face", step.face_data, step.face_data_access),
            ("vertex", step.vertex_data, step.vertex_data_access),
        ):
            if submodels:
                lines.append(
                    f"    {kind} / "
                    + ", ".join(
                        _submodel_label(submodel, access) for submodel in submodels
                    )
                )
        for chain in _spawned_task_chains(step):
            index, _ = _wait_for(steps, steps.index(step), chain)
            tasks = " -> ".join(name for name, _, _ in _task_nodes(chain))
            waiting = (
                "nobody waits" if index is None else f"awaited by {steps[index].name}"
            )
            lines.append(f"    tasks per cell: {tasks} ({waiting})")
        for action_set in _spawned_within(step):
            after = ", ".join(_short_name(name) for name, _ in action_set.dependencies)
            lines.append(
                f"    tasks per cell: {_short_name(action_set.get_action_set_name())}"
                f" after {after} (spawned here, awaited in endTraversal())"
            )
        if step.has_to_repeat:
            lines.append(f"    repeats while: {step.has_to_repeat}")

    peano4.api.Logger().log("\n".join(lines))


def _visualise_compiled_step_sequence(steps, title: str) -> None:
    """!
    Simplified sibling of peano4.api.taskgraph.Graph.visualise(): the same
    UML-state-diagram look (rounded-rectangle states, an internal-activity
    compartment listing "do / <name>" per action set plus "cell / <name>",
    "face / <name>", "vertex / <name>" per kind of mesh data the step uses,
    self-loops for repeating steps, initial/final pseudostates), but laid
    out as a single top-to-bottom chain following steps' list order, since a
    compiled sequence - unlike a Graph - has no dependency structure left to
    derive layers from; it already is the order.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
    from matplotlib.path import Path

    if not steps:
        peano4.api.Logger().log(
            f"Compiled task graph '{title}' is empty - nothing to visualise."
        )
        return

    HEADER_HEIGHT = 0.52
    ACTIVITY_LINE_HEIGHT = 0.22
    BODY_PADDING = 0.14
    MIN_WIDTH = 1.7
    CHAR_WIDTH = 0.10
    VERTICAL_GAP = 0.6
    SELF_LOOP_WIDTH = 0.4
    SELF_LOOP_LABEL_CHAR_WIDTH = 0.065
    PSEUDOSTATE_OFFSET = 0.6
    INCH_PER_UNIT = 0.62
    PADDING = 0.5
    TASK_HEIGHT = 0.5
    TASK_GAP = 0.7
    TASK_ROW_HEIGHT = TASK_HEIGHT + 2 * 0.65
    TASK_ROW_X = 1.0
    TASK_COLOUR = "tab:blue"

    def activity_lines(step):
        lines = _action_set_lines(step)
        for kind, submodels, access in (
            ("cell", step.cell_data, step.cell_data_access),
            ("face", step.face_data, step.face_data_access),
            ("vertex", step.vertex_data, step.vertex_data_access),
        ):
            if submodels:
                lines.append(
                    f"{kind} / "
                    + ", ".join(
                        _submodel_label(submodel, access) for submodel in submodels
                    )
                )
        return lines

    width_of_step, height_of_step = {}, {}
    for step in steps:
        lines = activity_lines(step)
        longest_line = max([len(step.name)] + [len(line) for line in lines])
        width_of_step[step] = max(MIN_WIDTH, CHAR_WIDTH * longest_line + 0.6)
        height_of_step[step] = HEADER_HEIGHT + (
            BODY_PADDING + len(lines) * ACTIVITY_LINE_HEIGHT + 0.5 * BODY_PADDING
            if lines
            else 0
        )

    chains_of_step = {step: _spawned_task_chains(step) for step in steps}
    within_of_step = {step: _spawned_within(step) for step in steps}

    def task_width(name):
        return max(1.4, CHAR_WIDTH * len(name) + 0.4)

    # One step per row, stacked top to bottom and centred around x=0. A step
    # which spawns tasks is followed by a row holding these tasks, chain
    # after chain.
    position_of_step = {}
    row_y_of_tasks = {}
    row_y_within = {}
    left_within = {}
    row_y = 0.0
    previous = None
    for step in steps:
        if within_of_step[step]:
            # Right of the tasks of the previous step, whose arrows run downwards
            left_within[step] = TASK_ROW_X
            if previous is not None and chains_of_step[previous]:
                left_within[step] += sum(
                    task_width(name) + TASK_GAP
                    for chain in chains_of_step[previous]
                    for name, _, _ in _task_nodes(chain)
                )
            row_y_within[step] = row_y - TASK_ROW_HEIGHT / 2
            row_y -= TASK_ROW_HEIGHT
        previous = step
        position_of_step[step] = (0.0, row_y - height_of_step[step] / 2)
        row_y -= height_of_step[step]
        if chains_of_step[step]:
            row_y_of_tasks[step] = row_y - TASK_ROW_HEIGHT / 2
            row_y -= TASK_ROW_HEIGHT
        else:
            row_y -= VERTICAL_GAP
    bottom_y = row_y if chains_of_step[steps[-1]] else row_y + VERTICAL_GAP

    task_row_width = {
        step: TASK_ROW_X
        + 2.2
        - TASK_GAP
        + sum(
            task_width(name) + TASK_GAP
            for chain in chains_of_step[step]
            for name, _, _ in _task_nodes(chain)
        )
        for step in row_y_of_tasks
    }
    for step in row_y_within:
        task_row_width[step, "within"] = (
            left_within[step]
            + sum(
                task_width(_short_name(a.get_action_set_name())) + TASK_GAP
                for a in within_of_step[step]
            )
            + 2.2
        )

    def self_loop_extent(step) -> float:
        if not step.has_to_repeat:
            return 0.0
        return (
            SELF_LOOP_WIDTH
            + 0.06
            + SELF_LOOP_LABEL_CHAR_WIDTH * len(step.has_to_repeat)
        )

    min_x = -max(width_of_step.values()) / 2 - PADDING - 0.5
    max_x = (
        max(
            [width_of_step[step] / 2 + self_loop_extent(step) for step in steps]
            + list(task_row_width.values())
        )
        + PADDING
    )
    min_y = bottom_y - PSEUDOSTATE_OFFSET - 0.11 - PADDING
    max_y = PSEUDOSTATE_OFFSET + 0.09 + PADDING

    LEFT_CHROME, RIGHT_CHROME, TOP_CHROME, BOTTOM_CHROME = 0.1, 0.1, 0.4, 0.15
    data_width_inches = (max_x - min_x) * INCH_PER_UNIT
    data_height_inches = (max_y - min_y) * INCH_PER_UNIT
    figure_width = data_width_inches + LEFT_CHROME + RIGHT_CHROME
    figure_height = data_height_inches + TOP_CHROME + BOTTOM_CHROME

    figure = plt.figure(figsize=(figure_width, figure_height))
    axes = figure.add_axes(
        (
            LEFT_CHROME / figure_width,
            BOTTOM_CHROME / figure_height,
            data_width_inches / figure_width,
            data_height_inches / figure_height,
        )
    )
    axes.set_xlim(min_x, max_x)
    axes.set_ylim(min_y, max_y)

    state_patch = {}
    for step in steps:
        x, y = position_of_step[step]
        w, h = width_of_step[step], height_of_step[step]
        lines = activity_lines(step)

        box = FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.09",
            linewidth=1.3,
            edgecolor="black",
            facecolor="white",
            zorder=2,
        )
        axes.add_patch(box)
        state_patch[step] = box

        header_center_y = y + h / 2 - HEADER_HEIGHT / 2 if lines else y
        axes.annotate(
            step.name,
            (x, header_center_y),
            ha="center",
            va="center",
            zorder=3,
            fontsize=7.5,
            fontweight="bold",
        )

        if lines:
            separator_y = y + h / 2 - HEADER_HEIGHT
            axes.plot(
                [x - w / 2, x + w / 2],
                [separator_y, separator_y],
                color="black",
                linewidth=0.8,
                zorder=3,
            )
            for index, line in enumerate(lines):
                line_y = (
                    separator_y - BODY_PADDING - index * ACTIVITY_LINE_HEIGHT - 0.08
                )
                axes.annotate(
                    line,
                    (x - w / 2 + 0.12, line_y),
                    ha="left",
                    va="center",
                    zorder=3,
                    fontsize=6.5,
                    color="dimgray",
                )

    for i in range(len(steps) - 1):
        axes.add_patch(
            FancyArrowPatch(
                position_of_step[steps[i]],
                position_of_step[steps[i + 1]],
                patchA=state_patch[steps[i]],
                patchB=state_patch[steps[i + 1]],
                arrowstyle="-|>",
                mutation_scale=13,
                color="black",
                linewidth=1.1,
                zorder=1,
            )
        )

    def arrow(points, **kwargs):
        axes.add_patch(
            FancyArrowPatch(
                path=Path(points, [Path.MOVETO] + [Path.LINETO] * (len(points) - 1)),
                arrowstyle="-|>",
                mutation_scale=11,
                color=TASK_COLOUR,
                linewidth=1.1,
                zorder=2.5,
                **kwargs,
            )
        )

    def arrow_label(x, y, text):
        axes.annotate(
            text,
            (x + 0.07, y),
            ha="left",
            va="center",
            fontsize=6,
            style="italic",
            color=TASK_COLOUR,
            zorder=3,
        )

    def task_box(left, task_y, width, name):
        axes.add_patch(
            FancyBboxPatch(
                (left, task_y - TASK_HEIGHT / 2),
                width,
                TASK_HEIGHT,
                boxstyle="round,pad=0,rounding_size=0.25",
                linewidth=1.3,
                edgecolor=TASK_COLOUR,
                facecolor="aliceblue",
                zorder=2,
            )
        )
        axes.annotate(
            name,
            (left + width / 2, task_y),
            ha="center",
            va="center",
            fontsize=6.5,
            zorder=3,
        )

    node_of_attribute = {}
    for index, step in enumerate(steps):
        if step not in row_y_of_tasks:
            continue
        task_y = row_y_of_tasks[step]
        step_bottom = position_of_step[step][1] - height_of_step[step] / 2
        left = TASK_ROW_X
        for chain in chains_of_step[step]:
            consumer, waited_for = _wait_for(steps, index, chain)
            nodes = _task_nodes(chain)
            centres = []
            for name, attribute, dependencies in nodes:
                width = task_width(name)
                x = left + width / 2
                task_box(left, task_y, width, name)
                node_of_attribute[attribute] = (x, task_y)
                if x < width_of_step[step] / 2 - 0.2:
                    arrow(
                        [(x, step_bottom), (x, task_y + TASK_HEIGHT / 2)],
                        linestyle="--",
                    )
                else:
                    # The box is too narrow, so we leave it through its side
                    side_y = position_of_step[step][1]
                    arrow(
                        [
                            (width_of_step[step] / 2, side_y),
                            (x, side_y),
                            (x, task_y + TASK_HEIGHT / 2),
                        ],
                        linestyle="--",
                    )
                arrow_label(x, (step_bottom + task_y + TASK_HEIGHT / 2) / 2, "spawn")

                for dependency in dependencies:
                    from_x, from_width = centres[dependency]
                    if dependency == len(centres) - 1:
                        arrow([(from_x + from_width / 2, task_y), (left, task_y)])
                    else:
                        axes.add_patch(
                            FancyArrowPatch(
                                (from_x, task_y - TASK_HEIGHT / 2),
                                (x, task_y - TASK_HEIGHT / 2),
                                connectionstyle="arc3,rad=0.25",
                                arrowstyle="-|>",
                                mutation_scale=11,
                                color=TASK_COLOUR,
                                linewidth=1.1,
                                zorder=2.5,
                            )
                        )
                centres.append((x, width))

                if consumer is not None and attribute in waited_for:
                    target_x, target_y = position_of_step[steps[consumer]]
                    below = task_y - TASK_HEIGHT / 2
                    if consumer == index + 1:
                        target_top = target_y + height_of_step[steps[consumer]] / 2
                        half_width = width_of_step[steps[consumer]] / 2
                        if x < half_width - 0.2:
                            arrow([(x, below), (x, target_top)], linestyle="--")
                        else:
                            # The box is too narrow, so we enter it from the side
                            arrow(
                                [(x, below), (x, target_y), (half_width, target_y)],
                                linestyle="--",
                            )
                        arrow_label(x, (below + target_top) / 2, "wait")
                    else:
                        # Route around the steps in between
                        side_x = -max(width_of_step.values()) / 2 - 0.4
                        turn_y = below - 0.3
                        arrow(
                            [
                                (x, below),
                                (x, turn_y),
                                (side_x, turn_y),
                                (side_x, target_y),
                                (-width_of_step[steps[consumer]] / 2, target_y),
                            ],
                            linestyle="--",
                        )
                        arrow_label(side_x, (turn_y + target_y) / 2, "wait")
                left += width + TASK_GAP

        axes.annotate(
            "background tasks,\none set per cell",
            (left - TASK_GAP + 0.2, task_y),
            ha="left",
            va="center",
            fontsize=6,
            color=TASK_COLOUR,
            zorder=3,
        )

    for step, task_y in row_y_within.items():
        step_top = position_of_step[step][1] + height_of_step[step] / 2
        half_width = width_of_step[step] / 2
        left = left_within[step]
        for action_set in within_of_step[step]:
            name = _short_name(action_set.get_action_set_name())
            width = task_width(name) + 0.6
            task_box(left, task_y, width, name)
            below = task_y - TASK_HEIGHT / 2
            for x, up, text in (
                (left + 0.2 * width, True, "spawn"),
                (left + 0.6 * width, False, "wait in endTraversal()"),
            ):
                if x < half_width - 0.2:
                    points = [(x, step_top), (x, below)]
                else:
                    # The box is too narrow, so we use its side
                    side_y = position_of_step[step][1]
                    points = [(half_width, side_y), (x, side_y), (x, below)]
                arrow(points if up else points[::-1], linestyle="--")
                arrow_label(x, (step_top + below) / 2, text)
            for _, attribute in action_set.dependencies:
                if attribute in node_of_attribute:
                    from_x, from_y = node_of_attribute[attribute]
                    arrow(
                        [
                            (from_x, from_y - TASK_HEIGHT / 2),
                            (from_x, task_y),
                            (left, task_y),
                        ]
                    )
            left += width + TASK_GAP

    for step in steps:
        if step.has_to_repeat:
            x, y = position_of_step[step]
            w, h = width_of_step[step], height_of_step[step]
            right_x = x + w / 2
            upper_y, lower_y = y + 0.18 * h, y - 0.18 * h
            path = Path(
                [
                    (right_x, upper_y),
                    (right_x + SELF_LOOP_WIDTH, upper_y),
                    (right_x + SELF_LOOP_WIDTH, lower_y),
                    (right_x, lower_y),
                ],
                [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4],
            )
            axes.add_patch(
                FancyArrowPatch(
                    path=path,
                    arrowstyle="-|>",
                    mutation_scale=12,
                    color="crimson",
                    linewidth=1.1,
                    zorder=2.5,
                )
            )
            axes.annotate(
                step.has_to_repeat,
                (right_x + SELF_LOOP_WIDTH + 0.06, y),
                ha="left",
                va="center",
                zorder=3,
                fontsize=6,
                style="italic",
                color="crimson",
            )

    first_pos = position_of_step[steps[0]]
    initial_pos = (first_pos[0], PSEUDOSTATE_OFFSET)
    initial_patch = Circle(
        initial_pos, 0.09, facecolor="black", edgecolor="black", zorder=3
    )
    axes.add_patch(initial_patch)
    axes.add_patch(
        FancyArrowPatch(
            initial_pos,
            first_pos,
            patchA=initial_patch,
            patchB=state_patch[steps[0]],
            arrowstyle="-|>",
            mutation_scale=13,
            color="black",
            linewidth=1.1,
            zorder=1,
        )
    )

    last_pos = position_of_step[steps[-1]]
    final_pos = (last_pos[0], bottom_y - PSEUDOSTATE_OFFSET)
    final_outer = Circle(
        final_pos, 0.11, facecolor="white", edgecolor="black", linewidth=1.3, zorder=3
    )
    axes.add_patch(final_outer)
    axes.add_patch(
        Circle(final_pos, 0.05, facecolor="black", edgecolor="none", zorder=4)
    )
    axes.add_patch(
        FancyArrowPatch(
            last_pos,
            final_pos,
            patchA=state_patch[steps[-1]],
            patchB=final_outer,
            arrowstyle="-|>",
            mutation_scale=13,
            color="black",
            linewidth=1.1,
            zorder=1,
        )
    )

    figure.suptitle(title, y=1.0 - 0.5 * TOP_CHROME / figure_height, fontsize=10)
    axes.set_xticks([])
    axes.set_yticks([])
    axes.set_aspect("equal")
    # Non-blocking - @see peano4.api.taskgraph.Graph.wait_for_visualisations(),
    # which the caller invokes once after a whole group of compiled
    # sequences (e.g. SetupSimulation/TimeStep/Plot) has been reported, to
    # let them all appear side by side rather than one at a time.
    plt.show(block=False)
