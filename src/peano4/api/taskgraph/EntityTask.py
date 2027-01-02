# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org

from typing import Iterable, Optional

from .FusedLoopBody import FusedLoopBody
from .LoopBody import LoopBody
from .LoopBodyActionSet import LoopBodyActionSet
from .Task import Task


class EntityTask(Task):
    """!

    A task which applies a loop body to each vertex, face or cell

    Base class of @ref peano4.api.taskgraph.CellTask.CellTask,
    @ref peano4.api.taskgraph.FaceTask.FaceTask and
    @ref peano4.api.taskgraph.VertexTask.VertexTask. In contrast to a plain
    @ref peano4.api.taskgraph.Task.Task, such a task does not hold action
    sets. It holds at most two loop bodies
    (@ref peano4.api.taskgraph.LoopBody.LoopBody): one for the first touch of
    an entity and one for its last touch. Which events these are is defined by
    the subclass, and so is the one mark of the task
    (@ref peano4.api.taskgraph.Task.Task.GridEntity). Code for other events,
    such as the creation of a cell or the traversal events, needs a plain
    task.

    Each of the two bodies can have a counterpart which processes a whole set
    of entities (@ref peano4.api.taskgraph.FusedLoopBody.FusedLoopBody). It
    is used if Peano fuses the tasks of the body.

    The task graph compilers see the bodies through one action set
    (@ref peano4.api.taskgraph.LoopBodyActionSet.LoopBodyActionSet), i.e.
    they treat such a task like any other task.

    """

    ADMISSIBLE_ENTITY: Task.GridEntity
    """! The only mark of the task, set by the subclasses"""

    FIRST_OPERATION: str
    """! Event of touch_first_time, set by the subclasses"""

    LAST_OPERATION: str
    """! Event of touch_last_time, set by the subclasses"""

    def __init__(
        self,
        name: str,
        touch_first_time: Optional[LoopBody] = None,
        touch_last_time: Optional[LoopBody] = None,
        task_has_to_repeat: Optional[str] = None,
        may_spawn_background_tasks: Optional[bool] = None,
        tags: Optional[Iterable[str]] = None,
    ):
        """!

        ## Arguments:

        @param touch_first_time: peano4.api.taskgraph.LoopBody
          Body of the first touch of an entity, or None.

        @param touch_last_time: peano4.api.taskgraph.LoopBody
          Body of the last touch of an entity, or None.

        All other arguments are the ones of peano4.api.taskgraph.Task.Task.

        """
        self._touch_first_time = touch_first_time
        self._touch_last_time = touch_last_time
        self._loop_body_action_set = LoopBodyActionSet(self)
        self.fused_touch_first_time: Optional[FusedLoopBody] = None
        """! Processes a set of fused tasks of touch_first_time at once. None
        runs them one after another (tarch::multicore::Task::fuse())"""
        self.fused_touch_last_time: Optional[FusedLoopBody] = None
        """! Counterpart of fused_touch_first_time for touch_last_time"""
        super().__init__(
            name,
            self.ADMISSIBLE_ENTITY,
            task_has_to_repeat=task_has_to_repeat,
            may_spawn_background_tasks=may_spawn_background_tasks,
            tags=tags,
        )

    @property
    def touch_first_time(self) -> Optional[LoopBody]:
        return self._touch_first_time

    @touch_first_time.setter
    def touch_first_time(self, body: Optional[LoopBody]):
        self._touch_first_time = body
        self._derived_cache = None

    @property
    def touch_last_time(self) -> Optional[LoopBody]:
        return self._touch_last_time

    @touch_last_time.setter
    def touch_last_time(self, body: Optional[LoopBody]):
        self._touch_last_time = body
        self._derived_cache = None

    @property
    def action_sets(self) -> list:
        """! The action set which represents the bodies. Do not change the list"""
        if self._touch_first_time is None and self._touch_last_time is None:
            return []
        return [self._loop_body_action_set]

    @action_sets.setter
    def action_sets(self, action_sets: list):
        # Task's constructor initialises the attribute
        assert not action_sets, f"Task {self.name} holds loop bodies, not action sets"

    def __copy__(self):
        """!

        A copy of the task is a plain peano4.api.taskgraph.Task.Task

        The task graph compilers copy tasks in order to change their action
        sets, e.g. to wrap them. The copy holds the action set which
        represents the loop bodies.

        """
        result = Task.__new__(Task)
        result.__dict__.update(
            {
                key: value
                for key, value in self.__dict__.items()
                if key
                not in (
                    "_touch_first_time",
                    "_touch_last_time",
                    "_loop_body_action_set",
                )
            }
        )
        result.action_sets = self.action_sets
        result._derived_cache = None
        return result

    def add_action_set(self, action_set: "peano4.api.solversteps.ActionSet"):
        """! Not supported. Set touch_first_time or touch_last_time instead"""
        raise TypeError(
            f"Task {self.name} holds loop bodies, not action sets. "
            "Set touch_first_time or touch_last_time."
        )
