# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org

from typing import Optional

from peano4.api.solversteps.ActionSet import ActionSet


class LoopBodyActionSet(ActionSet):
    """!

    The action set through which the task graph compilers see the loop bodies
    of a peano4.api.taskgraph.EntityTask.EntityTask

    Nobody else should need this class. It maps the (up to) two loop bodies of
    a task onto the events of the task, such that the compilers do not have to
    distinguish between tasks with loop bodies and tasks with action sets. The
    name, the task type and the descend invocation order are the ones of the
    first body.

    """

    def __init__(self, task: "peano4.api.taskgraph.EntityTask.EntityTask"):
        super().__init__(parallel=False)
        self._task = task

    @property
    def loop_bodies(self) -> list:
        """! The bodies of the task which are set, the one of the first touch first"""
        return [
            body
            for body in (self._task.touch_first_time, self._task.touch_last_time)
            if body is not None
        ]

    @property
    def descend_invocation_order(self) -> int:
        return self.loop_bodies[0].descend_invocation_order

    @descend_invocation_order.setter
    def descend_invocation_order(self, value):
        # ActionSet's constructor sets the attribute, which the bodies define
        pass

    def _body_of(self, operation_name):
        if operation_name == self._task.FIRST_OPERATION:
            return self._task.touch_first_time
        if operation_name == self._task.LAST_OPERATION:
            return self._task.touch_last_time
        return None

    def get_body_of_operation(self, operation_name):
        body = self._body_of(operation_name)
        return "" if body is None else body.get_code()

    def get_fused_body_of_operation(self, operation_name):
        if operation_name == self._task.FIRST_OPERATION:
            return self._task.fused_touch_first_time
        if operation_name == self._task.LAST_OPERATION:
            return self._task.fused_touch_last_time
        return None

    def get_guard_of_operation(self, operation_name):
        body = self._body_of(operation_name)
        return "true" if body is None else body.get_guard()

    def get_stateless_task_condition(self) -> Optional[str]:
        conditions = [body.get_stateless_task_condition() for body in self.loop_bodies]
        if None in conditions:
            return None
        unique = list(dict.fromkeys(conditions))
        return unique[0] if len(unique) == 1 else " and ".join(f"({c})" for c in unique)

    def get_task_type_name(self) -> str:
        return self.loop_bodies[0].get_task_type_name()

    def get_action_set_name(self):
        return self.loop_bodies[0].get_name()

    def get_includes(self):
        includes = [body.get_includes() for body in self.loop_bodies]
        fused_bodies = [
            fused
            for fused in (
                self._task.fused_touch_first_time,
                self._task.fused_touch_last_time,
            )
            if fused is not None
        ]
        if fused_bodies:
            includes.append("\n#include <memory>\n#include <vector>\n")
        includes += [fused.get_includes() for fused in fused_bodies]
        return "".join(dict.fromkeys(includes))

    def user_should_modify_template(self):
        return False

    def construct_kernels(self, output):
        for body in self.loop_bodies:
            body.construct_kernels(output)
