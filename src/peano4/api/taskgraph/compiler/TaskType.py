# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from typing import Tuple

from peano4.api.solversteps.ActionSet import ActionSet


def task_type_of_spawned_task(
    action_set: ActionSet, operation_name: str
) -> Tuple[str, str]:
    """!

    Task type of the task which a compiler spawns for one event of an action set

    A task has a type of its own, i.e. Peano may fuse it with other tasks of
    this type (@ref documentation_tarch_task_fusion_strategies), if the action
    set says when it can do its work with stateless PDE terms only
    (@ref peano4.api.solversteps.ActionSet.ActionSet.get_stateless_task_condition()).
    The generated code evaluates this condition per spawn. Where it does not
    hold, the task is not fused.

    ## Arguments:

    @param action_set: peano4.api.solversteps.ActionSet
      The action set whose event is spawned.

    @param operation_name: str
      The event, one of the ActionSet.OPERATION_... values.

    ## Returns:

    C++ statements which have to precede the spawn within the same block, and
    the C++ expression for the task type.

    """
    condition = action_set.get_stateless_task_condition()
    if condition is None:
        return "", "tarch::multicore::Task::DontFuse"
    name = f"{action_set.get_task_type_name()}::{operation_name}"
    statements = f"""
    static int statelessTaskType = peano4::parallel::getTaskType("{name}");
    const int taskType = {condition} ? statelessTaskType : tarch::multicore::Task::DontFuse;
"""
    return statements, "taskType"
