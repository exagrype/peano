# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from peano4.api.solversteps.ActionSet import ActionSet


def code_to_create_task(
    action_set: ActionSet,
    operation_name: str,
    task_type: str,
    captures: str,
) -> tuple:
    """!

    C++ code which creates the task that runs one event of an action set

    If the action set holds a fused loop body for the event
    (@ref peano4.api.taskgraph.FusedLoopBody.FusedLoopBody), the task gets the
    functor which processes a set of tasks, along with its argument. Otherwise,
    Peano runs fused tasks one after another.

    ## Arguments:

    @param action_set: peano4.api.solversteps.ActionSet
      The action set whose event is spawned.

    @param operation_name: str
      The event, one of the ActionSet.OPERATION_... values.

    @param task_type: str
      C++ expression for the task type
      (@ref peano4.api.taskgraph.compiler.TaskType).

    @param captures: str
      Capture list of the lambda which runs the event.

    ## Returns:

    C++ statements which have to precede the spawn within the same block, and
    the C++ expression which creates the task.

    """
    task = f"""new tarch::multicore::TaskWithCopyOfFunctor(
        {task_type},
        tarch::multicore::Task::DefaultPriority,
        [{captures}]() mutable {{
{action_set.get_body_of_operation(operation_name)}
        }}"""
    fused = action_set.get_fused_body_of_operation(operation_name)
    if fused is None:
        return "", task + "\n      )"

    statements = f"""
    struct FusedArgument {{
{fused.get_argument_members()}
    }};
    std::shared_ptr<FusedArgument> fusedArgument = std::make_shared<FusedArgument>();
    {{
      FusedArgument& argument = *fusedArgument;
{fused.get_argument_initialisation()}
    }}
"""
    task += f""",
        fusedArgument,
        [](const std::vector<void*>& untypedArguments, int targetDevice) {{
          std::vector<FusedArgument*> arguments;
          arguments.reserve(untypedArguments.size());
          for (void* argument : untypedArguments) {{
            arguments.push_back(static_cast<FusedArgument*>(argument));
          }}
{fused.get_code()}
        }}
      )"""
    return statements, task
