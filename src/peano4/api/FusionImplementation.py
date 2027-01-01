# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
import enum


class FusionImplementation(enum.Enum):
    """!

    How Peano fuses tasks of the same type

    The members carry the names of the C++ enumeration
    tarch::multicore::orchestration::FusionImplementation, whose documentation
    explains each variant (@ref documentation_tarch_task_fusion_strategies).
    You pick one through the attribute fusion_implementation of
    peano4.api.Project or of a domain-specific project.

    ## Notes

    DisableFusionAndMapOntoNativeTask, DisableFusionAndProcessImmediately and
    ProducerConsumerTaskSequence might require OpenMP 6.

    """

    DisableFusionAndMapOntoNativeTask = enum.auto()
    DisableFusionAndProcessImmediately = enum.auto()
    LazyEvaluation = enum.auto()
    TimedExecution = enum.auto()
    ProducerConsumerTaskSequence = enum.auto()
    EagerConsumerTasks = enum.auto()

    @staticmethod
    def validate_max_number_of_held_back_tasks(value):
        """!

        Check a value which is assigned to an attribute
        max_number_of_held_back_tasks

        ## Arguments

        @param value: int or None
          The value to check. None stands for no limit.

        ## Returns

        The value. Raises a TypeError or ValueError otherwise.

        """
        if value is None:
            return value
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(
                f"max_number_of_held_back_tasks has to be None or an int, not {value!r}"
            )
        if not 0 < value < 2**31:
            raise ValueError(
                f"max_number_of_held_back_tasks has to be positive and fit into a C++ int, not {value}"
            )
        return value

    @staticmethod
    def validate(value):
        """!

        Check a value which is assigned to an attribute fusion_implementation

        ## Arguments

        @param value: FusionImplementation or None
          The value to check. None stands for "do not change the
          orchestration".

        ## Returns

        The value. Raises a TypeError otherwise.

        """
        if value is not None and not isinstance(value, FusionImplementation):
            members = ", ".join(member.name for member in FusionImplementation)
            raise TypeError(
                f"fusion_implementation has to be None or a member of peano4.api.FusionImplementation ({members}), not {value!r}"
            )
        return value


def create_orchestration_expression(
    fusion_implementation, max_number_of_held_back_tasks
):
    """!

    C++ expression which creates Peano's default orchestration with the given
    fusion implementation and limit

    ## Arguments

    @param fusion_implementation: FusionImplementation or None
      None keeps the implementation of the default orchestration.

    @param max_number_of_held_back_tasks: int or None
      None stands for no limit.

    ## Returns

    A string with an expression of the type
    tarch::multicore::orchestration::Strategy*. The caller has to include
    tarch/multicore/orchestration/Strategy.h.

    """
    arguments = []
    if fusion_implementation is not None:
        arguments.append(
            "::tarch::multicore::orchestration::FusionImplementation::"
            + fusion_implementation.name
        )
    if max_number_of_held_back_tasks is not None:
        arguments.append(str(max_number_of_held_back_tasks))
    return (
        "::tarch::multicore::orchestration::createDefaultStrategy("
        + ", ".join(arguments)
        + ")"
    )
