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

    def create_orchestration_expression(self):
        """!

        C++ expression which creates Peano's default orchestration with this
        fusion implementation

        ## Returns

        A string with an expression of the type
        tarch::multicore::orchestration::Strategy*. The caller has to include
        tarch/multicore/orchestration/Strategy.h.

        """
        return (
            "::tarch::multicore::orchestration::createDefaultStrategy("
            "::tarch::multicore::orchestration::FusionImplementation::"
            + self.name
            + ")"
        )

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
