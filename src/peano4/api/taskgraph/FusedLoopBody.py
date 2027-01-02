# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org


class FusedLoopBody:
    """!

    What a CellTask, FaceTask or VertexTask does with a set of mesh entities

    Peano can fuse the tasks of a loop body
    (@ref documentation_tarch_task_fusion_strategies). By default, it then runs
    them one after another (tarch::multicore::Task::fuse()). With a fused loop
    body, one piece of code processes the whole set, e.g. a kernel over many
    patches or on a GPU. The loop body of the task remains in use for tasks
    which are not fused, i.e. both have to compute the same.

    Each task contributes one argument to the set: a C++ struct whose members
    and values this class defines. The values are determined when the task is
    spawned, i.e. by the traversal thread and with the data of the event
    (fineGridCell..., marker). The code for the set runs later, on any thread,
    and gets the arguments only. It must not refer to anything else which is
    local to the event.

    Subclass and override the getters if the code depends on attributes which
    are set after the construction.

    """

    def __init__(
        self,
        argument_members: str = "",
        argument_initialisation: str = "",
        code: str = "",
        includes: str = "",
    ):
        """!

        ## Arguments:

        @param argument_members: str
          C++ member declarations of the argument struct of one task.

        @param argument_initialisation: str
          C++ statements which set the members of the struct `argument`.

        @param code: str
          C++ statements which process `const std::vector<Argument*>&
          arguments` on the device `int targetDevice` (negative on the host).
          All entities of the set have passed the guard of the loop body.

        @param includes: str
          Include statements which the code needs.

        """
        self._argument_members = argument_members
        self._argument_initialisation = argument_initialisation
        self._code = code
        self._includes = includes

    def get_argument_members(self) -> str:
        return self._argument_members

    def get_argument_initialisation(self) -> str:
        return self._argument_initialisation

    def get_code(self) -> str:
        return self._code

    def get_includes(self) -> str:
        return self._includes
