# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
import jinja2

import peano4.api
import peano4.api.taskgraph
from peano4.api.solversteps.ActionSet import ActionSet

from .RestrictHangingFaces import RestrictHangingFaces


class ClearFaceProjections(ActionSet):
    """!

    Clear the face data which a projection writes and a restriction accumulates

    The action set plugs into touchFaceFirstTime() and createHangingFace() and
    clears both halves of a face
    (::toolbox::blockstructured::clearHaloLayerAoS()). Persistent faces are
    cleared if they pass the guard, hanging faces are always cleared. It
    belongs to toolbox.blockstructured.api.RestrictHangingFaces with averaging,
    which adds the fine data onto the coarse faces. Use
    @ref toolbox.blockstructured.api.ClearFaceProjections.add_clearing_action_sets()
    to add the action set to the tasks which restrict.

    ## Why hanging faces have to be cleared, too

    Where two neighbouring cells differ by two or more refinement levels, the
    face which a fine hanging face is restricted onto is a hanging face itself.
    Peano does not invoke touchFaceFirstTime() for it, and its data are
    whatever its memory has held before. Without the clearing in
    createHangingFace(), the restriction accumulates onto these values and
    hands them on to the coarse face.

    The clearing wipes both halves of the face. A task must hence not
    interpolate and restrict the very same face data: The restriction is meant
    for the update of the face data, the interpolation for the data of the
    current time step.

    """

    Template = jinja2.Template(
        """
  logTraceInWith1Argument( "{{EVENT}}(...)---ClearFaceProjections", marker.toString() );
  ::toolbox::blockstructured::clearHaloLayerAoS(
    marker,
    {{DOFS_PER_AXIS}},
    {{OVERLAP}},
    {{UNKNOWNS}},
    fineGridFace{{FACE_NAME}}.value
  );
  logTraceOut( "{{EVENT}}(...)---ClearFaceProjections" );
"""
    )

    def __init__(self, restriction: RestrictHangingFaces):
        """!

        @param restriction: toolbox.blockstructured.api.RestrictHangingFaces
          The restriction whose face data (and clear guard) the action set takes over.

        """
        super().__init__(descend_invocation_order=1, parallel=False)
        self.restriction = restriction

    def get_constructor_body(self):
        return ""

    def get_destructor_body(self):
        return ""

    def get_body_of_createGridControlEventsForNextTraversal(self):
        return "  return std::vector< peano4::grid::GridControlEvent >();\n"

    def get_body_of_prepareTraversal(self):
        return "\n"

    def get_body_of_unprepareTraversal(self):
        return "\n"

    def get_body_of_operation(self, operation_name):
        if operation_name == ActionSet.OPERATION_TOUCH_FACE_FIRST_TIME:
            return self.Template.render(
                EVENT="touchFaceFirstTime", **self.restriction.d
            )
        if operation_name == ActionSet.OPERATION_CREATE_HANGING_FACE:
            return self.Template.render(EVENT="createHangingFace", **self.restriction.d)
        return ""

    def get_guard_of_operation(self, operation_name):
        if operation_name == ActionSet.OPERATION_TOUCH_FACE_FIRST_TIME:
            return self.restriction.clear_guard
        return "true"

    def get_action_set_name(self):
        return __name__.replace(".py", "").replace(".", "_")

    def user_should_modify_template(self):
        return False

    def get_attributes(self):
        return ""

    def get_includes(self):
        return (
            """
#include "toolbox/blockstructured/Restriction.h"
"""
            + self.restriction.additional_includes
        )


def add_clearing_action_sets(graph: "peano4.api.taskgraph.Graph") -> list:
    """!

    Add the clearing of the face data to each task that restricts by averaging

    Every task of the graph which holds a RestrictHangingFaces action set with
    averaging gets one ClearFaceProjections action set per such restriction.
    These action sets come first within the task. Calling the function twice
    adds nothing.

    ## Why the clearing has to come first

    The order of a task's action sets is part of the data dependencies.
    @ref peano4.api.taskgraph.compiler.TaskGraphAssembly turns the grid events
    of each action set into tasks of their own, and such a task only waits for
    the tasks on its faces which belong to the same or to an earlier action set.
    With the clearing behind the projection, the projection onto a face did not
    wait for the clearing of this face. With several threads, the clearing at
    times ran after the projection and wiped it: Halos held zeros instead of
    the neighbour's data, the solution turned into NaNs at single volumes, and
    the adaptive mesh differed from run to run. The action set hence also gets
    the smallest descend_invocation_order of the task's action sets, as the
    steps sort their action sets by it.

    ## Why the clearing is part of the projection task

    The face data which the projection writes and the restriction accumulates
    are TEMPORARY, i.e. Peano creates them at the beginning of a mesh traversal
    and destroys them at its end. Clearing and projection hence have to share
    one traversal. Task graph compilers keep the action sets of one task
    together, but they do not know that two tasks which share TEMPORARY data
    must not be separated. When the clearing was a task of its own, the
    compilers sequential and producer-consumer* put it into a traversal of its
    own. The restriction then accumulated onto uninitialised memory: With
    adaptive meshes, coarse faces held NaNs, and the mesh differed from the one
    of the compiler fusion.

    The clearing acts in the first event of a face. A compiler which orders
    tasks by their events hence cannot let the projection task follow, within one
    traversal, a task which acts in cell events. The history and the
    measured costs are in
    src/peano4/api/taskgraph/adrs/0003-clearing-the-face-projections.md.

    @param graph: peano4.api.taskgraph.Graph
      The graph is altered.

    @return [peano4.api.taskgraph.Task]
      The tasks which have received a clearing.

    """
    result = []
    for task in graph.tasks:
        if any(isinstance(a, ClearFaceProjections) for a in task.action_sets):
            continue
        restrictions = [
            action_set
            for action_set in task.action_sets
            if isinstance(action_set, RestrictHangingFaces) and action_set.clears_faces
        ]
        clearings = []
        for restriction in restrictions:
            assert (
                restriction.patch_overlap in task.face_data_access
            ), f"Task {task.name} restricts {restriction.patch_overlap.name} but does not declare the face data"
            clearing = ClearFaceProjections(restriction)
            clearing.descend_invocation_order = min(
                action_set.descend_invocation_order for action_set in task.action_sets
            )
            task.add_action_set(clearing)
            clearings.append(clearing)
        if restrictions:
            # add_action_set() appends, but the clearing has to come first
            task.action_sets[:] = clearings + [
                action_set for action_set in task.action_sets if action_set not in clearings
            ]
            result.append(task)
    return result
