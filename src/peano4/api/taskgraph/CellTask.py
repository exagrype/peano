# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org

from peano4.api.solversteps.ActionSet import ActionSet

from .EntityTask import EntityTask
from .Task import Task


class CellTask(EntityTask):
    """!

    A task which works on cells only

    The loop bodies touch_first_time and touch_last_time are run in touchCellFirstTime()
    and touchCellLastTime().

    @see peano4.api.taskgraph.EntityTask.EntityTask

    """

    ADMISSIBLE_ENTITY = Task.GridEntity.CELL
    FIRST_OPERATION = ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME
    LAST_OPERATION = ActionSet.OPERATION_TOUCH_CELL_LAST_TIME
