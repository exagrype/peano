# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
import re


def read_task_type_names(filename):
    """!

    Names of the task types which a statistics file records

    ## Arguments:

    @param filename: str
      The statistics file. peano4::parallel::getTaskType() logs one message
      per type into it.

    ## Returns:

    A dictionary from the type number (str) to the name of the tasks.

    """
    with open(filename, "r") as file:
        return dict(re.findall(r'task type (\d+) is ([^"]+)"', file.read()))


def name_task_type(metric, names):
    """!

    Replace the task type number at the end of a metric with the task name

    ## Arguments:

    @param metric: str
      Column header of a statistics file, such as `...Identifier(2)`.

    @param names: dict
      Outcome of read_task_type_names().

    ## Returns:

    The metric with `(2: name)` in place of `(2)`. Metrics without a known
    type are returned unaltered.

    """
    return re.sub(
        r"\((\d+)\)\s*$",
        lambda m: f"({m[1]}: {names[m[1]]})" if m[1] in names else m[0],
        metric,
    )
