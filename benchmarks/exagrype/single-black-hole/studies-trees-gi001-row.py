"""

CSV row of one run of studies-trees-gi001.sh

    python3 -I studies-trees-gi001-row.py run.log "fv,0,224,224,1.5" wall_seconds exit_code

The prefix is the leading columns of the row. The script adds the number of
sweeps, the time of the setup, the sum, the minimum and the last of the time
step sweeps, the number of non-empty trees at the end of the run, the largest
number of local cells of any tree and the number of virtual cells at the end,
the wall time, the exit code, a time stamp, and the times of all sweeps.

"""

import re
import sys
import time

text = open(sys.argv[1]).read()
steps = [float(x) for x in re.findall(r"reportStep\(\w+\)\s+step TimeStep: ([0-9.e+-]+)s", text)]
setup = re.search(r"SetupSimulation: ([0-9.e+-]+)s\s+\(avg", text)
stats = re.findall(r"dumpStatistics\(\)\s+(\d+) tree\(s\): (.*) total=(\d+)/(\d+)", text)

row = [
    len(steps),
    setup.group(1) if setup else "",
    round(sum(steps), 3),
    min(steps) if steps else "",
    steps[-1] if steps else "",
]
if stats:
    trees, per_tree, local, virtual = stats[-1]
    local_per_tree = [int(x) for x in re.findall(r"#\d+:(\d+)/", per_tree)]
    row += [sum(1 for x in local_per_tree if x > 0), max(local_per_tree), virtual]
else:
    row += ["", "", ""]
row += [sys.argv[3], sys.argv[4], time.strftime("%F-%T"), ";".join(str(x) for x in steps)]
print(",".join([sys.argv[2]] + [str(x) for x in row]))
