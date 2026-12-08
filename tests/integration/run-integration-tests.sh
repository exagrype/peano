#!/bin/bash
# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
#
# Run the four studies of the ExaHyPE 2 integration test with short end times,
# i.e. at most 20 time steps per run, apart from the single black hole. See
# documentation/exahype2/integration-test/SKILL.md for how to read the results.
#
#   tests/integration/run-integration-tests.sh <work directory>
#
# The work directory has to be outside of the repository. Finished runs in it
# are reused, i.e. use a new directory after changes to Peano or to the end
# times below. Each study writes its output into <work directory>/<study>.log.
#
# The studies have no timeout. A watchdog hence sends SIGTERM to any simulation
# in the work directory which runs longer than RUN_TIMEOUT seconds (default:
# 900), so the study records a failure and continues. It notes this in
# watchdog.log. We use SIGTERM, as the gauge wave study takes SIGKILL for a run
# which ran out of memory.
#
# The generated code is compiled with the Intel compiler. It is taken from
# INTEL_COMPILER_DIRECTORY if this directory exists, and from the PATH otherwise.
#
# Once a study has completed successfully, the script deletes all Peano patch
# files (*.peano-patch-file*) which the study has written into its work
# directory: They are only needed to compute the study's verdicts, i.e. by then
# they are temporary files, but they take up most of the disk space. It keeps
# them for a study which fails, so the failure can be analysed. The cleanup
# happens per study and not per run or set, as the studies read the patch
# files of earlier runs (the references of the point source and single black
# hole, and the reuse test of the entropy wave). As a consequence, a study
# which has passed is rerun from scratch in the same work directory, i.e. use a
# new directory to rerun it anyway.
#
# The script exits with a non-zero status if any study fails.

## End times. The runs on the finest mesh take at most 20 time steps. All meshes
## of a convergence study stop at the same time, i.e. coarser ones take fewer.
POINT_SOURCE_END_TIME=0.009
ENTROPY_WAVE_END_TIME=0.00158
GAUGE_WAVE_END_TIME=0.0185
## The single black hole takes more than 20 time steps on its refined meshes: Its
## coarsest time step size is some 0.09, and the Runge-Kutta runs refine the mesh
## while they time step. Its end times depend on the AMR levels (0.3 for zero and
## one level, 0.2 for two, 0.1 for three) and are set in integration-study.py.

if [ $# -ne 1 ]; then
  echo "usage: $0 <work directory outside of the repository>" >&2
  exit 2
fi

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
WORK=$(realpath -m "$1")
case "$WORK/" in
  "$ROOT"/*)
    echo "the work directory $WORK is inside the repository $ROOT" >&2
    exit 2
    ;;
esac
mkdir -p "$WORK" || exit 2

INTEL_COMPILER_DIRECTORY=${INTEL_COMPILER_DIRECTORY:-/opt/intel/oneapi/compiler/2024.2/bin}
if [ -d "$INTEL_COMPILER_DIRECTORY" ]; then
  export PATH="$INTEL_COMPILER_DIRECTORY:$PATH"
fi
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
RUN_TIMEOUT=${RUN_TIMEOUT:-900}

watchdog() {
  while true; do
    for process in /proc/[0-9]*; do
      executable=$(readlink "$process/exe" 2>/dev/null)
      case "$executable" in
        "$WORK"/*/gauge-wave | "$WORK"/*/smooth-convergence-test | "$WORK"/*/point-source | "$WORK"/*/single-black-hole)
          pid=${process#/proc/}
          age=$(ps -o etimes= -p "$pid" | tr -d ' ')
          if [ -n "$age" ] && [ "$age" -gt "$RUN_TIMEOUT" ]; then
            echo "$(date +%T) SIGTERM after ${age}s: $executable" >>"$WORK/watchdog.log"
            kill "$pid"
          fi
          ;;
      esac
    done
    sleep 30
  done
}
watchdog &
trap "kill $! 2>/dev/null" EXIT

FAILED=0

## Run one study: name, script (relative to benchmarks/), further arguments
study() {
  local name=$1 script=$2
  shift 2
  echo "$(date +%T) $name, log in $WORK/$name.log"
  python3 -u "$ROOT/benchmarks/$script" --work-directory "$WORK/$name" "$@" \
    >"$WORK/$name.log" 2>&1
  local status=$?
  echo "$(date +%T) $name exit $status"
  if [ $status -eq 0 ]; then
    remove_patch_files "$WORK/$name"
  else
    FAILED=1
  fi
}

## Delete the Peano patch files of a study which has passed (see the header)
remove_patch_files() {
  local directory=$1
  local count size
  count=$(find "$directory" -type f -name '*.peano-patch-file*' | wc -l)
  size=$(find "$directory" -type f -name '*.peano-patch-file*' -print0 | du -ch --files0-from=- 2>/dev/null | tail -n 1 | cut -f1)
  find "$directory" -type f -name '*.peano-patch-file*' -delete
  echo "$(date +%T) deleted $count patch file(s) (${size:-0}) in $directory"
}

# The studies run one after another, as each of them uses all cores
cd "$WORK" || exit 2
study point-source exahype2/euler/point-source/amr-study.py \
  --end-time $POINT_SOURCE_END_TIME
study entropy-wave exahype2/euler/smooth-convergence-test/convergence-study.py \
  --end-time $ENTROPY_WAVE_END_TIME
study gauge-wave exagrype/gauge-wave/convergence-study.py \
  --end-time $GAUGE_WAVE_END_TIME --output-directory "$WORK/gauge-wave/out"
study single-black-hole exagrype/single-black-hole/integration-study.py

exit $FAILED
