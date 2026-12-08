#!/bin/bash -l
# Number-of-trees study of the single black hole on gi001.
#
# Which number of trees works best for the hardcoded load balancing with the
# equidistant decomposition, i.e. the splitting which SpreadOut aims for? For
# each scheme, AMR level and number of trees, the script generates, builds and
# runs single-black-hole.py for only a few time steps, and appends one row to
# <work directory>/results.csv.
#
# Run it ON gi001 (ssh gi001, no Slurm job), from a data area, never from the
# home directory:
#
#   cd <data area>/sbh-trees && \
#   PEANO_SRC=<data area>/<build>/peano-src \
#   /path/to/studies-trees-gi001.sh fv 0 224 112 56 28 14 7
#
# Arguments: scheme (fv|rk4fd4), number of AMR levels, then the tree counts in
# the order they are run. Environment (defaults in brackets):
#
#   PEANO_SRC     Peano build with GSL (build-gi001*.slurm), the directory with
#                 src/libTarch.a. Required.
#   WORK          Study directory [current directory]
#   THREADS       OpenMP threads of every run [all CPUs of the node, 224]
#   CPUS          Cores the runs are pinned to with taskset, e.g. 0-111 [none]
#   END_TIME      Simulated time. It decides the number of time steps, which the
#                 script reports in the CSV (sweeps). [see below]
#   DOMAIN_SIZE   [172, the profile variant; the integration study uses 172/3]
#   AMR_RADIUS    [2.0, as the integration study]
#   RUN_TIMEOUT   Seconds after which a run is stopped [1800]
#
# Default END_TIME is 9.5 time steps of the size 0.159, which FV yields on the
# regular mesh (measured on gi001, 6 Dec: end time 0.9 gave 7 sweeps), and which
# shrinks by 3 per AMR level (a guess for AMR levels: check the "sweeps" column
# of the first row and adapt END_TIME if it is far from 10).
#
# The hardcoded load balancing splits while the code time steps. The first
# sweeps are hence far more expensive than the last ones. The CSV therefore
# holds the times of all sweeps, their sum, the best one, and the last one.
#
# Builds are reused: a directory with the executable is not rebuilt, a
# directory with run.log is not run again.

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
SCHEME=$1
AMR=$2
shift 2
TREES=("$@")

if [ -z "$SCHEME" ] || [ -z "$AMR" ] || [ ${#TREES[@]} -eq 0 ]; then
  echo "usage: $0 fv|rk4fd4 <amr levels> <trees>..." >&2
  exit 1
fi
if [ -z "$PEANO_SRC" ] || [ ! -f "$PEANO_SRC/src/libTarch.a" ]; then
  echo "PEANO_SRC has to point to a Peano build (src/libTarch.a missing)" >&2
  exit 1
fi
WORK=${WORK:-$(pwd -P)}
case "$WORK/" in
  /cosma/home/*) echo "Do not run in the home directory" >&2; exit 1 ;;
esac
case "$SCHEME" in
  fv) SCHEME_ARGS="--scheme fv" ;;
  rk4fd4) SCHEME_ARGS="--scheme fd4 --rk-order 4" ;;
  *) echo "unknown scheme $SCHEME" >&2; exit 1 ;;
esac
if [ -z "$END_TIME" ]; then
  END_TIME=$(python3 -c "print(9.5 * 0.159 / 3**$AMR)")
fi
DOMAIN_SIZE=${DOMAIN_SIZE:-172.0}
AMR_RADIUS=${AMR_RADIUS:-2.0}
RUN_TIMEOUT=${RUN_TIMEOUT:-1800}

module purge
module load cosma/2024 python/3.12.4
module load intel_comp/2025.3.0
module load compiler-rt tbb umf compiler mpi
module load gsl/2.8

## CPUS pins the runs (not the builds) to these cores, e.g. 0-111, so that
## another job can use the rest of the node undisturbed. THREADS then defaults
## to the number of these cores.
PIN=""
if [ -n "$CPUS" ]; then
  PIN="taskset -c $CPUS"
  CPU_COUNT=$(taskset -c "$CPUS" nproc)
fi
THREADS=${THREADS:-${CPU_COUNT:-$(nproc)}}
export OMP_NUM_THREADS=$THREADS
export PYTHONPATH=$PEANO_SRC/src
export PYTHONUNBUFFERED=1
which icpx python3 || exit 1

mkdir -p "$WORK"
CSV=$WORK/results.csv
if [ ! -f "$CSV" ]; then
  echo "scheme,amr,trees,threads,end_time,sweeps,setup_s,step_total_s,step_min_s,step_last_s,final_trees,final_max_local,final_virtual,run_wall_s,exit_code,date,step_times_s" >"$CSV"
fi

for N in "${TREES[@]}"; do
  if [ "$N" -lt 2 ]; then
    echo "The hardcoded load balancing needs at least 2 trees; skipping $N" >&2
    continue
  fi
  DIR=$WORK/$SCHEME/amr-$AMR/trees-$N
  mkdir -p "$DIR"
  if [ ! -x "$DIR/single-black-hole" ]; then
    echo "=== $(date +%T) build $SCHEME amr-$AMR trees-$N"
    # shellcheck disable=SC2086
    python3 -u "$PEANO_SRC/benchmarks/exagrype/single-black-hole/single-black-hole.py" \
      $SCHEME_ARGS --variant profile --domain-size "$DOMAIN_SIZE" --volume-size 1.2 \
      --patch-size 6 --amr-levels "$AMR" --amr-radius "$AMR_RADIUS" \
      --end-time "$END_TIME" --plot-interval 0 --checkpoint-interval 0 \
      --compiler producer-consumer-fusion \
      --load-balancing hardcoded --decomposition equidistant --trees "$N" \
      --verbosity text --output-directory "$DIR" --peano-directory "$PEANO_SRC" \
      2>&1 | { head -c 100M >"$DIR/generate.log"; cat >/dev/null; }
    if [ ! -x "$DIR/single-black-hole" ]; then
      echo "build failed, see $DIR/generate.log" >&2
      tail -n 30 "$DIR/generate.log" >&2
      echo "$SCHEME,$AMR,$N,$THREADS,$END_TIME,,,,,,,,build-failed,$(date +%F-%T)" >>"$CSV"
      continue
    fi
  fi
  if [ -f "$DIR/run.log" ]; then
    echo "=== $DIR already run, skipping"
    continue
  fi
  echo "=== $(date +%T) run $SCHEME amr-$AMR trees-$N with $THREADS threads"
  start=$(date +%s.%N)
  (cd "$DIR" && timeout "$RUN_TIMEOUT" $PIN ./single-black-hole 2>&1 | { head -c 200M >run.log.tmp; cat >/dev/null; }; exit "${PIPESTATUS[0]}")
  status=$?
  wall=$(python3 -c "print(round($(date +%s.%N) - $start, 2))")
  mv "$DIR/run.log.tmp" "$DIR/run.log"
  python3 -I "$HERE/studies-trees-gi001-row.py" "$DIR/run.log" "$SCHEME,$AMR,$N,$THREADS,$END_TIME" "$wall" "$status" >>"$CSV"
  tail -n 1 "$CSV"
done
echo "=== done, results in $CSV"
