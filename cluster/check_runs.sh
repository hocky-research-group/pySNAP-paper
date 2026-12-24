#!/bin/bash
# Check the runs of an example: every trajectory reads, and its frames advance evenly.
#
#   bash check_runs.sh <example dir> [stage] [python]
#
# Two failures this catches, neither of which announces itself:
#
#   * Two Slurm jobs writing one SPoint's trajectory at the same time. The file is
#     silently corrupt — unreadable, or with frames repeated or out of order — while the
#     status still says "complete", written by whichever job finished first.
#   * A trajectory that no longer opens, for that reason or any other. Finding out at
#     analysis time, after the runs are gone from the queue, is expensive.
#
# More than one job per SPoint is reported but is not itself a problem: a stage that was
# stopped by its walltime and submitted again continues the same trajectory in a second
# job. What matters is whether the frames it left behind are whole and in order.
#
# Run it after submitting, and again when the runs finish.
set -uo pipefail

EXAMPLE=${1:?usage: check_runs.sh <example dir> [stage] [python]}
STAGE=${2:-prod}
PYTHON=${3:-/scratch/gmh4/software/pysnap_v2_python.sh}

cd "$EXAMPLE" || exit 1
echo "=== $EXAMPLE/$STAGE"
printf '%-46s %5s  %-10s\n' SPOINT JOBS STATUS

for spoint in "$STAGE"/spoints/*/; do
    name=$(basename "$spoint")
    jobs=$(ls "$spoint"/slurm_*.out 2>/dev/null | wc -l | tr -d ' ')
    status=$(cat "$spoint/.spoint_info/status" 2>/dev/null)
    printf '%-46s %5s  %-10s\n' "$name" "$jobs" "${status:-none}"
done

echo
echo "=== trajectories"
"$PYTHON" - "$STAGE" <<'PY'
import glob
import sys

import numpy as np
import gsd.hoomd

stage = sys.argv[1]
bad = 0
for path in sorted(glob.glob(f"{stage}/spoints/*/trajdump.gsd")):
    name = path.split("/")[-2]
    try:
        with gsd.hoomd.open(path) as trajectory:
            steps = np.array([frame.configuration.step for frame in trajectory])
    except Exception as exc:
        bad += 1
        print(f"{name:46s} UNREADABLE: {type(exc).__name__}: {exc}")
        continue
    if steps.size == 0:
        print(f"{name:46s} no frames")
        continue
    spacing = sorted(set(np.diff(steps).tolist()))
    note = ""
    if steps.size > 1 and (spacing[0] <= 0 or len(spacing) > 1):
        bad += 1
        note = f"  FRAMES REPEATED, OUT OF ORDER OR UNEVEN: spacings {spacing[:5]}"
    print(f"{name:46s} {steps.size:5d} frames, steps {steps[0]}..{steps[-1]}{note}")
sys.exit(1 if bad else 0)
PY
trajectory_status=$?

if [ "$trajectory_status" -ne 0 ]; then
    echo
    echo "PROBLEMS FOUND: an unreadable trajectory, or frames repeated or out of order,"
    echo "is what two jobs writing one SPoint at once leave behind."
    echo "Cancel any extra job, delete the trajectory, clear the SPoint's status,"
    echo "and submit that SPoint again; its seed.txt makes the rerun reproducible."
    echo "Move the failed attempt's slurm_*.out and spoint.log into a subdirectory of"
    echo "the SPoint, so the job count reflects the attempt now running."
    exit 1
fi
echo
echo "every trajectory reads, with frames in order at an even spacing"
