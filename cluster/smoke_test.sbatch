#!/bin/bash
#SBATCH --job-name=pysnap-smoke
#SBATCH --account=torch_pr_156_chemistry
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00   # short: eligible for backfill while the GPU queue is full
#SBATCH --output=/projects/rps/gmh4/hockygroup/gmh4/projects/linked-gels/pysnap-paper_v2/smoke/smoke_%j.log
#
# Written for NYU's Torch cluster. Adapt the paths and the account; see README.md here.
# Short runs of each example through the same runner the dispatcher uses
# (.workflow/spoint.sh), equilibration then production, to check the software
# stack and the ported drivers and to measure throughput before the full sweeps.
set -uo pipefail
SMOKE=/projects/rps/gmh4/hockygroup/gmh4/projects/linked-gels/pysnap-paper_v2/smoke
PY=/scratch/gmh4/software/pysnap_v2_python.sh
cp /scratch/gmh4/software/pysnap_v2.VERSIONS.txt "$SMOKE/../SOFTWARE_VERSIONS.txt"
rm -f "$SMOKE/SMOKE_DONE"
echo "node $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader)"

# First look at the stack on a GPU node, through the repository's own check script.
# Reported, not enforced: the example runs below are the real test, and a fault in the
# check script itself must not cost the whole job.
"$PY" "$SMOKE/../check_install.py" --gpu || echo "(check script failed)"

# The NC dynamic-bond event recorder, on CPU and on this node's GPU.
echo; echo "### NC bond-event tests"
"$PY" -m pytest "$SMOKE/../NC/scripts/prod/test_bond_events.py" -q -p no:cacheprovider \
    -o addopts="" 2>&1 | grep -v FUSE | tail -n 3

run() {  # run <experiment dir> <equil SPoint glob> <prod SPoint glob> [between]
    # [between] is a command run in the experiment directory after equilibration,
    # for the emulsions, whose droplets are brought to contact between the stages.
    cd "$SMOKE/$1" || return
    for sp_glob in "equil/spoints/$2" "prod/spoints/$3"; do
        if [ "$sp_glob" = "prod/spoints/$3" ] && [ -n "${4:-}" ]; then
            printf '\n### %s  %s\n' "$1" "$4"
            eval "$4" 2>&1 | tail -n 4
        fi
        sp=$(ls -d $sp_glob | head -1)
        t0=$(date +%s)
        bash .workflow/spoint.sh "$sp" > /dev/null 2>&1
        rc=$?
        t1=$(date +%s)
        printf '\n### %s  %s  rc=%s  status=%s  %ss\n' "$1" "$sp" "$rc" \
            "$(cat "$sp/.spoint_info/status" 2>/dev/null)" "$((t1 - t0))"
        grep -m1 "use_set_temperature" "$sp/spoint.log" 2>/dev/null
        tail -n 6 "$sp/spoint.log" 2>/dev/null
    done
}

run NC '*' '*kon_10*'
# kon = 50 has the largest per-sweep probability, kon n dt = 0.5.
# Equilibration is shared, so only production runs again.
cd "$SMOKE/NC" && sp=$(ls -d prod/spoints/*kon_50* | head -1) && t0=$(date +%s) &&
    bash .workflow/spoint.sh "$sp" > /dev/null 2>&1
printf '\n### NC  %s  rc=%s  status=%s  %ss\n' "$sp" "$?" \
    "$(cat "$sp/.spoint_info/status" 2>/dev/null)" "$(( $(date +%s) - t0 ))"
tail -n 6 "$sp/spoint.log" 2>/dev/null

# The events stored in each trajectory must replay to the bonds of every frame.
echo; echo "### NC dynamic-bond events in the trajectories"
"$PY" - <<'PY'
import glob, sys
sys.path.insert(0, "prod")
import bond_events as be
# Only the production points this job ran have a trajectory.
for path in sorted(glob.glob("prod/spoints/*/trajdump.gsd")):
    sp = path.rsplit("/", 1)[0]
    try:
        rec = be.read_trajectory(path)
    except Exception as err:
        print(f"{sp}: FAILED ({type(err).__name__}: {err})")
        continue
    ev = rec["events"]
    print(f"{sp}: {len(rec['frame_steps'])} frames, {int((ev[:, 2] == be.FORMED).sum())} "
          f"formed, {int((ev[:, 2] == be.BROKEN).sum())} broken; replays to every frame")
PY
run mixture '*nc_400' '*nc_400'
run mixture '*nc_2000' '*nc_2000'
run emulsion/colloid_D50_N100 '*' '*' '"$PY" scripts/place_droplets.py'
run emulsion/colloid_D200_N800 '*' '*' '"$PY" scripts/place_droplets.py'
run emulsion_rigid_core/long_D50_N100_n25 '*' '*' '"$PY" scripts/place_droplets.py'

# The mixture analysis maps particles to molecules by position: all colloid
# beads first, then all star beads. Check that the generated system is ordered
# that way, bead by bead, against the molecule definitions.
echo; echo "### particle order in the mixture's initial configurations"
cd "$SMOKE/mixture"
"$PY" - <<'PY'
import glob, json
import gsd.hoomd
import numpy as np
types = json.load(open("params/particles.json"))["types"]
nc_ids = json.load(open("params/molecules/NC.json"))["particle_typeid"]
tp_ids = json.load(open("params/molecules/tpeg.json"))["particle_typeid"]
for nc in (400, 2000):
    path = glob.glob(f"equil/spoints/*nc_{nc}/init.gsd")[0]
    frame = gsd.hoomd.open(path)[0]
    got = [frame.particles.types[t] for t in frame.particles.typeid]
    nt = int(3000 - 6 * nc / 4)
    want = [types[t] for t in nc_ids] * nc + [types[t] for t in tp_ids] * nt
    ok = got == want
    first_bad = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)
    print(f"nc={nc}: N={len(got)} (expected {len(want)}) "
          f"{'order matches' if ok else f'MISMATCH, first at particle {first_bad}'}")
PY

echo "done (job $SLURM_JOB_ID)" > "$SMOKE/SMOKE_DONE"
