#!/bin/bash
#SBATCH --job-name=paper-figdata
#SBATCH --account=torch_pr_156_chemistry
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=%x_%j.log
# Recompute every data input of Figs. 9-11 from a production tree, into fresh
# directories named by TAG, so earlier results stay beside them for comparison.
#
#   sbatch --chdir=<tree> cluster/analyze_paper_figures.sbatch [TAG]
#
# Writes, under the tree:
#   NC/results/<TAG>/              caches, S(k), Fs(k*,t), C(t) (Fig. 9)
#   NC/results/<TAG>/events/       event-based C_c and C_i (bondcorr_events_kon.py)
#   mixture/results/<TAG>/multibond/                       (Fig. 10C)
#   emulsion_rigid_core/results/<TAG>/data/                (Fig. 11C)
#   figures/frames_<TAG>/          last frames for the OVITO snapshots
# Refuses to start if any of these exists.
set -euo pipefail
TREE=$(pwd)
TAG=${1:-v2}
PY=${PY:-/scratch/gmh4/software/pysnap_v2_python.sh}
NC_OUT=$TREE/NC/results/$TAG
MIX_OUT=$TREE/mixture/results/$TAG
RIGID_OUT=$TREE/emulsion_rigid_core/results/$TAG/data
FRAMES=$TREE/figures/frames_$TAG
for d in "$NC_OUT" "$MIX_OUT" "$TREE/emulsion_rigid_core/results/$TAG" "$FRAMES"; do
    [ -e "$d" ] && { echo "exists, refusing: $d"; exit 1; }
done
echo "tree $TREE tag $TAG python $PY host $(hostname) $(date -Is)"
cat "$TREE/EXAMPLES_VERSION.txt" "$TREE/SOFTWARE_VERSIONS.txt" 2>/dev/null || true
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "== NC $(date -Is)"
cd "$TREE/NC"
export NC_RESULTS_DIR=$NC_OUT
"$PY" analyze/extract_traj.py
"$PY" analyze/plot_sk_kon.py --kon 2,10,50 --no-legend --format pdf --n-frames 60
"$PY" analyze/plot_fskt_kon.py --kon 2,10,50 --show-fit --format pdf
"$PY" analyze/plot_bondcorr_kon.py --kon 2,10,50 --format pdf
"$PY" analyze/bondcorr_events_kon.py --kon 2,10,50 --outdir "$NC_OUT/events"
unset NC_RESULTS_DIR

echo "== mixture $(date -Is)"
cd "$TREE/mixture"
"$PY" analyze/calculate_multibond_batch.py "$TREE/mixture/prod/spoints" "$MIX_OUT"

echo "== rigid core $(date -Is)"
cd "$TREE/emulsion_rigid_core"
"$PY" analyze/outer_radius_vs_D.py long_D50_N100_n25 long_D100_N200_n50 \
    long_D150_N400_n100 long_D200_N800_n200 --out "$RIGID_OUT"

echo "== frames $(date -Is)"
mkdir -p "$FRAMES"
cd "$TREE"
"$PY" - "$FRAMES" <<'EOF'
import sys
import gsd.hoomd
out = sys.argv[1]
pairs = {f"mixture_nc{nc}_last.gsd": f"mixture/prod/spoints/epsilon_10.0_eta_0.05_nc_{nc}/trajdump.gsd"
         for nc in (400, 800, 1200, 1600, 1800, 2000)}
pairs["nc_kon50_last.gsd"] = "NC/prod/spoints/epsilon_8.0_kon_50.0_rep_0/trajdump.gsd"
for d, run in ((50, "long_D50_N100_n25"), (100, "long_D100_N200_n50"), (200, "long_D200_N800_n200")):
    pairs[f"rigid_D{d}_last.gsd"] = (f"emulsion_rigid_core/{run}/prod/spoints/"
                                     "epsilon_15.0_eta_0.08_nc_1/trajdump.gsd")
for name, src in pairs.items():
    with gsd.hoomd.open(src, "r") as traj:
        frame = traj[-1]
    with gsd.hoomd.open(f"{out}/{name}", "w") as dst:
        dst.append(frame)
    print(name, "step", frame.configuration.step, "N", frame.particles.N, flush=True)
EOF
"$PY" figures/prepare_frames.py "$FRAMES/rigid_D100_last.gsd" "$FRAMES/rigid_D100_whole.gsd"
echo "== done $(date -Is)"
