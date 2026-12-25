#!/bin/bash
#SBATCH --job-name=pysnap-release-compare
#SBATCH --account=torch_pr_156_chemistry
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/gmh4/software/logs/compare_pysnap_release_%j.log
#
# Written for NYU's Torch cluster. Compares released pySNAP (and DyBond-v2) code with
# the versions installed in the production overlay, on the paper's production setups.
#   sbatch compare_pysnap_release.sbatch <pySNAP source dir> <DyBond build dir> [steps]
# The pySNAP source is a checkout of the release; its three packages are put first on
# PYTHONPATH. The DyBond build dir holds a dybond/ plugin built against the overlay's
# HOOMD-blue (the build/ of compare_dybond_builds.sbatch). Four production SPoints of
# the smoke tree run on CPU from their initial configurations (default 20000 steps):
#   production  installed pySNAP and DyBond-v2 (the versions of the paper's runs)
#   pysnap      released pySNAP, installed DyBond-v2
#   release     released pySNAP and released DyBond-v2
# Matching fingerprints (dynamic bonds and positions every 500 steps) mean
# bit-identical runs. The job fails if any run fails or leaves no fingerprints.
set -uo pipefail
PYSNAP=${1:?pySNAP source dir}
DYBOND=${2:?DyBond build dir}
STEPS=${3:-20000}
SW=/scratch/gmh4/software
IMG=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
OVERLAY=$SW/pysnap_v2.ext3
V2=/projects/rps/gmh4/hockygroup/gmh4/projects/linked-gels/pysnap-paper_v2
HARNESS=$V2/cluster/compare_dybond_builds.py
WORK=$SW/staging/compare_pysnap_$SLURM_JOB_ID
STATUS=$SW/logs/COMPARE_PYSNAP_STATUS_$SLURM_JOB_ID
RELPATH=$PYSNAP/packages/snap_simulate/src:$PYSNAP/packages/snap_workflow/src:$PYSNAP/packages/snap_analyze/src
mkdir -p "$WORK"
echo "started $(date -Is) on $(hostname), job $SLURM_JOB_ID" > "$STATUS"
echo "pySNAP $PYSNAP ($(cat "$PYSNAP/COMMIT" 2>/dev/null)); DyBond $DYBOND ($(cat "$DYBOND/../COMMIT" 2>/dev/null)); steps $STEPS"

inside() {  # inside <commands>: run in the container with the stack, overlay read-only
    singularity exec --overlay "$OVERLAY:ro" "$IMG" /bin/bash -c \
        "set -uo pipefail; source /ext3/env.sh; $1"
}

echo "### modules each variant imports"
inside "python -c 'import snap_simulate, snap_workflow, hoomd.dybond; print(snap_simulate.__file__, snap_workflow.__file__, hoomd.dybond.__file__)'"
inside "PYTHONPATH=$RELPATH python -c 'import hoomd; hoomd.__path__.insert(0, \"$DYBOND\"); import snap_simulate, snap_workflow, hoomd.dybond; print(snap_simulate.__file__, snap_workflow.__file__, hoomd.dybond.__file__)'"

# One production SPoint per example: experiment, SPoint, and the driver's int cast.
CASES="NC|prod/spoints/epsilon_8.0_kon_50.0_rep_0|cast
mixture|prod/spoints/epsilon_10.0_eta_0.05_nc_2000|cast
emulsion/colloid_D50_N100|prod/spoints/epsilon_15.0_eta_0.08_nc_1|
emulsion_rigid_core/long_D50_N100_n25|prod/spoints/epsilon_15.0_eta_0.08_nc_1|"

echo "### production setups"
failed=0
while IFS='|' read -r exp sp cast; do
    src=$V2/smoke/$exp/$sp
    eq=$(readlink "$src/equil")                     # ../../../equil/spoints/<name>
    for variant in production pysnap release; do
        dest=$WORK/$variant/$exp/$sp
        mkdir -p "$dest" "$WORK/$variant/$exp/equil/spoints"
        ln -sfn "$V2/smoke/$exp/equil/spoints/$(basename "$eq")" \
            "$WORK/$variant/$exp/equil/spoints/$(basename "$eq")"
        for f in params.pkl seed.txt init_placed.gsd; do
            [ -e "$src/$f" ] && cp "$src/$f" "$dest/"
        done
        ln -sfn "$eq" "$dest/equil"
        env="" plugin=""
        [ $variant != production ] && env="PYTHONPATH=$RELPATH"
        [ $variant = release ] && plugin="--plugin-dir $DYBOND"
        inside "cd $dest && $env python $HARNESS --device cpu --steps $STEPS --chunk 500 \
            --out fingerprints.json $plugin ${cast:+--cast-num-molecules}" > "$dest/run.log" 2>&1
        rc=$?
        [ $rc -eq 0 ] && [ -s "$dest/fingerprints.json" ] || failed=$((failed + 1))
        echo "$exp $variant rc=$rc $(tail -1 "$dest/run.log")"
    done
done <<< "$CASES"

echo "### comparison"
inside "python - $WORK" <<'PY' | tee "$WORK/summary.txt"
import glob, json, os, sys
work = sys.argv[1]
def load(variant, exp):
    path = glob.glob(os.path.join(work, variant, exp, "prod/spoints/*/fingerprints.json"))
    return json.load(open(path[0])) if path else None
exps = sorted({os.path.relpath(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(p)))), os.path.join(work, "production"))
               for p in glob.glob(os.path.join(work, "production", "**", "fingerprints.json"), recursive=True)})
for exp in exps:
    for a, b in [("production", "pysnap"), ("production", "release")]:
        ra, rb = load(a, exp), load(b, exp)
        if ra is None or rb is None:
            print(f"{exp}: {a} vs {b}: MISSING"); continue
        fa, fb = ra["frames"], rb["frames"]
        first = next((i for i, (x, y) in enumerate(zip(fa, fb)) if x != y), None)
        same = first is None and len(fa) == len(fb)
        bonds = [x["n_bonds"] for x in fa]
        print(f"{exp}: {a} vs {b}: {'IDENTICAL' if same else 'DIFFER from frame %s (step %s)' % (first, fa[first]['step'] if first is not None else '?')}"
              f"  [{len(fa)} frames, steps {fa[0]['step']}..{fa[-1]['step']}, dynamic bonds {bonds[0]}..{bonds[-1]}]")
PY
echo "finished $(date -Is), failed runs $failed" >> "$STATUS"
[ $failed -eq 0 ]
