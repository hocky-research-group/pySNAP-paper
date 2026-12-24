#!/bin/bash
#SBATCH --job-name=dybond-compare
#SBATCH --account=torch_pr_156_chemistry
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/gmh4/software/logs/compare_dybond_%j.log
#
# Written for NYU's Torch cluster. Compares a candidate DyBond-v2 build with the one
# installed in the production overlay, on the paper's own production setups.
#   sbatch compare_dybond_builds.sbatch <candidate source dir>
# The candidate is built beside the overlay with the overlay's recipe and loaded ahead
# of the installed plugin. The job runs the DyBond suite on this GPU against the
# candidate, then runs four production SPoints of the smoke tree from their initial
# configurations, 20000 steps each: on CPU with the installed and the candidate plugin,
# and on GPU with the installed plugin twice and the candidate once. Matching
# fingerprints (dynamic bonds and positions every 500 steps) mean bit-identical runs.
# The installed pair on GPU shows whether GPU runs are reproducible at all.
set -uo pipefail
SRC=${1:?candidate source dir}
SW=/scratch/gmh4/software
IMG=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
OVERLAY=$SW/pysnap_v2.ext3
V2=/projects/rps/gmh4/hockygroup/gmh4/projects/linked-gels/pysnap-paper_v2
HARNESS=$V2/cluster/compare_dybond_builds.py
WORK=$SW/staging/compare_$SLURM_JOB_ID
STATUS=$SW/logs/COMPARE_DYBOND_STATUS
rm -f "$STATUS"
mkdir -p "$WORK"
echo "node $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader)  job $SLURM_JOB_ID"
echo "candidate $SRC ($(cat "$SRC/COMMIT" 2>/dev/null))"

inside() {  # inside <commands>: run in the container with the stack, overlay read-only
    singularity exec --nv --overlay "$OVERLAY:ro" "$IMG" /bin/bash -c \
        "set -uo pipefail; source /ext3/env.sh; $1"
}

echo "### build"
inside "cd $SRC && rm -rf build/dybond &&
    cmake -B build/dybond -S . -DCMAKE_CXX_FLAGS=-march=x86-64-v3 \
        -DCMAKE_C_FLAGS=-march=x86-64-v3 \
        -DHOOMD_DIR=/ext3/miniforge3/envs/pysnap/lib/cmake/hoomd > $WORK/cmake.log 2>&1 &&
    cmake --build build/dybond --parallel 8 >> $WORK/cmake.log 2>&1" ||
    { echo "build failed; see $WORK/cmake.log"; tail -20 "$WORK/cmake.log";
      echo "failed: build" > "$STATUS"; exit 1; }
grep -i "warning:" "$WORK/cmake.log" | sort | uniq -c | head
PLUGIN=$SRC/build

echo "### DyBond suite on this GPU against the candidate"
cat > "$SRC/tests/conftest.py" <<EOF
import hoomd
hoomd.__path__.insert(0, "$PLUGIN")
EOF
inside "cd $SRC/tests && python -c 'import conftest, hoomd.dybond; print(hoomd.dybond.__file__)' &&
    python -m pytest test_hoomd_plugin.py test_set_temperature.py -q -p no:cacheprovider \
        -o addopts='' 2>&1 | tail -4"

# One production SPoint per example: experiment, SPoint, and the driver's int cast.
CASES="NC|prod/spoints/epsilon_8.0_kon_50.0_rep_0|cast
mixture|prod/spoints/epsilon_10.0_eta_0.05_nc_2000|cast
emulsion/colloid_D50_N100|prod/spoints/epsilon_15.0_eta_0.08_nc_1|
emulsion_rigid_core/long_D50_N100_n25|prod/spoints/epsilon_15.0_eta_0.08_nc_1|"

echo "### production setups"
while IFS='|' read -r exp sp cast; do
    src=$V2/smoke/$exp/$sp
    eq=$(readlink "$src/equil")                     # ../../../equil/spoints/<name>
    for variant in cpu_installed cpu_candidate gpu_installed gpu_installed2 gpu_candidate; do
        dest=$WORK/$variant/$exp/$sp
        mkdir -p "$dest" "$WORK/$variant/$exp/equil/spoints"
        ln -sfn "$V2/smoke/$exp/equil/spoints/$(basename "$eq")" \
            "$WORK/$variant/$exp/equil/spoints/$(basename "$eq")"
        for f in params.pkl seed.txt init_placed.gsd; do
            [ -e "$src/$f" ] && cp "$src/$f" "$dest/"
        done
        ln -sfn "$eq" "$dest/equil"
        device=${variant%%_*}
        plugin=""
        [ "${variant#*_}" = candidate ] && plugin="--plugin-dir $PLUGIN"
        inside "cd $dest && python $HARNESS --device $device --steps 20000 --chunk 500 \
            --out fingerprints.json $plugin ${cast:+--cast-num-molecules}" > "$dest/run.log" 2>&1
        echo "$exp $variant rc=$? $(tail -1 "$dest/run.log")"
    done
done <<< "$CASES"

echo "### comparison"
inside "python - $WORK" <<'PY' | tee "$WORK/summary.txt"
import glob, json, os, sys
work = sys.argv[1]
def load(variant, exp):
    path = glob.glob(os.path.join(work, variant, exp, "prod/spoints/*/fingerprints.json"))
    return json.load(open(path[0])) if path else None
exps = sorted({os.path.relpath(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(p)))), os.path.join(work, "cpu_installed"))
               for p in glob.glob(os.path.join(work, "cpu_installed", "**", "fingerprints.json"), recursive=True)})
for exp in exps:
    for a, b in [("cpu_installed", "cpu_candidate"), ("gpu_installed", "gpu_installed2"),
                 ("gpu_installed", "gpu_candidate")]:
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
echo "done (job $SLURM_JOB_ID)" > "$STATUS"
