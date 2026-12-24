#!/bin/bash
# Written for NYU's Torch cluster. Adapt PROJ, SW, PYTHON_PATH, and ACCOUNT; see README.md here.
# Set up the pySNAP paper examples in the project directory on Torch.
#
#   bash setup_workflows.sh <examples.tar> <examples commit>
#
# Unpacks the committed examples, defines each workflow with its
# scripts/setup_workflow.py, and prepares smoke/, a copy with short runs used to
# check the stack and measure throughput before the full sweeps are submitted.
# Ends by reading every production SPoint's pickled parameters and refusing any
# whose per-sweep bonding probability k n dt exceeds 0.5.
set -euo pipefail

TAR=$1
COMMIT=$2
PROJ=/projects/rps/gmh4/hockygroup/gmh4/projects/linked-gels/pysnap-paper_v2
SW=/scratch/gmh4/software
PYTHON_PATH=$SW/pysnap_v2_python.sh
ACCOUNT=torch_pr_156_chemistry
export PATH=$SW/pysnap-cli/bin:$PATH  # workflow CLI; its python has snap_workflow and numpy

[ -e "$PROJ" ] && { echo "error: $PROJ already exists" >&2; exit 1; }
mkdir -p "$PROJ"
cd "$PROJ"
tar -xf "$TAR"
# Software versions are recorded by the smoke job, which runs after the build.
echo "pySNAP_paper_examples $COMMIT" > EXAMPLES_VERSION.txt

setup() {  # setup <experiment dir>
    (cd "$1" && python scripts/setup_workflow.py --python-path "$PYTHON_PATH" --account "$ACCOUNT")
}

geometry() {  # geometry <experiment dir> <D> <N>
    (cd "$1" &&
     sed -i -e "s/^DIAMETER=.*/DIAMETER=$2/" -e "s/^NUM_ANCHORS=.*/NUM_ANCHORS=$3/" scripts/setup_molecules.sh &&
     bash scripts/setup_molecules.sh > setup_molecules.log)
}

rigid_geometry() {  # rigid_geometry <experiment dir> <D> <P> <n>
    (cd "$1" &&
     sed -i -e "s/^DIAMETER=.*/DIAMETER=$2/" -e "s/^NUM_PATCHES=.*/NUM_PATCHES=$3/" \
            -e "s/^NUM_CORES=[0-9]*/NUM_CORES=$4/" scripts/setup_molecules.sh &&
     bash scripts/setup_molecules.sh > setup_molecules.log)
}

emulsion() {  # emulsion <example root> <D> <N>
    local dir=$1/colloid_D$2_N$3
    mkdir "$dir" && cp -r "$1/params" "$1/scripts" "$dir"/
    geometry "$dir" "$2" "$3"
    setup "$dir"
}

rigid() {  # rigid <example root> <D> <P> <n>: Fig. 11 geometry, n = P/4 tether beads
    local dir=$1/long_D$2_N$3_n$4
    mkdir "$dir" && cp -r "$1/params" "$1/scripts" "$dir"/
    rigid_geometry "$dir" "$2" "$3" "$4"
    setup "$dir"
}

# ---- the paper's runs ----
setup NC
setup mixture
for g in "50 100" "100 200" "150 400" "200 800"; do
    emulsion emulsion $g
done
for g in "50 100 25" "100 200 50" "150 400 100" "200 800 200"; do
    rigid emulsion_rigid_core $g
done

# ---- smoke copies: equilibration 2e4 steps, production 1e5 steps ----
# pySNAP pickles each SPoint's params when the sweep is created, so the short
# run lengths go into a fresh copy before its workflow is defined.
mkdir smoke
tar -xf "$TAR" -C smoke
for d in smoke/NC smoke/mixture smoke/emulsion smoke/emulsion_rigid_core; do
    sed -i -E 's/("steps"\s*:\s*)[0-9.e+]+/\12e4/' "$d/params/equil/run_details.json"
    sed -i -E 's/("steps"\s*:\s*)[0-9.e+]+/\11e5/' "$d/params/prod/run_details.json"
done
setup smoke/NC
setup smoke/mixture
for g in "50 100" "200 800"; do
    emulsion smoke/emulsion $g
done
rigid smoke/emulsion_rigid_core 50 100 25

RUNS="NC mixture emulsion/colloid_D*_N* emulsion_rigid_core/long_D*"
SMOKE="smoke/NC smoke/mixture smoke/emulsion/colloid_D*_N* smoke/emulsion_rigid_core/long_D*"
echo "=== set up ==="
for d in $RUNS $SMOKE; do
    printf '%-44s equil %s  prod %s\n' "$d" "$(ls $d/equil/spoints | wc -l)" "$(ls $d/prod/spoints | wc -l)"
done

echo "=== production SPoints as pickled: steps, bonding period n, largest k n dt ==="
for d in $RUNS $SMOKE; do
    for sp in $d/prod/spoints/*/; do
        python - "$sp" <<'PY'
import sys
import snap_workflow as w
sp = sys.argv[1]
p = w.load_params(sp).params
n = int(p["prod"]["dybond"]["trigger"])
dt = float(p["integrator"]["dt"])
steps = p["prod"]["run_details"]["steps"]
kon = max(float(s["kon"]) for s in p["prod"]["dybond"]["specs"].values())
prob = kon * n * dt
print(f"{sp:72s} steps {steps:>10}  n {n:4d}  kon {kon:5g}  kon n dt {prob:.3f}")
if prob > 0.5 + 1e-12:
    sys.exit(f"error: {sp} has kon n dt = {prob} > 0.5")
PY
    done
done
