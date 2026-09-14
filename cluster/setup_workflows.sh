#!/bin/bash
# Written for NYU's Torch cluster. Adapt PROJ, SW, and ACCOUNT; see README.md here.
# Set up the pySNAP paper examples in the project directory on Torch.
#
#   bash setup_runs.sh <examples.tar> <examples commit>
#
# Unpacks the committed examples, defines each workflow with its
# scripts/setup_workflow.py, and prepares smoke/, a copy with short runs used to
# check the stack and measure throughput before the full sweeps are submitted.
set -euo pipefail

TAR=$1
COMMIT=$2
PROJ=/projects/rps/gmh4/hockygroup/gmh4/projects/linked-gels/pysnap-paper
SW=/scratch/gmh4/software
PYTHON_PATH=$SW/pysnap_python.sh
ACCOUNT=torch_pr_290_chemistry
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

# ---- the paper's runs ----
setup NC
setup mixture
for g in "50 100" "100 200" "150 400" "200 800"; do
    set -- $g
    dir=emulsion/colloid_D$1_N$2
    mkdir "$dir" && cp -r emulsion/params emulsion/scripts "$dir"/
    geometry "$dir" "$1" "$2"
    setup "$dir"
done

# ---- smoke copies: equilibration 2e4 steps, production 1e5 steps ----
# pySNAP pickles each SPoint's params when the sweep is created, so the short
# run lengths go into a fresh copy before its workflow is defined.
mkdir smoke
tar -xf "$TAR" -C smoke
for d in smoke/NC smoke/mixture smoke/emulsion; do
    sed -i -E 's/("steps"\s*:\s*)[0-9.e+]+/\12e4/' "$d/params/equil/run_details.json"
    sed -i -E 's/("steps"\s*:\s*)[0-9.e+]+/\11e5/' "$d/params/prod/run_details.json"
done
setup smoke/NC
setup smoke/mixture
for g in "50 100" "200 800"; do
    set -- $g
    dir=smoke/emulsion/colloid_D$1_N$2
    mkdir "$dir" && cp -r smoke/emulsion/params smoke/emulsion/scripts "$dir"/
    geometry "$dir" "$1" "$2"
    setup "$dir"
done

echo "=== set up ==="
for d in NC mixture emulsion/colloid_D*_N* smoke/NC smoke/mixture smoke/emulsion/colloid_D*_N*; do
    printf '%-40s equil %s  prod %s\n' "$d" "$(ls $d/equil/spoints | wc -l)" "$(ls $d/prod/spoints | wc -l)"
done
echo "=== production steps as pickled in one SPoint of each (paper 8e7, smoke 1e5) ==="
for d in NC mixture emulsion/colloid_D50_N100 smoke/NC smoke/mixture smoke/emulsion/colloid_D50_N100; do
    sp=$(ls -d $d/prod/spoints/*/ | head -1)
    printf '%-40s %s\n' "$d" "$(python -c "import snap_workflow as w; print(w.load_params('$sp').params['prod']['run_details']['steps'])")"
done
