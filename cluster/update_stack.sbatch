#!/bin/bash
#SBATCH --job-name=pysnap-update
#SBATCH --account=torch_pr_156_chemistry
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/gmh4/software/logs/update_stack_%j.log
#
# Written for NYU's Torch cluster (Slurm + Apptainer). Adapt SW, IMG, the account,
# and the checkouts under $SRC; see README.md in this directory.
# Make a new software overlay from an existing one by reinstalling pySNAP and
# DyBond-v2 into a copy, leaving the original untouched so that the runs made with
# it keep their software. HOOMD-blue and the conda environment are carried over.
# The DyBond-v2 test suite then runs on CPU against the installed plugin; the GPU
# tests run in the smoke job.
#
#   sbatch update_stack.sbatch
set -euo pipefail

SW=/scratch/gmh4/software
IMG=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
BASE=$SW/pysnap.ext3              # overlay the copy starts from
OVERLAY=$SW/pysnap_v2.ext3        # overlay this job writes
SRC=$SW/src/v2                    # pySNAP/ and DyBond-v2/ checkouts, each with COMMIT
VERSIONS=$SW/pysnap_v2.VERSIONS.txt
STATUS=$SW/logs/UPDATE_STACK_STATUS
rm -f "$STATUS"
trap 'echo "failed at line $LINENO (job $SLURM_JOB_ID)" > "$STATUS"' ERR

[ -e "$OVERLAY" ] && { echo "error: $OVERLAY exists; remove it to rebuild" >&2; exit 1; }
for repo in pySNAP DyBond-v2; do
    test -s "$SRC/$repo/COMMIT"
done
cp --sparse=always "$BASE" "$OVERLAY"

# The overlay is writable unless marked :ro.
singularity exec --fakeroot --overlay "$OVERLAY" "$IMG" /bin/bash -s <<INSIDE
set -uo pipefail
source /ext3/env.sh   # conda activation reads unset variables; -e and -u after it
set -euo pipefail
export PIP_NO_CACHE_DIR=1
cd $SRC/pySNAP
pip install --no-deps --force-reinstall \
    ./packages/snap_workflow ./packages/snap_analyze ./packages/snap_simulate
pip install --no-deps --force-reinstall .
# A portable CPU target: the GPU partitions mix CPU generations.
cd $SRC/DyBond-v2
rm -rf build/dybond
cmake -B build/dybond -S . -DCMAKE_CXX_FLAGS=-march=x86-64-v3 -DCMAKE_C_FLAGS=-march=x86-64-v3 \
      -DHOOMD_DIR=/ext3/miniforge3/envs/pysnap/lib/cmake/hoomd
cmake --build build/dybond --parallel 8
cmake --install build/dybond
conda list --explicit > $SW/pysnap_v2.conda_explicit.txt
INSIDE

singularity exec --overlay "$OVERLAY:ro" "$IMG" /bin/bash -s <<INSIDE
set -uo pipefail
source /ext3/env.sh
cd $SRC/DyBond-v2/tests
python -m pytest test_hoomd_plugin.py test_set_temperature.py -q -p no:cacheprovider -o addopts="" 2>&1 | tail -5
rc=\${PIPESTATUS[0]}
echo "dybond tests exit \$rc"
exit \$rc   # a failing suite fails the job and leaves no VERSIONS file
INSIDE

{
    echo "# pysnap_v2.ext3: copy of pysnap.ext3 with pySNAP and DyBond-v2 reinstalled $(date -Iseconds), job $SLURM_JOB_ID"
    echo "container_image $IMG"
    echo "pySNAP    $(cat $SRC/pySNAP/COMMIT)"
    echo "DyBond-v2 $(cat $SRC/DyBond-v2/COMMIT)"
    singularity exec --overlay "$OVERLAY:ro" "$IMG" /bin/bash -c \
        'source /ext3/env.sh; python -c "import hoomd; print(\"HOOMD-blue\", hoomd.version.version)"' \
        2>/dev/null || echo "HOOMD-blue version: recorded by the smoke job"
    echo "conda packages: $SW/pysnap_v2.conda_explicit.txt"
} > "$VERSIONS"
cat "$VERSIONS"
echo "ok (job $SLURM_JOB_ID)" > "$STATUS"
