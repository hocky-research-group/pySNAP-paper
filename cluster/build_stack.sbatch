#!/bin/bash
#SBATCH --job-name=pysnap-build
#SBATCH --account=torch_pr_290_chemistry
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/gmh4/software/logs/build_%j.log
#
# Written for NYU's Torch cluster (Slurm + Apptainer). Adapt SW, IMG, the account,
# and the checkouts under $SW/src; see README.md in this directory.
# Build the simulation stack for the pySNAP paper examples into a writable
# overlay: Miniforge, a GPU build of HOOMD-blue 5.3.1 for CUDA 12.8, DyBond-v2,
# and pySNAP. No GPU is needed to compile. Afterwards the overlay is mounted
# read-only by every job through pysnap_python.sh.
set -euo pipefail

SW=/scratch/gmh4/software
IMG=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
OVERLAY=$SW/pysnap.ext3
# Status file for unattended runs: "ok" on success, the failing line otherwise.
STATUS=$SW/logs/BUILD_STATUS
rm -f "$STATUS"
trap 'echo "failed at line $LINENO (job $SLURM_JOB_ID)" > "$STATUS"' ERR

singularity exec --fakeroot --overlay "$OVERLAY:rw" "$IMG" /bin/bash -s <<'INSIDE'
set -euo pipefail
SW=/scratch/gmh4/software
export PIP_NO_CACHE_DIR=1
# The build node has no NVIDIA driver, so conda cannot detect CUDA by itself;
# declare the version the container provides so the GPU build of HOOMD-blue solves.
export CONDA_OVERRIDE_CUDA=12.8

# Start from an empty overlay so a partial earlier install cannot leak in.
rm -rf /ext3/miniforge3 /ext3/env.sh
bash $SW/Miniforge3-Linux-x86_64.sh -b -p /ext3/miniforge3
cat > /ext3/env.sh <<'ENV'
#!/bin/bash
unset -f which
# conda's cuda-nvcc activation hook reads unset variables, so nounset stays off here.
set +u
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate /ext3/miniforge3/envs/pysnap
ENV
/ext3/miniforge3/bin/conda config --system --set channel_priority strict  # not ~/.condarc

# Miniforge's base environment is Python 3.14; the CUDA 12.8 builds of HOOMD-blue 5.3.1
# stop at Python 3.13, so the stack goes in its own environment that env.sh activates.
/ext3/miniforge3/bin/mamba create -y -p /ext3/miniforge3/envs/pysnap -c conda-forge \
    python=3.13 "hoomd=5.3.1=*gpu*" "cuda-version=12.8" cuda-toolkit \
    "cmake>=3.9" eigen pybind11 numpy scipy matplotlib gsd networkx pytest pyyaml git
source /ext3/env.sh
set -u  # env.sh leaves nounset off for conda; restore it for the build
python -c "import hoomd.version" 2>/dev/null && echo "hoomd imports here" || \
    echo "note: hoomd does not import on this CPU node (no driver); the smoke job checks it"

# DyBond-v2's install.sh compiles with -march=native, which ties the plugin to the
# build node's CPU; the GPU partitions mix CPU generations, so the same three CMake
# steps run here with a portable x86-64-v3 (AVX2) target instead.
HOOMD_CMAKE_DIR=/ext3/miniforge3/envs/pysnap/lib/cmake/hoomd
test -d "$HOOMD_CMAKE_DIR"
cd $SW/src/DyBond-v2
rm -rf build/dybond
cmake -B build/dybond -S . -DCMAKE_CXX_FLAGS=-march=x86-64-v3 -DCMAKE_C_FLAGS=-march=x86-64-v3 \
      -DHOOMD_DIR="$HOOMD_CMAKE_DIR"
cmake --build build/dybond --parallel 8
cmake --install build/dybond

cd $SW/src/pySNAP
# The root project pins its three packages by path, so pip cannot resolve all four in
# one command; install the packages, then the root against what is already there.
pip install ./packages/snap_workflow ./packages/snap_analyze ./packages/snap_simulate
pip install --no-deps .

# This node has no GPU, so importing the GPU build of HOOMD can fail here for lack
# of a driver. The hard checks are that the plugin was built and that the
# pure-Python stack imports; the smoke job imports everything on a GPU node
# before it runs anything.
ls /ext3/miniforge3/envs/pysnap/lib/python3.13/site-packages/hoomd/dybond/_dybond*.so
python - <<'PY'
import gsd, numpy, scipy, networkx
import snap_workflow, snap_simulate, pySNAP
print("gsd", gsd.version.version, "numpy", numpy.__version__, "scipy", scipy.__version__)
print("PYTHON STACK OK")
PY
python - <<'PY' || echo "note: full-stack import deferred to the smoke job"
import hoomd
from hoomd.dybond import DyBond, DyBondUpdater
print("HOOMD-blue", hoomd.version.version, "gpu_enabled", hoomd.version.gpu_enabled)
print("FULL STACK OK")
PY
conda list --explicit > $SW/conda_explicit.txt
mamba clean -afy > /dev/null
INSIDE

{
    echo "# Software stack for the pySNAP paper examples, built $(date -Iseconds) by job $SLURM_JOB_ID"
    echo "container_image $IMG"
    echo "pySNAP    $(git -C $SW/src/pySNAP rev-parse HEAD)"
    echo "DyBond-v2 $(git -C $SW/src/DyBond-v2 rev-parse HEAD)"
    "$SW/pysnap_python.sh" -c "import hoomd; print('HOOMD-blue', hoomd.version.version)" \
        2>/dev/null || echo "HOOMD-blue version: recorded by the smoke job"
    echo "conda packages: $SW/conda_explicit.txt"
} > $SW/VERSIONS.txt
cat $SW/VERSIONS.txt
echo "ok (job $SLURM_JOB_ID)" > "$STATUS"
