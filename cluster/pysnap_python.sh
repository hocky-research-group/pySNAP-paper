#!/bin/bash
# Python for pySNAP stage drivers on Torch: runs the interpreter inside the CUDA
# container with the GPU driver passed through and the software overlay mounted
# read-only, so any number of jobs can share one installation. Set as
# python_path in each stage's env.json.
#
# The dispatcher runs inside the container and launches each SPoint through this same
# wrapper, where singularity is neither present nor wanted: inside, just run python.
set -euo pipefail
IMG=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
OVERLAY=/scratch/gmh4/software/pysnap_v2.ext3

if [ -f /ext3/env.sh ]; then
    source /ext3/env.sh
    exec python "$@"
fi

exec singularity exec --nv --overlay "${OVERLAY}:ro" "${IMG}" \
    /bin/bash -c 'source /ext3/env.sh; exec python "$@"' _ "$@"
