#!/bin/bash
# Run commands in the pySNAP paper container, pysnap_v2.sif.
#
# The image holds the software of the paper's production runs: HOOMD-blue 5.3.1
# (CUDA 12.8 build), DyBond-v2 b66ab47 and pySNAP 11f2128 with Python 3.13.15, in a
# conda environment under /ext3 that is activated for every command.
#
# Usage, with this script next to pysnap_v2.sif and SHA256SUMS:
#   ./pysnap_container.sh --check            verify the image, print the versions
#   ./pysnap_container.sh python run.py      run a command in the environment
#   ./pysnap_container.sh                    open a shell in the environment
#
# Needs Apptainer or Singularity. When nvidia-smi finds a GPU, the host's NVIDIA
# driver is passed in (--nv) and HOOMD-blue can run on the GPU; otherwise it runs
# on CPU. The current directory and $HOME are visible inside; bind other
# directories with APPTAINER_BIND, e.g. APPTAINER_BIND=/scratch.
# Set PYSNAP_SIF to use an image stored elsewhere.
#
# On a cluster, run it inside a job, e.g. in a Slurm script:
#   ./pysnap_container.sh python run.py
# pySNAP's workflow commands that submit jobs (workflow spoint submit) need the
# scheduler, which is not in the image: run them on the host with pySNAP installed,
# or have each job script call this one.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
sif=${PYSNAP_SIF:-$here/pysnap_v2.sif}

if command -v apptainer > /dev/null; then
    runner=apptainer
elif command -v singularity > /dev/null; then
    runner=singularity
else
    echo "pysnap_container.sh: needs apptainer or singularity on PATH" >&2
    exit 1
fi
[ -f "$sif" ] || { echo "pysnap_container.sh: no image at $sif" >&2; exit 1; }

nv=""
if command -v nvidia-smi > /dev/null && nvidia-smi -L > /dev/null 2>&1; then
    nv=--nv
fi

case "${1:-}" in
    -h|--help)
        sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'
        ;;
    --check)
        if [ -f "$(dirname "$sif")/SHA256SUMS" ]; then
            (cd "$(dirname "$sif")" && sha256sum -c SHA256SUMS)
        else
            echo "no SHA256SUMS next to $sif; checksum not verified"
        fi
        $runner run $nv "$sif" python -c "
import importlib.metadata as md, hoomd, hoomd.dybond, snap_simulate, snap_workflow
print('HOOMD-blue', hoomd.version.version, '(GPU build)' if hoomd.version.gpu_enabled else '(CPU build)')
print('DyBond-v2 ', hoomd.dybond.__file__)
for p in ('numpy', 'gsd', 'snap_simulate', 'snap_workflow', 'snap_analyze'):
    print(f'{p:13s}', md.version(p))
gpus = hoomd.device.GPU.get_available_devices()
if gpus:
    print('GPU:', ', '.join(gpus))
else:
    print('GPU: none usable; runs use the CPU.', '; '.join(hoomd.device.GPU.get_unavailable_device_reasons()))
"
        ;;
    "")
        exec $runner exec $nv "$sif" bash --rcfile /ext3/env.sh -i
        ;;
    *)
        exec $runner run $nv "$sif" "$@"
        ;;
esac
