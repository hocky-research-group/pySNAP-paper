#!/bin/bash
#SBATCH --job-name=pysnap-packed
#SBATCH --account=torch_pr_156_chemistry
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=47:59:59
#SBATCH --signal=B:INT@300
#SBATCH --comment="gpu_mps=true"
#SBATCH --output=/projects/rps/gmh4/hockygroup/gmh4/projects/linked-gels/pysnap-paper_v2/cluster/logs/packed_%j.log
#
# Written for NYU's Torch cluster. Adapt the paths and the account; see README.md here.
#
# Runs several examples' SPoints at once on one GPU, shared through CUDA MPS.
#   sbatch cluster/run_packed.sbatch <experiment dir> [<experiment dir> ...]
# Each experiment dir (relative to the v2 root, e.g. NC or emulsion/colloid_D50_N100)
# runs its equilibration SPoints, then places the droplets if the example has
# scripts/place_droplets.py, then its production SPoints. Every SPoint of a stage starts
# at once through the experiment's own runner (.workflow/spoint.sh), and every experiment
# runs at the same time as the others. SPoints already complete are skipped, so the same
# command resumes a job that stopped. Each experiment's output goes to
# <experiment dir>/packed_<job>.log; each SPoint's to its own spoint.log.
set -uo pipefail
V2=/projects/rps/gmh4/hockygroup/gmh4/projects/linked-gels/pysnap-paper_v2
IMG=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
OVERLAY=/scratch/gmh4/software/pysnap_v2.ext3
PY=/scratch/gmh4/software/pysnap_v2_python.sh
[ $# -ge 1 ] || { echo "usage: sbatch run_packed.sbatch <experiment dir> ..." >&2; exit 2; }
for exp in "$@"; do
    [ -x "$V2/$exp/.workflow/spoint.sh" ] || [ -f "$V2/$exp/.workflow/spoint.sh" ] ||
        { echo "error: $V2/$exp is not a workflow" >&2; exit 2; }
done
echo "node $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader)  job $SLURM_JOB_ID"
echo "experiments: $*"
cat "$V2/SOFTWARE_VERSIONS.txt" "$V2/EXAMPLES_VERSION.txt"

# MPS lets the processes share the GPU's compute units instead of taking turns. Without
# it, three NC-sized DyBond runs on one A100 each ran at 0.13 of their speed alone; with
# it, at 0.92 (benchmarks/mps_packing). So the job refuses to pack without MPS.
# Torch enables MPS for a job through --comment="gpu_mps=true". When a control daemon is
# then already running on the node, the job uses it as provided. Otherwise the job
# starts its own, on the host if the driver provides it there, else from inside the
# container, with directories the container sees because Apptainer binds /tmp.
echo "MPS environment: pipe=${CUDA_MPS_PIPE_DIRECTORY:-unset} log=${CUDA_MPS_LOG_DIRECTORY:-unset}"
echo "MPS processes on the node: $(pgrep -a -f nvidia-cuda-mps | tr '\n' ';')"
OWN_MPS=no
if pgrep -f nvidia-cuda-mps-control > /dev/null; then
    echo "MPS: using the daemon already running on the node"
else
    export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_$SLURM_JOB_ID
    export CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_$SLURM_JOB_ID
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    if command -v nvidia-cuda-mps-control > /dev/null; then
        nvidia-cuda-mps-control -d
    else
        singularity exec --nv "$IMG" nvidia-cuda-mps-control -d
    fi || { echo "error: MPS daemon did not start; packed runs would time-slice the GPU" \
               "at a fraction of one run's speed each" >&2; exit 1; }
    OWN_MPS=yes
    echo "MPS: started this job's own daemon"
fi

# One thread pool per concurrent process would oversubscribe the allocation.
export OMP_NUM_THREADS=2

pipeline() {  # pipeline <experiment dir>: equilibration, placement, production
    cd "$V2/$1" || return 1
    echo "== $(date -Is) equilibration"
    bash .workflow/spoint.sh equil/spoints/* || { echo "equilibration failed"; return 1; }
    if [ -f scripts/place_droplets.py ]; then
        echo "== $(date -Is) droplet placement"
        "$PY" scripts/place_droplets.py || { echo "placement failed"; return 1; }
    fi
    echo "== $(date -Is) production"
    bash .workflow/spoint.sh prod/spoints/* || { echo "production failed"; return 1; }
    echo "== $(date -Is) done"
}

# Slurm sends INT 300 s before the time limit. Each runner (.workflow/spoint.sh) of
# this job's session passes it on to its SPoints, whose manager stops them cleanly.
trap 'trap "" INT TERM; echo "$(date -Is) stopping on signal"
      pkill -INT -s 0 -f "[.]workflow/spoint[.]sh"; wait' INT TERM

pids=()
for exp in "$@"; do
    pipeline "$exp" > "$V2/$exp/packed_$SLURM_JOB_ID.log" 2>&1 &
    pids+=($!)
done
# Processes served through MPS show in nvidia-smi as type M+C; plain C means the runs
# are time slicing the GPU.
( sleep 300; echo "$(date -Is) GPU processes:"; nvidia-smi ) &
status=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}"; rc=$?
    echo "$(date -Is) ${@:$((i + 1)):1}: exit $rc"
    [ $rc -eq 0 ] || status=$rc
done

if [ "$OWN_MPS" = yes ]; then
    if command -v nvidia-cuda-mps-control > /dev/null; then
        echo quit | nvidia-cuda-mps-control
    else
        singularity exec --nv "$IMG" /bin/bash -c "echo quit | nvidia-cuda-mps-control"
    fi
fi
echo "status of every SPoint:"
for exp in "$@"; do
    for sp in "$V2/$exp"/{equil,prod}/spoints/*; do
        echo "  $exp/${sp#$V2/$exp/}: $(cat "$sp/.spoint_info/status" 2>/dev/null)"
    done
done
exit $status
