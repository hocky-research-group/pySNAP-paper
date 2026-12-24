#!/bin/bash
#SBATCH --job-name=mps-packing
#SBATCH --account=torch_pr_156_chemistry
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=/projects/rps/gmh4/hockygroup/gmh4/projects/linked-gels/pysnap-paper_v2/benchmarks/mps_packing/mps_packing_%j.log
#
# Written for NYU's Torch cluster. Measures whether several DyBond runs share one GPU
# better under CUDA MPS than by time slicing: one run alone, then three at once
# without MPS, then three at once with MPS. Each run is the DyBond benchmark system
# at NC's size (about 14000 particles) and NC's sweep period (10), event recorder on.
set -uo pipefail
HERE=/projects/rps/gmh4/hockygroup/gmh4/projects/linked-gels/pysnap-paper_v2/benchmarks
BENCH=$HERE/dybond_cpu_gpu/benchmark_dybond.py
OUT=$HERE/mps_packing
IMG=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
OVERLAY=/scratch/gmh4/software/pysnap_v2.ext3
export BENCH_DEVICE_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | tr ' ' _)
echo "node $(hostname)  gpu $BENCH_DEVICE_NAME  job $SLURM_JOB_ID"

export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_$SLURM_JOB_ID
export CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_$SLURM_JOB_ID
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

cexec() {  # run a command inside the container with the stack
    singularity exec --nv --overlay "${OVERLAY}:ro" "$IMG" /bin/bash -c "source /ext3/env.sh; $*"
}

bench() {  # bench <tag> <i>: one benchmark run, written to its own file
    cexec "python $BENCH --device gpu --sizes 14000 --periods 10 --steps 20000 --warm 2000 \
        --seed $((1211 + $2)) --out $OUT/run_${SLURM_JOB_ID}_$1_$2.dat" > /dev/null 2>&1
}

batch() {  # batch <tag> <n>: n runs at once, wall time reported
    local t0=$(date +%s.%N)
    for i in $(seq 1 "$2"); do bench "$1" "$i" & done
    wait
    echo "$1: $2 concurrent, wall $(echo "$(date +%s.%N) - $t0" | bc) s"
}

batch alone 1
batch timeslice 3

# Start MPS: on the host if the driver ships it there, else from inside the container.
if command -v nvidia-cuda-mps-control > /dev/null; then
    nvidia-cuda-mps-control -d && MPS=host
else
    cexec "nvidia-cuda-mps-control -d" && MPS=container
fi
echo "mps daemon: ${MPS:-none}  ($(ls "$CUDA_MPS_PIPE_DIRECTORY" | tr '\n' ' '))"
batch mps 3
echo "mps server seen: $(grep -c 'New client' "$CUDA_MPS_LOG_DIRECTORY"/control.log 2>/dev/null) client connections"
if [ "${MPS:-}" = host ]; then echo quit | nvidia-cuda-mps-control; else cexec "echo quit | nvidia-cuda-mps-control"; fi

echo "# tag run mode tps"
for f in "$OUT"/run_${SLURM_JOB_ID}_*.dat; do
    tag=$(basename "$f" .dat | cut -d_ -f3-)
    awk -v t="$tag" '$1 == "gpu" { print t, $6, $10 }' "$f"
done
echo "done $SLURM_JOB_ID" > "$OUT/MPS_DONE"
