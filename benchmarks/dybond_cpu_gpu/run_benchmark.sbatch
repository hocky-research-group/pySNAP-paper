#!/bin/bash
#SBATCH --job-name=dybond-bench
#SBATCH --account=torch_pr_156_chemistry
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/projects/rps/gmh4/hockygroup/gmh4/projects/linked-gels/pysnap-paper_v2/benchmarks/dybond_cpu_gpu/bench_%j.log
#
# Written for NYU's Torch cluster. Submit from this directory, once per device:
#   sbatch --export=ALL,DEVICE=cpu run_benchmark.sbatch
#   sbatch --export=ALL,DEVICE=gpu --gres=gpu:1 run_benchmark.sbatch
# HOOMD-blue's CPU path is one thread per MPI rank; the CPU runs use one rank.
set -euo pipefail
HERE=/projects/rps/gmh4/hockygroup/gmh4/projects/linked-gels/pysnap-paper_v2/benchmarks/dybond_cpu_gpu
PY=/scratch/gmh4/software/pysnap_v2_python.sh
cd "$HERE"
if [ "$DEVICE" = gpu ]; then
    export BENCH_DEVICE_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' _)
    SIZES="1000 8000 64000 216000 512000"
else
    export BENCH_DEVICE_NAME=$(lscpu | sed -n 's/^Model name: *//p' | tr ' ' _)
    SIZES="1000 8000 64000 216000"
fi
echo "node $(hostname) device $BENCH_DEVICE_NAME"
cat /scratch/gmh4/software/pysnap_v2.VERSIONS.txt
"$PY" benchmark_dybond.py --device "$DEVICE" --sizes $SIZES --periods 1 10 100 \
    --event-module-dir "$HERE/../../NC/prod" \
    --out "dybond_cost_${DEVICE}_${SLURM_JOB_ID}.dat"
