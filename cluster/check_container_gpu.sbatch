#!/bin/bash
#SBATCH --job-name=pysnap-container-gpu
#SBATCH --account=torch_pr_156_chemistry
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/gmh4/software/logs/check_container_gpu_%j.log
#
# Written for NYU's Torch cluster. Checks that the image from build_container.sbatch
# runs on a GPU: HOOMD-blue finds the device, and the NC production setup (k_on = 50)
# runs 20000 steps there with dynamic bonding. GPU runs are not bit-reproducible, so
# this checks that the run completes and bonds form, not that it matches.
#   sbatch --dependency=afterok:<build job> check_container_gpu.sbatch
set -euo pipefail
V2=/projects/rps/gmh4/hockygroup/gmh4/projects/linked-gels/pysnap-paper_v2
OUT=/projects/work/hockygroup/gmh4/projects/linked-gels/pysnap-paper_v2/container
SIF=$OUT/pysnap_v2.sif
STATUS=$OUT/GPU_CHECK_STATUS
echo "started $(date -Is) on $(hostname), job $SLURM_JOB_ID" > "$STATUS"
trap 'rc=$?; echo "finished $(date -Is) exit=$rc" >> "$STATUS"' EXIT
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

apptainer run --nv "$SIF" python -c "import hoomd; d = hoomd.device.GPU(); print('GPU device:', getattr(d, 'devices', d))"

sp=prod/spoints/epsilon_8.0_kon_50.0_rep_0
src=$V2/smoke/NC/$sp
eq=$(readlink "$src/equil")
dest=$OUT/gpu_check_$SLURM_JOB_ID/NC/$sp
mkdir -p "$dest" "$OUT/gpu_check_$SLURM_JOB_ID/NC/equil/spoints"
ln -sfn "$V2/smoke/NC/equil/spoints/$(basename "$eq")" \
    "$OUT/gpu_check_$SLURM_JOB_ID/NC/equil/spoints/$(basename "$eq")"
for f in params.pkl seed.txt init_placed.gsd; do
    [ -e "$src/$f" ] && cp "$src/$f" "$dest/"
done
ln -sfn "$eq" "$dest/equil"
apptainer exec --nv "$SIF" /bin/bash -c "source /ext3/env.sh; cd $dest && python $V2/cluster/compare_dybond_builds.py --device gpu --steps 20000 --chunk 500 --out fingerprints.json --cast-num-molecules"
apptainer run "$SIF" python -c "
import json; f = json.load(open('$dest/fingerprints.json'))['frames']
print(f'{len(f)} frames, steps {f[0][\"step\"]}..{f[-1][\"step\"]}, dynamic bonds {f[0][\"n_bonds\"]}..{f[-1][\"n_bonds\"]}')
assert f[-1]['step'] > f[0]['step'] and f[-1]['n_bonds'] > 0
" | tee "$OUT/gpu_check_summary.txt"
