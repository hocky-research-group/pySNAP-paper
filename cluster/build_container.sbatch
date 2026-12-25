#!/bin/bash
#SBATCH --job-name=pysnap-container
#SBATCH --account=torch_pr_156_chemistry
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/gmh4/software/logs/build_container_%j.log
#
# Written for NYU's Torch cluster. Builds one self-contained Apptainer image of the
# software the paper's production runs used, and checks that it reproduces them.
#   sbatch build_container.sbatch                  # build, then verify
#   sbatch build_container.sbatch --verify-only    # verify an image built before
# The production runs used NYU's image of nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04
# with an ext3 overlay holding Miniforge and the pysnap environment under /ext3. The
# image built here is that base image with the overlay's /ext3 copied in, compressed
# into one SIF file. The copy enters the image as a tar file unpacked by %setup on the
# host, because %files dereferences symlinks (the environment holds an absolute symlink
# into /ext3 that resolves only inside the container), and %post runs in the container
# with the site's bind mounts, which the base image has no mount points for. Four
# production SPoints of the smoke tree then run 20000 steps on CPU from their initial
# configurations, once with the base image and overlay and once
# with the new image; identical fingerprints mean bit-identical runs.
set -euo pipefail
IMG=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
OVERLAY=/scratch/gmh4/software/pysnap_v2.ext3
V2=/projects/rps/gmh4/hockygroup/gmh4/projects/linked-gels/pysnap-paper_v2
OUT=/projects/work/hockygroup/gmh4/projects/linked-gels/pysnap-paper_v2/container
HARNESS=$V2/cluster/compare_dybond_builds.py
SIF=$OUT/pysnap_v2.sif
STATUS=$OUT/BUILD_STATUS
MODE=${1:-build}

mkdir -p "$OUT"
cd "$OUT"
echo "started $(date -Is) on $(hostname), job $SLURM_JOB_ID" > "$STATUS"
trap 'rc=$?; echo "finished $(date -Is) exit=$rc" >> "$STATUS"' EXIT
if [ "$MODE" = --verify-only ]; then
echo "### verify-only: checksum of the existing image"
sha256sum -c SHA256SUMS
apptainer inspect "$SIF"
else
[ -e "$SIF" ] && { echo "refusing to overwrite $SIF"; exit 1; }

echo "### overlay contents outside /ext3 (upper layer)"
debugfs -c -R "ls -p /upper" "$OVERLAY" 2>/dev/null | tee overlay_upper.txt || true

echo "### copy /ext3 out of the overlay"
# The overlay's upper layer marks recreated directories with overlayfs opaque markers
# (.wh..wh..opq), which are unreadable metadata, not files of the environment. The base
# image has no /ext3, so nothing lies beneath them and they are skipped.
rm -rf ext3 && mkdir ext3
singularity exec -B "$OUT" --overlay "$OVERLAY:ro" "$IMG" /bin/bash -c \
    "set -o pipefail; tar -C /ext3 --exclude='.wh..wh..opq' -cf - . | tar -C '$OUT/ext3' -xf -"
n_src=$(singularity exec --overlay "$OVERLAY:ro" "$IMG" find /ext3 -not -name '.wh..wh..opq' | wc -l)
n_dst=$(find ext3 | wc -l)
echo "entries: overlay $n_src, copy $n_dst"
[ "$n_src" -eq "$n_dst" ] || { echo "copy is incomplete"; exit 1; }
du -sh ext3
rm -f ext3.tar
tar -C "$OUT" -cf ext3.tar ext3
ls -lh ext3.tar

echo "### definition"
cat > pysnap_v2.def <<DEF
Bootstrap: localimage
From: $IMG

%setup
    tar -C "\${APPTAINER_ROOTFS}" --no-same-owner -xf $OUT/ext3.tar

%labels
    org.opencontainers.image.title pySNAP and DyBond-v2 production stack
    base nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04
    pySNAP 11f2128f54a15a37b816410d09f63eb09c3809ff
    DyBond-v2 b66ab471832c12bf1847a66c89e3a9610fb5bb2d
    HOOMD-blue 5.3.1 (conda-forge, CUDA 12.8)
    Python 3.13.15

%runscript
    exec /bin/bash -c 'source /ext3/env.sh && exec "\$@"' bash "\$@"

%help
    The software of the production runs of "Simulation and Network Assembly
    Pipelines for Dynamically Bonded Soft Materials" (arXiv:2609.21204).
    The conda environment lives in /ext3; activate it with source /ext3/env.sh.
    Run a command in it:  apptainer run --nv pysnap_v2.sif python script.py
DEF
cat pysnap_v2.def

echo "### build"
export APPTAINER_TMPDIR=$OUT/tmp
mkdir -p "$APPTAINER_TMPDIR"
apptainer build --fakeroot "$SIF" pysnap_v2.def
ls -lh "$SIF"
sha256sum "$(basename "$SIF")" | tee SHA256SUMS
apptainer inspect "$SIF"
n_sif=$(apptainer exec "$SIF" find /ext3 | wc -l)
echo "entries: overlay $n_src, image $n_sif"
[ "$n_src" -eq "$n_sif" ] || { echo "image /ext3 differs in entry count"; exit 1; }
echo "_conda -> $(apptainer exec "$SIF" readlink /ext3/miniforge3/_conda)"
fi

echo "### versions inside the new image"
apptainer run "$SIF" python -c "import importlib.metadata, hoomd, hoomd.dybond, gsd, numpy, snap_simulate, snap_workflow; print('hoomd', hoomd.version.version, 'gpu', hoomd.version.gpu_enabled); print('dybond', hoomd.dybond.__file__); print('numpy', numpy.__version__, 'gsd', importlib.metadata.version('gsd'))"

echo "### CPU runs: base image with overlay vs new image"
CASES="NC|prod/spoints/epsilon_8.0_kon_50.0_rep_0|cast
mixture|prod/spoints/epsilon_10.0_eta_0.05_nc_2000|cast
emulsion/colloid_D50_N100|prod/spoints/epsilon_15.0_eta_0.08_nc_1|
emulsion_rigid_core/long_D50_N100_n25|prod/spoints/epsilon_15.0_eta_0.08_nc_1|"
WORK=$OUT/verify_$SLURM_JOB_ID
set +e
while IFS='|' read -r exp sp cast; do
    src=$V2/smoke/$exp/$sp
    eq=$(readlink "$src/equil")
    for variant in overlay sif; do
        dest=$WORK/$variant/$exp/$sp
        mkdir -p "$dest" "$WORK/$variant/$exp/equil/spoints"
        ln -sfn "$V2/smoke/$exp/equil/spoints/$(basename "$eq")" \
            "$WORK/$variant/$exp/equil/spoints/$(basename "$eq")"
        for f in params.pkl seed.txt init_placed.gsd; do
            [ -e "$src/$f" ] && cp "$src/$f" "$dest/"
        done
        ln -sfn "$eq" "$dest/equil"
        cmd="cd $dest && python $HARNESS --device cpu --steps 20000 --chunk 500 --out fingerprints.json ${cast:+--cast-num-molecules}"
        if [ $variant = overlay ]; then
            singularity exec --overlay "$OVERLAY:ro" "$IMG" /bin/bash -c "source /ext3/env.sh; $cmd" > "$dest/run.log" 2>&1
        else
            apptainer exec "$SIF" /bin/bash -c "source /ext3/env.sh; $cmd" > "$dest/run.log" 2>&1
        fi
        echo "$exp $variant rc=$? $(tail -1 "$dest/run.log")"
    done
done <<< "$CASES"
set -e

echo "### comparison"
apptainer run "$SIF" python - "$WORK" <<'PY' | tee "$OUT/verify_summary.txt"
import glob, json, os, sys
work = sys.argv[1]
bad = 0
for fa_path in sorted(glob.glob(os.path.join(work, "overlay", "**", "fingerprints.json"), recursive=True)):
    fb_path = fa_path.replace(os.sep + "overlay" + os.sep, os.sep + "sif" + os.sep, 1)
    case = os.path.relpath(fa_path, os.path.join(work, "overlay"))
    if not os.path.exists(fb_path):
        print(f"{case}: MISSING in sif"); bad += 1; continue
    fa, fb = json.load(open(fa_path))["frames"], json.load(open(fb_path))["frames"]
    same = fa == fb
    bad += not same
    print(f"{case}: {'IDENTICAL' if same else 'DIFFER'}  [{len(fa)} frames, steps {fa[0]['step']}..{fa[-1]['step']}, dynamic bonds {fa[0]['n_bonds']}..{fa[-1]['n_bonds']}]")
n = len(glob.glob(os.path.join(work, "overlay", "**", "fingerprints.json"), recursive=True))
print(f"{n} cases, {bad} not identical")
sys.exit(1 if bad or n != 4 else 0)
PY
