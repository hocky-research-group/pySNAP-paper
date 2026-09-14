#!/bin/bash
# One-command experiment configuration for colloidmer.
#
# Sets up ALL geometry-dependent inputs for a colloid of diameter D with N anchors:
#   1. generate_colloid_molecule.py  -> params/molecules/{D}C{N}A.json, {D}C{N}B.json
#   2. configure_geometry.py         -> params/particles.json (centerC diameter = D),
#                                       params/pairs.json     (delta/rcut shifts for D),
#                                       params/box.json       (vol_frac_mols names)
#
# Run this ONCE per experiment, from the experiment root, BEFORE `workflow add sweep`:
#     bash scripts/setup_molecules.sh
#
# To run a DIFFERENT geometry: copy this whole experiment folder to a new directory,
# change DIAMETER / NUM_ANCHORS below, and run this script there.
#
# Runs with plain python3 + numpy on the login node (no container needed).
set -euo pipefail

# ---- experiment geometry (fixed per experiment) ----
DIAMETER=100
NUM_ANCHORS=200
LIGAND_LENGTH=1.0
# -----------------------------------------------------

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PARAMS="$ROOT/params"
OUTDIR="$PARAMS/molecules"

echo "=== Configuring colloidmer geometry: D=${DIAMETER}  N=${NUM_ANCHORS}  ligand=${LIGAND_LENGTH} ==="

mkdir -p "$OUTDIR"
# clear stale molecule files so old geometries are never loaded by gen_mixture
rm -f "$OUTDIR"/*.json

# 1. molecule coordinates (A and B patch variants)
python3 "$HERE/generate_colloid_molecule.py" \
    --diameter "$DIAMETER" \
    --num-anchors "$NUM_ANCHORS" \
    --ligand-length "$LIGAND_LENGTH" \
    --output-dir "$OUTDIR"

# 2. D-dependent params (particles diameter, pair delta/rcut, box molecule names)
python3 "$HERE/configure_geometry.py" \
    --diameter "$DIAMETER" \
    --num-anchors "$NUM_ANCHORS" \
    --params-dir "$PARAMS"

echo
echo "Done. Molecule files in params/molecules:"
ls -1 "$OUTDIR"
echo
echo "Next: workflow init  ->  add variables/stages  ->  add sweep  ->  submit"
echo "(box.json box_length and particle mass are NOT auto-scaled -- review for large D/nc.)"
