#!/bin/bash
# One-command experiment configuration for the rigid-core droplets.
#
# Sets up ALL geometry-dependent inputs for droplets of diameter D carrying P binders
# tethered to n core beads:
#   1. generate_rigid_core_molecule.py -> params/molecules/{D}C{P}p{n}c{A,B}.json
#   2. configure_geometry.py           -> particles.json (centerC diameter and mass),
#                                         pairs.json (delta/rcut), bonds.json (tether),
#                                         integrator.json (drag), box.json (names, size)
#
# Run this ONCE per experiment, from the experiment root, BEFORE setup_workflow.py:
#     bash scripts/setup_molecules.sh
#
# For a DIFFERENT geometry: copy this folder, change the settings below, and run it there.
#
# Runs with plain python3 + numpy on the login node (no container needed).
set -euo pipefail

# ---- experiment geometry (fixed per experiment) ----
DIAMETER=100
NUM_PATCHES=800
NUM_CORES=200         # must divide NUM_PATCHES; fastest measured, see README.md
LIGAND_LENGTH=1.0
# -----------------------------------------------------

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PARAMS="$ROOT/params"
OUTDIR="$PARAMS/molecules"

echo "=== Configuring rigid-core droplets: D=${DIAMETER} P=${NUM_PATCHES} n=${NUM_CORES} ==="

mkdir -p "$OUTDIR"
# clear stale molecule files so an old geometry is never loaded by gen_mixture
rm -f "$OUTDIR"/*.json

python3 "$HERE/generate_rigid_core_molecule.py" \
    --diameter "$DIAMETER" \
    --num-patches "$NUM_PATCHES" \
    --num-cores "$NUM_CORES" \
    --ligand-length "$LIGAND_LENGTH" \
    --output-dir "$OUTDIR"

python3 "$HERE/configure_geometry.py" \
    --diameter "$DIAMETER" \
    --num-patches "$NUM_PATCHES" \
    --num-cores "$NUM_CORES" \
    --ligand-length "$LIGAND_LENGTH" \
    --params-dir "$PARAMS"

echo
echo "Done. Molecule files in params/molecules:"
ls -1 "$OUTDIR"
