"""
Shared molecule / particle mapping utilities for tPNC5 GSD analysis.
"""

import sys
from pathlib import Path

import numpy as np

ANALYZE_DIR = Path(__file__).resolve().parent
if str(ANALYZE_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYZE_DIR))

from batch_config import NC_BEADS, TPEG_BEADS

RXNAB_TYPE_NAME = "RXNAB"
RXNAB_TYPEID_FALLBACK = 2


def nt_from_nc(nc: int) -> int:
    """Number of tPEG molecules for a given NC count."""
    return int(3000 - 6 * nc / 4)


def expected_particle_count(nc: int) -> int:
    """Total particle count: NC first, then tPEG."""
    return nc * NC_BEADS + nt_from_nc(nc) * TPEG_BEADS


def particle_to_molecule_idx(particle_idx: int, Nt: int, Nc: int) -> int:
    """
    Map GSD particle index to molecule index.
    NC particles first (Nc*7 beads), then tPEG (Nt*25 beads).
    Molecule indices: 0..Nt-1 = tPEG, Nt..Nt+Nc-1 = NC.
    """
    if particle_idx < Nc * NC_BEADS:
        return Nt + particle_idx // NC_BEADS
    return (particle_idx - Nc * NC_BEADS) // TPEG_BEADS


def get_molecular_identity(particle_idx: int, nc: int) -> str:
    """Return 'NC' or 'tPEG' from particle index."""
    if particle_idx < nc * NC_BEADS:
        return "NC"
    return "tPEG"


def get_rxnab_typeid(snap) -> int:
    """Resolve RXNAB bond type index from snapshot bond types."""
    if hasattr(snap.bonds, "types") and snap.bonds.types is not None:
        types = list(snap.bonds.types)
        if RXNAB_TYPE_NAME in types:
            return types.index(RXNAB_TYPE_NAME)
    return RXNAB_TYPEID_FALLBACK


def count_dynamic_bonds(snap) -> int:
    """Count total RXNAB (dynamic) bonds in a frame."""
    if not (hasattr(snap, "bonds") and snap.bonds.N > 0):
        return 0
    rxnab_idx = get_rxnab_typeid(snap)
    return int(np.sum(snap.bonds.typeid == rxnab_idx))


def _count_bond_types_by_locality(snap, nc: int, intramolecular: bool):
    """
    Count dynamic bonds by category, restricted to intramolecular (both particles
    in the same molecule) or intermolecular (distinct molecules) bonds.

    Vectorized. Returns (ndyn_total, ndyn_tpeg_tpeg, ndyn_tpeg_nc, ndyn_nc_nc).
    """
    if not (hasattr(snap, "bonds") and snap.bonds.N > 0):
        return 0, 0, 0, 0

    rxnab_idx = get_rxnab_typeid(snap)
    groups = np.asarray(snap.bonds.group)
    typeids = np.asarray(snap.bonds.typeid)
    dyn = groups[typeids == rxnab_idx]
    if dyn.shape[0] == 0:
        return 0, 0, 0, 0

    Nt = nt_from_nc(nc)
    Nc = nc
    p1 = dyn[:, 0].astype(np.int64)
    p2 = dyn[:, 1].astype(np.int64)

    boundary = Nc * NC_BEADS  # NC particles occupy indices [0, boundary)
    is_nc1 = p1 < boundary
    is_nc2 = p2 < boundary

    mol1 = np.where(is_nc1, Nt + p1 // NC_BEADS, (p1 - boundary) // TPEG_BEADS)
    mol2 = np.where(is_nc2, Nt + p2 // NC_BEADS, (p2 - boundary) // TPEG_BEADS)

    same = mol1 == mol2
    keep = same if intramolecular else ~same
    tt = int(np.sum(keep & ~is_nc1 & ~is_nc2))
    nn = int(np.sum(keep & is_nc1 & is_nc2))
    tn = int(np.sum(keep & (is_nc1 != is_nc2)))
    return tt + tn + nn, tt, tn, nn


def count_intermolecular_bond_types(snap, nc: int):
    """
    Count INTERMOLECULAR dynamic bonds by category: total, tPEG-tPEG, tPEG-NC, NC-NC.

    Unlike count_dynamic_bond_types, bonds whose two particles belong to the same
    molecule (intramolecular "self-bonds") are excluded, matching the connectivity
    network definition (build_network_from_frame only adds edges for mol1 != mol2).
    With this convention the endpoint-summed per-molecule bond counts equal the
    mean molecular degree <Z> (an NC-NC bond adds one bond to each of its two NCs).

    Returns (ndyn_total, ndyn_tpeg_tpeg, ndyn_tpeg_nc, ndyn_nc_nc).
    """
    return _count_bond_types_by_locality(snap, nc, intramolecular=False)


def count_intramolecular_bond_types(snap, nc: int):
    """
    Count INTRAMOLECULAR dynamic bonds (both particles in the same molecule) by
    category: total, tPEG-tPEG, tPEG-NC, NC-NC.

    In this model a tPEG-NC bond is intermolecular by definition, so the tPEG-NC
    and NC-NC intramolecular counts are always zero and the total is entirely
    tPEG-tPEG "self-bonds". Provided for completeness and symmetry.

    Returns (ndyn_total, ndyn_tpeg_tpeg, ndyn_tpeg_nc, ndyn_nc_nc).
    """
    return _count_bond_types_by_locality(snap, nc, intramolecular=True)


def count_dynamic_bond_types(snap, nc: int):
    """
    Count dynamic bonds by category: total, tPEG-tPEG, tPEG-NC, NC-NC.

    Counts every RXNAB bond, including intramolecular self-bonds. For per-molecule
    bond counts that match the connectivity degree <Z>, use
    count_intermolecular_bond_types instead.

    Returns (ndyn_total, ndyn_tpeg_tpeg, ndyn_tpeg_nc, ndyn_nc_nc).
    """
    if not (hasattr(snap, "bonds") and snap.bonds.N > 0):
        return 0, 0, 0, 0

    rxnab_idx = get_rxnab_typeid(snap)
    bond_groups = snap.bonds.group
    bond_typeids = snap.bonds.typeid
    dynamic_indices = np.where(bond_typeids == rxnab_idx)[0]

    ndyn_total = 0
    ndyn_tpeg_tpeg = 0
    ndyn_tpeg_nc = 0
    ndyn_nc_nc = 0

    for bond_idx in dynamic_indices:
        m1 = get_molecular_identity(bond_groups[bond_idx][0], nc)
        m2 = get_molecular_identity(bond_groups[bond_idx][1], nc)
        ndyn_total += 1
        if m1 == "tPEG" and m2 == "tPEG":
            ndyn_tpeg_tpeg += 1
        elif m1 == "NC" and m2 == "NC":
            ndyn_nc_nc += 1
        else:
            ndyn_tpeg_nc += 1

    return ndyn_total, ndyn_tpeg_tpeg, ndyn_tpeg_nc, ndyn_nc_nc
