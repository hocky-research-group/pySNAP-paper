"""
Connectivity analysis for tPNC5: network build and degree distributions only.

Particle structure: first Nc*7 = NCs (mol index Nt..Nt+Nc-1), then Nt*25 = tPEGs (0..Nt-1).
Dynamic bonds are RXNAB (typeid resolved by name, fallback index 2).
"""

import sys
from pathlib import Path

import gsd.hoomd
import networkx as nx
import numpy as np

CONN_DIR = Path(__file__).resolve().parent
ANALYZE_DIR = CONN_DIR.parent
sys.path.insert(0, str(ANALYZE_DIR))

from molecule_utils import get_rxnab_typeid, particle_to_molecule_idx


def build_network_from_frame(snap, Nt, Nc, verbose=False):
    """Build MultiGraph from frame: molecules as nodes, dynamic bonds as edges."""
    G = nx.MultiGraph()
    G.add_nodes_from(range(Nt + Nc))
    bond_counts = {}

    if not (hasattr(snap, "bonds") and snap.bonds.N > 0):
        return G, bond_counts

    rxnab_idx = get_rxnab_typeid(snap)
    bond_groups = snap.bonds.group
    bond_typeids = snap.bonds.typeid
    dynamic_indices = np.where(bond_typeids == rxnab_idx)[0]

    for bond_idx in dynamic_indices:
        mol1 = particle_to_molecule_idx(bond_groups[bond_idx][0], Nt, Nc)
        mol2 = particle_to_molecule_idx(bond_groups[bond_idx][1], Nt, Nc)
        if mol1 != mol2:
            G.add_edge(mol1, mol2)
            pair = tuple(sorted([mol1, mol2]))
            bond_counts[pair] = bond_counts.get(pair, 0) + 1

    if verbose and dynamic_indices.size > 0:
        print(f"  Dynamic bonds: {len(dynamic_indices)}, unique pairs: {len(bond_counts)}")
    return G, bond_counts


def get_degree_distributions(G, Nt):
    """Degree distributions for tPEG and NC molecules."""
    degrees = dict(G.degree())
    tpeg_degrees = np.array([degrees[i] for i in range(Nt)])
    nc_degrees = np.array([degrees[i] for i in range(Nt, len(degrees))])

    if tpeg_degrees.size > 0:
        u, c = np.unique(tpeg_degrees, return_counts=True)
        tpeg_hist = (u, c, c / Nt)
    else:
        tpeg_hist = (np.array([]), np.array([]), np.array([]))

    if nc_degrees.size > 0:
        u, c = np.unique(nc_degrees, return_counts=True)
        nc_hist = (u, c, c / nc_degrees.size)
    else:
        nc_hist = (np.array([]), np.array([]), np.array([]))

    return {
        "tpeg_degrees": tpeg_degrees,
        "nc_degrees": nc_degrees,
        "tpeg_degree_hist": tpeg_hist,
        "nc_degree_hist": nc_hist,
    }


def count_multibond_by_type(bond_counts, Nt):
    """
    Count pairs with exactly k bonds, by pair type.
    bond_counts keys are (mol_i, mol_j) with i < j.
    """
    by_type = {"tpeg_tpeg": {}, "tpeg_nc": {}, "nc_nc": {}}
    for (i, j), k in bond_counts.items():
        if i < Nt and j < Nt:
            key = "tpeg_tpeg"
        elif i < Nt and j >= Nt:
            key = "tpeg_nc"
        else:
            key = "nc_nc"
        by_type[key][k] = by_type[key].get(k, 0) + 1

    all_k = sorted(set().union(*[set(d.keys()) for d in by_type.values()]))
    if not all_k:
        return (
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
        )

    k_list = np.array(all_k, dtype=np.int64)
    counts_tpeg_tpeg = np.array(
        [by_type["tpeg_tpeg"].get(k, 0) for k in all_k], dtype=np.int64
    )
    counts_tpeg_nc = np.array(
        [by_type["tpeg_nc"].get(k, 0) for k in all_k], dtype=np.int64
    )
    counts_nc_nc = np.array([by_type["nc_nc"].get(k, 0) for k in all_k], dtype=np.int64)
    return k_list, counts_tpeg_tpeg, counts_tpeg_nc, counts_nc_nc


def _aggregate_hist_stats(frame_norms, all_degrees):
    """Compute mean/std of normalized histogram frequencies across frames."""
    if len(all_degrees) == 0:
        return np.array([]), np.array([]), np.array([])

    degrees = np.array(sorted(all_degrees), dtype=np.int64)
    n_frames = len(frame_norms)
    matrix = np.zeros((n_frames, len(degrees)), dtype=float)
    for i, norm_map in enumerate(frame_norms):
        for j, deg in enumerate(degrees):
            matrix[i, j] = norm_map.get(int(deg), 0.0)

    return degrees, matrix.mean(axis=0), matrix.std(axis=0)


def _aggregate_count_stats(frame_counts, all_k):
    """Compute mean/std of integer counts across frames."""
    if len(all_k) == 0:
        return np.array([]), np.array([]), np.array([])

    k_list = np.array(sorted(all_k), dtype=np.int64)
    n_frames = len(frame_counts)
    matrix = np.zeros((n_frames, len(k_list)), dtype=float)
    for i, count_map in enumerate(frame_counts):
        for j, k in enumerate(k_list):
            matrix[i, j] = count_map.get(int(k), 0.0)

    return k_list, matrix.mean(axis=0), matrix.std(axis=0)


def analyze_connectivity_averaged(traj_file, Nt, Nc, n_frames=100, verbose=False):
    """
    Analyze last n_frames: mean/std of degree histograms and multibond counts.

    Returns dict with degree_averaged and multibond_averaged sub-dicts.
    """
    tpeg_frame_norms = []
    nc_frame_norms = []
    tpeg_Z_frames = []
    nc_Z_frames = []

    tt_frame_counts = []
    tn_frame_counts = []
    nn_frame_counts = []
    all_tpeg_degrees = set()
    all_nc_degrees = set()
    all_k = set()

    with gsd.hoomd.open(traj_file, "r") as traj:
        n_total = len(traj)
        start = max(0, n_total - n_frames)
        n_used = n_total - start

        for fi in range(start, n_total):
            snap = traj[fi]
            G, bond_counts = build_network_from_frame(snap, Nt, Nc, verbose=False)
            deg = get_degree_distributions(G, Nt)

            tpeg_hist = deg["tpeg_degree_hist"]
            nc_hist = deg["nc_degree_hist"]

            tpeg_map = {}
            if len(tpeg_hist[0]) > 0:
                for d, norm in zip(tpeg_hist[0], tpeg_hist[2]):
                    tpeg_map[int(d)] = float(norm)
                    all_tpeg_degrees.add(int(d))
                tpeg_Z_frames.append(float(deg["tpeg_degrees"].mean()))
            tpeg_frame_norms.append(tpeg_map)

            nc_map = {}
            if len(nc_hist[0]) > 0:
                for d, norm in zip(nc_hist[0], nc_hist[2]):
                    nc_map[int(d)] = float(norm)
                    all_nc_degrees.add(int(d))
                nc_Z_frames.append(float(deg["nc_degrees"].mean()))
            nc_frame_norms.append(nc_map)

            k_list, c_tt, c_tn, c_nn = count_multibond_by_type(bond_counts, Nt)
            tt_map, tn_map, nn_map = {}, {}, {}
            for k, v in zip(k_list, c_tt):
                kk = int(k)
                tt_map[kk] = int(v)
                all_k.add(kk)
            for k, v in zip(k_list, c_tn):
                kk = int(k)
                tn_map[kk] = int(v)
                all_k.add(kk)
            for k, v in zip(k_list, c_nn):
                kk = int(k)
                nn_map[kk] = int(v)
                all_k.add(kk)
            tt_frame_counts.append(tt_map)
            tn_frame_counts.append(tn_map)
            nn_frame_counts.append(nn_map)

    tpeg_deg, tpeg_mean, tpeg_std = _aggregate_hist_stats(tpeg_frame_norms, all_tpeg_degrees)
    nc_deg, nc_mean, nc_std = _aggregate_hist_stats(nc_frame_norms, all_nc_degrees)

    k_list, tt_mean, tt_std = _aggregate_count_stats(tt_frame_counts, all_k)
    _, tn_mean, tn_std = _aggregate_count_stats(tn_frame_counts, all_k)
    _, nn_mean, nn_std = _aggregate_count_stats(nn_frame_counts, all_k)

    if verbose:
        print(f"  Averaged over {n_used} frames")

    degree_averaged = {
        "n_frames_averaged": n_used,
        "tpeg_hist_degrees": tpeg_deg,
        "tpeg_hist_mean": tpeg_mean,
        "tpeg_hist_std": tpeg_std,
        "nc_hist_degrees": nc_deg,
        "nc_hist_mean": nc_mean,
        "nc_hist_std": nc_std,
        "tpeg_Z_mean": float(np.mean(tpeg_Z_frames)) if tpeg_Z_frames else 0.0,
        "tpeg_Z_std": float(np.std(tpeg_Z_frames)) if tpeg_Z_frames else 0.0,
        "nc_Z_mean": float(np.mean(nc_Z_frames)) if nc_Z_frames else 0.0,
        "nc_Z_std": float(np.std(nc_Z_frames)) if nc_Z_frames else 0.0,
    }

    multibond_averaged = {
        "n_frames_averaged": n_used,
        "k_list": k_list,
        "counts_tpeg_tpeg_mean": tt_mean,
        "counts_tpeg_tpeg_std": tt_std,
        "counts_tpeg_nc_mean": tn_mean,
        "counts_tpeg_nc_std": tn_std,
        "counts_nc_nc_mean": nn_mean,
        "counts_nc_nc_std": nn_std,
    }

    if len(k_list) > 0:
        # Per-molecule scaled densities (each system uses its own Nt, Nc)
        if Nt > 0:
            multibond_averaged["per_tpeg_tt_mean"] = tt_mean / Nt
            multibond_averaged["per_tpeg_tt_std"] = tt_std / Nt
            multibond_averaged["per_tpeg_tn_mean"] = tn_mean / Nt
            multibond_averaged["per_tpeg_tn_std"] = tn_std / Nt
        else:
            for key in ("per_tpeg_tt_mean", "per_tpeg_tt_std", "per_tpeg_tn_mean", "per_tpeg_tn_std"):
                multibond_averaged[key] = np.zeros_like(tt_mean)

        if Nc > 0:
            multibond_averaged["per_nc_tn_mean"] = tn_mean / Nc
            multibond_averaged["per_nc_tn_std"] = tn_std / Nc
            multibond_averaged["per_nc_nn_mean"] = nn_mean / Nc
            multibond_averaged["per_nc_nn_std"] = nn_std / Nc
        else:
            for key in ("per_nc_tn_mean", "per_nc_tn_std", "per_nc_nn_mean", "per_nc_nn_std"):
                multibond_averaged[key] = np.zeros_like(tn_mean)

        multibond_averaged["Nt"] = Nt
        multibond_averaged["Nc"] = Nc

    return {
        "degree_averaged": degree_averaged,
        "multibond_averaged": multibond_averaged,
    }
