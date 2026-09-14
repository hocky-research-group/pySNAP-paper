#!/usr/bin/env python3
"""Core rpatch analysis: cylindrical ring radius stats per colloid pair vs time."""

from __future__ import annotations

import os
import sys
from typing import Any, Optional

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DBONDT_DIR = os.path.join(_SCRIPT_DIR, "..", "dbondt_code")
_NPATCH_DIR = os.path.join(_SCRIPT_DIR, "..", "npatch_code")
for _p in (_DBONDT_DIR, _NPATCH_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from calculate_dbondt_batch import (  # noqa: E402
    _bond_type_id,
    verify_frame0_layout,
)
from npatch_analysis import (  # noqa: E402
    BondPair,
    SystemLayout,
    _canonical_pair,
    build_bond_counts,
    infer_particles_per_molecule,
    pair_label,
    select_top_pairs,
)

METRIC_NAME = (
    "cylindrical_radius_mean_std_rg_mic,coll_center_distance_mic"
)


def box_lengths(frame) -> np.ndarray:
    """Return orthorhombic box lengths Lx, Ly, Lz from a GSD frame."""
    return np.asarray(frame.configuration.box[:3], dtype=np.float64)


def minimum_image(dr: np.ndarray, box_L: np.ndarray) -> np.ndarray:
    """Apply minimum-image convention for orthorhombic boxes."""
    return dr - box_L * np.round(dr / box_L)


def center_particle_index(mol_idx: int, layout: SystemLayout) -> int:
    """Return the centerC particle index for molecule mol_idx."""
    if mol_idx < layout.nc:
        return mol_idx * layout.particles_per_molecule
    rel = mol_idx - layout.nc
    return layout.idx_b_start + rel * layout.particles_per_molecule


def rxnab_patch_indices_for_pair(
    frame,
    layout: SystemLayout,
    pair: BondPair,
    bond_name: str = "RXNAB",
) -> list[int]:
    """Return patch particle indices involved in RXNAB bonds for a molecule pair."""
    bond_type_id = _bond_type_id(frame, bond_name)
    if bond_type_id is None:
        return []
    if not hasattr(frame, "bonds") or frame.bonds is None or frame.bonds.N == 0:
        return []

    target = _canonical_pair(*pair)
    groups = np.asarray(frame.bonds.group, dtype=np.int64)
    typeids = np.asarray(frame.bonds.typeid, dtype=np.int64)
    patch_indices: list[int] = []

    for bi in np.where(typeids == bond_type_id)[0]:
        p1, p2 = int(groups[bi, 0]), int(groups[bi, 1])
        m1 = layout.particle_to_molecule_idx(p1)
        m2 = layout.particle_to_molecule_idx(p2)
        if m1 == m2:
            continue
        if _canonical_pair(m1, m2) != target:
            continue
        patch_indices.extend((p1, p2))

    return patch_indices


def cylindrical_radii_for_pair(
    frame,
    layout: SystemLayout,
    pair: BondPair,
    bond_name: str = "RXNAB",
) -> np.ndarray:
    """Perpendicular distances from the colloid-colloid axis for bonded patches."""
    patch_indices = rxnab_patch_indices_for_pair(
        frame, layout, pair, bond_name=bond_name
    )
    if not patch_indices:
        return np.array([], dtype=np.float64)

    box_L = box_lengths(frame)
    pos = np.asarray(frame.particles.position, dtype=np.float64)
    mol_a, mol_b = pair
    idx_a = center_particle_index(mol_a, layout)
    idx_b = center_particle_index(mol_b, layout)

    dr = minimum_image(pos[idx_b] - pos[idx_a], box_L)
    sep = float(np.linalg.norm(dr))
    if sep < 1e-12:
        return np.array([], dtype=np.float64)

    axis = dr / sep
    mid = pos[idx_a] + 0.5 * dr

    radii: list[float] = []
    seen: set[int] = set()
    for p in patch_indices:
        if p in seen:
            continue
        seen.add(p)
        v = minimum_image(pos[p] - mid, box_L)
        v_perp = v - axis * np.dot(v, axis)
        radii.append(float(np.linalg.norm(v_perp)))

    return np.asarray(radii, dtype=np.float64)


def perpendicular_components_for_pair(
    frame,
    layout: SystemLayout,
    pair: BondPair,
    bond_name: str = "RXNAB",
) -> np.ndarray:
    """MIC perpendicular displacement vectors for unique RXNAB-bonded patches."""
    patch_indices = rxnab_patch_indices_for_pair(
        frame, layout, pair, bond_name=bond_name
    )
    if not patch_indices:
        return np.zeros((0, 3), dtype=np.float64)

    box_L = box_lengths(frame)
    pos = np.asarray(frame.particles.position, dtype=np.float64)
    mol_a, mol_b = pair
    idx_a = center_particle_index(mol_a, layout)
    idx_b = center_particle_index(mol_b, layout)
    dr = minimum_image(pos[idx_b] - pos[idx_a], box_L)
    sep = float(np.linalg.norm(dr))
    if sep < 1e-12:
        return np.zeros((0, 3), dtype=np.float64)

    axis = dr / sep
    mid = pos[idx_a] + 0.5 * dr
    v_perps: list[np.ndarray] = []
    seen: set[int] = set()
    for p in patch_indices:
        if p in seen:
            continue
        seen.add(p)
        v = minimum_image(pos[p] - mid, box_L)
        v_perps.append(v - axis * np.dot(v, axis))
    return np.asarray(v_perps, dtype=np.float64)


def axial_plane_radii_for_pair(
    frame,
    layout: SystemLayout,
    pair: BondPair,
    bond_name: str = "RXNAB",
) -> tuple[float, float]:
    """Return mean cylindrical radius and Rg in the plane perpendicular to the axis."""
    v_perps = perpendicular_components_for_pair(
        frame, layout, pair, bond_name=bond_name
    )
    if v_perps.size == 0:
        return float("nan"), float("nan")
    radii = np.linalg.norm(v_perps, axis=1)
    r_mean = float(np.mean(radii))
    v_cm = np.mean(v_perps, axis=0)
    r_g = float(np.sqrt(np.mean(np.sum((v_perps - v_cm) ** 2, axis=1))))
    return r_mean, r_g


def ring_radius_stats_cylindrical(
    frame,
    layout: SystemLayout,
    pair: BondPair,
    bond_name: str = "RXNAB",
) -> tuple[float, float]:
    """Mean and std of cylindrical radii for RXNAB-bonded patches."""
    radii = cylindrical_radii_for_pair(frame, layout, pair, bond_name=bond_name)
    if radii.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(radii)), float(np.std(radii))


def outer_radius_top_fraction(
    radii: np.ndarray,
    *,
    top_fraction: float = 0.1,
) -> tuple[float, int, int]:
    """Mean of the largest top_fraction of cylindrical radii.

    Returns (r_outer, n_patches, n_top_used).
    """
    if radii.size == 0:
        return float("nan"), 0, 0
    if not (0.0 < top_fraction <= 1.0):
        raise ValueError(f"top_fraction must be in (0, 1], got {top_fraction}")
    n_top = max(1, int(np.ceil(top_fraction * radii.size)))
    top_vals = np.partition(radii, radii.size - n_top)[-n_top:]
    return float(np.mean(top_vals)), int(radii.size), n_top


def outer_radius_top_count(
    radii: np.ndarray,
    *,
    top_count: int = 5,
) -> tuple[float, int, int]:
    """Mean of the largest `top_count` cylindrical radii (fixed particle count).

    Returns (r_outer, n_patches, n_top_used). If fewer than `top_count` patches
    are available, averages over all of them.
    """
    if radii.size == 0:
        return float("nan"), 0, 0
    if top_count < 1:
        raise ValueError(f"top_count must be >= 1, got {top_count}")
    n_top = min(int(top_count), radii.size)
    top_vals = np.partition(radii, radii.size - n_top)[-n_top:]
    return float(np.mean(top_vals)), int(radii.size), n_top


def outer_radius_for_pair(
    frame,
    layout: SystemLayout,
    pair: BondPair,
    *,
    top_fraction: float | None = 0.1,
    top_count: int | None = None,
    bond_name: str = "RXNAB",
) -> tuple[float, int, int]:
    """Outer radius for bonded patches.

    When `top_count` is given, average the largest `top_count` cylindrical radii
    (fixed particle count); otherwise average the top `top_fraction`.
    """
    radii = cylindrical_radii_for_pair(frame, layout, pair, bond_name=bond_name)
    if top_count is not None:
        return outer_radius_top_count(radii, top_count=top_count)
    if top_fraction is None:
        raise ValueError("Either top_fraction or top_count must be provided")
    return outer_radius_top_fraction(radii, top_fraction=top_fraction)


def radius_stats_for_pairs(
    frame,
    layout: SystemLayout,
    tracked_pairs: list[BondPair],
    bond_name: str = "RXNAB",
) -> list[tuple[float, float]]:
    if not tracked_pairs:
        return []
    return [
        ring_radius_stats_cylindrical(frame, layout, pair, bond_name=bond_name)
        for pair in tracked_pairs
    ]


def gyration_radii_for_pairs(
    frame,
    layout: SystemLayout,
    tracked_pairs: list[BondPair],
    bond_name: str = "RXNAB",
) -> list[float]:
    if not tracked_pairs:
        return []
    return [
        axial_plane_radii_for_pair(frame, layout, pair, bond_name=bond_name)[1]
        for pair in tracked_pairs
    ]


def colloid_separation_for_pair(
    frame,
    layout: SystemLayout,
    pair: BondPair,
) -> float:
    """MIC centerC-to-centerC distance for a colloid pair."""
    box_L = box_lengths(frame)
    pos = np.asarray(frame.particles.position, dtype=np.float64)
    mol_a, mol_b = pair
    idx_a = center_particle_index(mol_a, layout)
    idx_b = center_particle_index(mol_b, layout)
    dr = minimum_image(pos[idx_b] - pos[idx_a], box_L)
    return float(np.linalg.norm(dr))


def separations_for_pairs(
    frame,
    layout: SystemLayout,
    tracked_pairs: list[BondPair],
) -> list[float]:
    if not tracked_pairs:
        return []
    return [
        colloid_separation_for_pair(frame, layout, pair) for pair in tracked_pairs
    ]


def molecule_base_index(mol_idx: int, layout: SystemLayout) -> int:
    """Return the global particle index of local slot 0 (centerC) for a molecule."""
    ppm = layout.particles_per_molecule
    if mol_idx < layout.nc:
        return mol_idx * ppm
    return layout.idx_b_start + (mol_idx - layout.nc) * ppm


def local_particle_index(particle_idx: int, layout: SystemLayout) -> int:
    """Return the particle's index within its parent molecule (0 = centerC)."""
    mol = layout.particle_to_molecule_idx(particle_idx)
    return particle_idx - molecule_base_index(mol, layout)


def anchor_index_for_patch(particle_idx: int, layout: SystemLayout) -> int:
    """Map a patch global index to its anchor on the same molecule."""
    local = local_particle_index(particle_idx, layout)
    n_patch = layout.patches_per_molecule
    if local <= n_patch:
        raise ValueError(
            f"particle {particle_idx} is not a patch (local index {local})"
        )
    anchor_local = local - n_patch
    mol = layout.particle_to_molecule_idx(particle_idx)
    return molecule_base_index(mol, layout) + anchor_local


def _patch_type_ids(frame) -> tuple[int, int]:
    types = list(getattr(frame.particles, "types", []) or [])
    try:
        return types.index("patchA"), types.index("patchB")
    except ValueError as e:
        raise RuntimeError("frame must define patchA and patchB particle types") from e


def rxnab_bonds_for_pair(
    frame,
    layout: SystemLayout,
    pair: BondPair,
    bond_name: str = "RXNAB",
) -> list[tuple[int, int]]:
    """Return (patchA_idx, patchB_idx) for each RXNAB bond on a molecule pair."""
    bond_type_id = _bond_type_id(frame, bond_name)
    if bond_type_id is None:
        return []
    if not hasattr(frame, "bonds") or frame.bonds is None or frame.bonds.N == 0:
        return []

    target = _canonical_pair(*pair)
    patch_a_id, patch_b_id = _patch_type_ids(frame)
    ptype = np.asarray(frame.particles.typeid, dtype=np.int64)
    groups = np.asarray(frame.bonds.group, dtype=np.int64)
    typeids = np.asarray(frame.bonds.typeid, dtype=np.int64)
    edges: list[tuple[int, int]] = []

    for bi in np.where(typeids == bond_type_id)[0]:
        p1, p2 = int(groups[bi, 0]), int(groups[bi, 1])
        m1 = layout.particle_to_molecule_idx(p1)
        m2 = layout.particle_to_molecule_idx(p2)
        if m1 == m2:
            continue
        if _canonical_pair(m1, m2) != target:
            continue
        t1, t2 = int(ptype[p1]), int(ptype[p2])
        if t1 == patch_a_id and t2 == patch_b_id:
            edges.append((p1, p2))
        elif t2 == patch_a_id and t1 == patch_b_id:
            edges.append((p2, p1))
    return edges


def _ortho_perp_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal pair spanning the plane perpendicular to axis."""
    axis = axis / np.linalg.norm(axis)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(axis, ref))) > 0.9:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e_perp1 = ref - axis * np.dot(ref, axis)
    e_perp1 /= np.linalg.norm(e_perp1)
    e_perp2 = np.cross(axis, e_perp1)
    e_perp2 /= np.linalg.norm(e_perp2)
    return e_perp1, e_perp2


def patch_slice_basis(
    axis: np.ndarray,
    rel_patch: np.ndarray,
    *,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Orthonormal basis for the slice plane spanned by axis and rel_patch.

    Returns (e_axis, e_radial) where e_axis is the colloid-colloid axis and
    e_radial is the in-plane unit vector toward rel_patch. Returns None if
    rel_patch is parallel to axis (degenerate slice).
    """
    e_axis = axis / np.linalg.norm(axis)
    v_perp = rel_patch - e_axis * np.dot(rel_patch, e_axis)
    perp_norm = float(np.linalg.norm(v_perp))
    if perp_norm < tol:
        return None
    return e_axis, v_perp / perp_norm


def project_to_patch_slice(
    rel: np.ndarray,
    e_axis: np.ndarray,
    e_radial: np.ndarray,
) -> tuple[float, float]:
    """Project a MIC displacement onto patch-slice coordinates (axis, radial)."""
    return float(np.dot(rel, e_axis)), float(np.dot(rel, e_radial))


def pair_axis_frame(
    frame,
    layout: SystemLayout,
    pair: BondPair,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (mid, axis, e_perp1, e_perp2, box_L) for a colloid pair."""
    box_L = box_lengths(frame)
    pos = np.asarray(frame.particles.position, dtype=np.float64)
    mol_a, mol_b = pair
    idx_a = center_particle_index(mol_a, layout)
    idx_b = center_particle_index(mol_b, layout)
    dr = minimum_image(pos[idx_b] - pos[idx_a], box_L)
    sep = float(np.linalg.norm(dr))
    if sep < 1e-12:
        raise ValueError(f"colloid pair {pair} has zero separation")
    axis = dr / sep
    mid = pos[idx_a] + 0.5 * dr
    e_perp1, e_perp2 = _ortho_perp_basis(axis)
    return mid, axis, e_perp1, e_perp2, box_L


def extract_ring_geometry(
    frame,
    layout: SystemLayout,
    pair: BondPair,
    bond_name: str = "RXNAB",
) -> dict[str, Any]:
    """Extract centerC, bonded patches, anchors, and RXNAB edges for one pair."""
    mol_a, mol_b = pair
    idx_a = center_particle_index(mol_a, layout)
    idx_b = center_particle_index(mol_b, layout)
    edges = rxnab_bonds_for_pair(frame, layout, pair, bond_name=bond_name)
    patches_a = sorted({pa for pa, _ in edges})
    patches_b = sorted({pb for _, pb in edges})
    anchors_a = sorted({anchor_index_for_patch(p, layout) for p in patches_a})
    anchors_b = sorted({anchor_index_for_patch(p, layout) for p in patches_b})
    mid, axis, e_perp1, e_perp2, box_L = pair_axis_frame(frame, layout, pair)
    return {
        "centers": (idx_a, idx_b),
        "patches_a": patches_a,
        "patches_b": patches_b,
        "anchors_a": anchors_a,
        "anchors_b": anchors_b,
        "rxnab_edges": edges,
        "frame": {
            "mid": mid,
            "axis": axis,
            "e_perp1": e_perp1,
            "e_perp2": e_perp2,
            "box_L": box_L,
        },
    }


def analyze_one_gsd(
    gsd_path: str,
    nc: int,
    *,
    particles_per_molecule: Optional[int] = None,
    top_n: int = 3,
    bond_name: str = "RXNAB",
) -> dict[str, Any]:
    try:
        import gsd.hoomd  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Missing dependency 'gsd'. Install with e.g. `pip install gsd`."
        ) from e

    if not os.path.exists(gsd_path):
        raise FileNotFoundError(gsd_path)

    steps: list[int] = []
    mean_rows: list[list[float]] = []
    std_rows: list[list[float]] = []
    rg_rows: list[list[float]] = []
    sep_rows: list[list[float]] = []
    tracked_pairs: list[BondPair] = []
    layout: Optional[SystemLayout] = None

    with gsd.hoomd.open(gsd_path, "r") as traj:
        if len(traj) < 1:
            raise ValueError(f"empty trajectory: {gsd_path}")

        ppm = particles_per_molecule
        if ppm is None:
            ppm = infer_particles_per_molecule(traj[0], nc)
        layout = SystemLayout(nc=nc, particles_per_molecule=ppm)
        verify_frame0_layout(traj[0], layout)

        last_frame = traj[-1]
        last_counts = build_bond_counts(last_frame, layout, bond_name=bond_name)
        tracked_pairs = select_top_pairs(last_counts, layout, n=top_n)

        for fi, frame in enumerate(traj):
            if fi == 0:
                verify_frame0_layout(frame, layout)
            steps.append(int(frame.configuration.step))
            stats = radius_stats_for_pairs(
                frame, layout, tracked_pairs, bond_name=bond_name
            )
            mean_rows.append([mean for mean, _ in stats])
            std_rows.append([std for _, std in stats])
            rg_rows.append(
                gyration_radii_for_pairs(
                    frame, layout, tracked_pairs, bond_name=bond_name
                )
            )
            sep_rows.append(separations_for_pairs(frame, layout, tracked_pairs))

    assert layout is not None
    return {
        "layout": layout,
        "tracked_pairs": tracked_pairs,
        "steps": np.asarray(steps, dtype=np.int64),
        "mean_radii": np.asarray(mean_rows, dtype=np.float64),
        "std_radii": np.asarray(std_rows, dtype=np.float64),
        "rg_radii": np.asarray(rg_rows, dtype=np.float64),
        "separations": np.asarray(sep_rows, dtype=np.float64),
        "particles_per_molecule": layout.particles_per_molecule,
    }


def _format_float(x: float) -> str:
    return "nan" if np.isnan(x) else f"{float(x):.6g}"


def write_rpatch_dat(
    path: str,
    *,
    d: Optional[int],
    nc: int,
    epsilon: float,
    eta: float,
    particles_per_molecule: int,
    tracked_pairs: list[BondPair],
    layout: SystemLayout,
    steps: np.ndarray,
    mean_radii: np.ndarray,
    std_radii: np.ndarray,
    rg_radii: np.ndarray,
    separations: np.ndarray,
) -> None:
    out_dir = os.path.dirname(os.path.abspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    d_token = f"D={d} " if d is not None else ""
    pair_lines = []
    for idx, pair in enumerate(tracked_pairs, start=1):
        pair_lines.append(f"pair{idx}={pair_label(pair, layout)}")

    with open(path, "w") as f:
        f.write(
            f"# {d_token}nc={nc} epsilon={epsilon} eta={eta} "
            f"particles_per_molecule={particles_per_molecule}\n"
        )
        if pair_lines:
            f.write(f"# {' '.join(pair_lines)}\n")
        else:
            f.write("# no bonded pairs at last frame\n")
        f.write(f"# metric={METRIC_NAME}\n")

        ncol = mean_radii.shape[1] if mean_radii.ndim == 2 else 0
        if ncol:
            header_cols = " ".join(
                f"d_coll_pair{k} r_mean_pair{k} r_std_pair{k} r_rg_pair{k}"
                for k in range(1, ncol + 1)
            )
            f.write(f"# timestep {header_cols}\n")
            for step, sep_row, mean_row, std_row, rg_row in zip(
                steps, separations, mean_radii, std_radii, rg_radii
            ):
                vals = " ".join(
                    f"{_format_float(d)} {_format_float(m)} {_format_float(s)} "
                    f"{_format_float(rg)}"
                    for d, m, s, rg in zip(sep_row, mean_row, std_row, rg_row)
                )
                f.write(f"{int(step)} {vals}\n")
        else:
            f.write("# timestep\n")
            for step in steps:
                f.write(f"{int(step)}\n")
