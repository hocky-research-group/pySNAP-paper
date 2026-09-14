#!/usr/bin/env python3
"""Core npatch analysis: per colloid-pair RXNAB bond tracing over time."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DBONDT_DIR = os.path.join(_SCRIPT_DIR, "..", "dbondt_code")
if _DBONDT_DIR not in sys.path:
    sys.path.insert(0, _DBONDT_DIR)

from calculate_dbondt_batch import (  # noqa: E402
    _bond_type_id,
    verify_frame0_layout,
)

BondPair = tuple[int, int]


@dataclass(frozen=True)
class SystemLayout:
    """colloidA molecules (0..nc-1), then colloidB molecules (nc..2nc-1)."""

    nc: int
    particles_per_molecule: int

    @property
    def n_molecules_total(self) -> int:
        return 2 * self.nc

    @property
    def n_particles_a(self) -> int:
        return self.nc * self.particles_per_molecule

    @property
    def idx_b_start(self) -> int:
        return self.n_particles_a

    @property
    def n_particles_total(self) -> int:
        return 2 * self.n_particles_a

    @property
    def patches_per_molecule(self) -> int:
        return (self.particles_per_molecule - 1) // 2

    def species_block(self, particle_index: int) -> Literal["colloidA", "colloidB"]:
        if particle_index < 0:
            raise ValueError(f"invalid particle index {particle_index}")
        if particle_index < self.n_particles_a:
            return "colloidA"
        if particle_index < self.n_particles_total:
            return "colloidB"
        raise ValueError(
            f"particle index {particle_index} >= N={self.n_particles_total}"
        )

    def molecule_species(self, mol_idx: int) -> Literal["A", "B"]:
        if 0 <= mol_idx < self.nc:
            return "A"
        if self.nc <= mol_idx < self.n_molecules_total:
            return "B"
        raise ValueError(f"invalid molecule index {mol_idx}")

    def particle_to_molecule_idx(self, particle_idx: int) -> int:
        if particle_idx < 0:
            raise ValueError(f"invalid particle index {particle_idx}")
        if particle_idx < self.n_particles_a:
            return particle_idx // self.particles_per_molecule
        if particle_idx < self.n_particles_total:
            rel = particle_idx - self.idx_b_start
            return self.nc + rel // self.particles_per_molecule
        raise ValueError(
            f"particle index {particle_idx} out of range (N={self.n_particles_total})"
        )


def infer_particles_per_molecule(frame, nc: int) -> int:
    n = int(frame.particles.N)
    denom = 2 * nc
    if n % denom != 0:
        raise ValueError(
            f"particle count N={n} is not divisible by 2*nc={denom}"
        )
    return n // denom


def _canonical_pair(mol_i: int, mol_j: int) -> BondPair:
    return (mol_i, mol_j) if mol_i < mol_j else (mol_j, mol_i)


def is_cross_species_pair(pair: BondPair, layout: SystemLayout) -> bool:
    i, j = pair
    return layout.molecule_species(i) != layout.molecule_species(j)


def pair_label(pair: BondPair, layout: SystemLayout) -> str:
    i, j = pair
    return f"mol{i}({layout.molecule_species(i)})-mol{j}({layout.molecule_species(j)})"


def build_bond_counts(
    frame,
    layout: SystemLayout,
    bond_name: str = "RXNAB",
) -> dict[BondPair, int]:
    """Count RXNAB bonds per unordered cross-species molecule pair."""
    bond_counts: dict[BondPair, int] = {}
    bond_type_id = _bond_type_id(frame, bond_name)
    if bond_type_id is None:
        return bond_counts
    if not hasattr(frame, "bonds") or frame.bonds is None or frame.bonds.N == 0:
        return bond_counts

    groups = np.asarray(frame.bonds.group, dtype=np.int64)
    typeids = np.asarray(frame.bonds.typeid, dtype=np.int64)
    dyn_ids = np.where(typeids == bond_type_id)[0]

    for bi in dyn_ids:
        p1, p2 = int(groups[bi, 0]), int(groups[bi, 1])
        m1 = layout.particle_to_molecule_idx(p1)
        m2 = layout.particle_to_molecule_idx(p2)
        if m1 == m2:
            continue
        pair = _canonical_pair(m1, m2)
        if not is_cross_species_pair(pair, layout):
            continue
        bond_counts[pair] = bond_counts.get(pair, 0) + 1
    return bond_counts


def select_top_pairs(
    bond_counts: dict[BondPair, int],
    layout: SystemLayout,
    n: int = 3,
) -> list[BondPair]:
    ranked = sorted(
        ((pair, count) for pair, count in bond_counts.items() if count > 0),
        key=lambda item: (-item[1], item[0]),
    )
    return [pair for pair, _ in ranked[:n]]


def count_bonds_for_pairs(
    frame,
    layout: SystemLayout,
    tracked_pairs: list[BondPair],
    bond_name: str = "RXNAB",
) -> list[int]:
    if not tracked_pairs:
        return []
    bond_type_id = _bond_type_id(frame, bond_name)
    tracked = {_canonical_pair(*p): idx for idx, p in enumerate(tracked_pairs)}
    counts = [0] * len(tracked_pairs)

    if bond_type_id is None:
        return counts
    if not hasattr(frame, "bonds") or frame.bonds is None or frame.bonds.N == 0:
        return counts

    groups = np.asarray(frame.bonds.group, dtype=np.int64)
    typeids = np.asarray(frame.bonds.typeid, dtype=np.int64)
    dyn_ids = np.where(typeids == bond_type_id)[0]

    for bi in dyn_ids:
        p1, p2 = int(groups[bi, 0]), int(groups[bi, 1])
        m1 = layout.particle_to_molecule_idx(p1)
        m2 = layout.particle_to_molecule_idx(p2)
        if m1 == m2:
            continue
        pair = _canonical_pair(m1, m2)
        idx = tracked.get(pair)
        if idx is not None:
            counts[idx] += 1
    return counts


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
    bond_rows: list[list[int]] = []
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
            bond_rows.append(
                count_bonds_for_pairs(
                    frame, layout, tracked_pairs, bond_name=bond_name
                )
            )

    assert layout is not None
    return {
        "layout": layout,
        "tracked_pairs": tracked_pairs,
        "steps": np.asarray(steps, dtype=np.int64),
        "bond_counts": np.asarray(bond_rows, dtype=np.int64),
        "particles_per_molecule": layout.particles_per_molecule,
    }


def write_npatch_dat(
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
    bond_counts: np.ndarray,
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

        ncol = bond_counts.shape[1] if bond_counts.ndim == 2 else 0
        if ncol:
            header_cols = " ".join(f"n_bonds_pair{k}" for k in range(1, ncol + 1))
            f.write(f"# timestep {header_cols}\n")
            for step, row in zip(steps, bond_counts):
                f.write(f"{int(step)} " + " ".join(str(int(x)) for x in row) + "\n")
        else:
            f.write("# timestep\n")
            for step in steps:
                f.write(f"{int(step)}\n")
