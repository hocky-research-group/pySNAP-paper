#!/usr/bin/env python3
"""Naming and path helpers for npatch colloid-pair bond tracing."""

from __future__ import annotations

import math
import os
import re
from typing import Any, Optional

D_TO_PARTICLES_PER_MOLECULE: dict[int, int] = {
    50: 201,
    100: 401,
    150: 801,
    200: 1601,
}

VALID_D = frozenset(D_TO_PARTICLES_PER_MOLECULE)
DEFAULT_STAGE = "prod"


def expected_particles_per_molecule(d: int) -> int:
    if d not in VALID_D:
        raise ValueError(f"unsupported D={d}; expected one of {sorted(VALID_D)}")
    return D_TO_PARTICLES_PER_MOLECULE[d]


def patches_per_molecule(d: int) -> int:
    """Number of surface patches M (the C{N} in {D}C{N}A/B naming)."""
    return (expected_particles_per_molecule(d) - 1) // 2


def patches_per_molecule_from_ppm(particles_per_molecule: int) -> int:
    return (particles_per_molecule - 1) // 2


FILENAME_RE = re.compile(
    r"^npatch_nc(?P<nc>\d+)_eps(?P<eps>[-+]?\d+(?:\.\d+)?)_eta(?P<eta>[-+]?\d+(?:\.\d+)?)\.dat$"
)

PAIR_HEADER_RE = re.compile(
    r"pair(?P<idx>\d+)=mol(?P<i>\d+)\((?P<si>[AB])\)-mol(?P<j>\d+)\((?P<sj>[AB])\)"
)


def format_float_for_name(x: float) -> str:
    if float(x).is_integer():
        return str(int(x))
    return repr(float(x))


def colloid_dir_name(d: int) -> str:
    """New per-condition layout dir name: colloid_D{D}_N{N} (N = patches/colloid)."""
    return f"colloid_D{d}_N{patches_per_molecule(d)}"


SPOINT_RE = re.compile(
    r"^epsilon_(?P<eps>[-+0-9.eE]+)_eta_(?P<eta>[-+0-9.eE]+)_nc_(?P<nc>\d+)$"
)


def find_spoint_dir(
    spoints_dir: str,
    nc: int,
    epsilon: float,
    eta: float,
    gsd_name: str = "trajdump.gsd",
) -> Optional[str]:
    """pySNAP SPoint directory holding the trajectory for (nc, eps, eta).

    pySNAP names an SPoint after its sweep values as written by the workflow
    (for example epsilon_15.0_eta_0.08_nc_1), so the values are compared
    numerically rather than as strings.

    Args:
        spoints_dir (str): A stage's spoints/ directory.
        nc (int): Number of droplets of each binder type.
        epsilon (float): Bond free energy in units of kT.
        eta (float): Packing fraction.
        gsd_name (str): Trajectory file name inside the SPoint directory.

    Returns:
        str or None: Path of the matching SPoint directory that contains the
        trajectory, or None if there is none.
    """
    if not os.path.isdir(spoints_dir):
        return None
    for name in sorted(os.listdir(spoints_dir)):
        m = SPOINT_RE.match(name)
        if (
            m
            and int(m["nc"]) == int(nc)
            and math.isclose(float(m["eps"]), float(epsilon))
            and math.isclose(float(m["eta"]), float(eta))
            and os.path.isfile(os.path.join(spoints_dir, name, gsd_name))
        ):
            return os.path.join(spoints_dir, name)
    return None


def resolve_job_dir(
    jobs_root: str,
    d: int,
    stage: str,
    nc: int,
    epsilon: float,
    eta: float,
    gsd_name: str = "trajdump.gsd",
) -> str:
    """Directory containing the trajectory for (D, stage, nc, eps, eta).

    Looks in three layouts, in order: colloid_D{D}_N{N}/{stage}/; the pySNAP
    workflow layout colloid_D{D}_N{N}/{stage}/spoints/epsilon_*_eta_*_nc_*/;
    and the legacy jobs{D}/{stage}/epsilon_*_eta_*_nc_*/. Returns the first
    layout's dir if none has the trajectory (so error messages point at the
    expected place).
    """
    new_dir = os.path.join(jobs_root, colloid_dir_name(d), stage)
    if os.path.isfile(os.path.join(new_dir, gsd_name)):
        return new_dir
    spoint_dir = find_spoint_dir(
        os.path.join(new_dir, "spoints"), nc, epsilon, eta, gsd_name
    )
    if spoint_dir is not None:
        return spoint_dir
    job_name = (
        f"epsilon_{format_float_for_name(epsilon)}_"
        f"eta_{format_float_for_name(eta)}_nc_{nc}"
    )
    old_dir = os.path.join(jobs_root, f"jobs{d}", stage, job_name)
    return old_dir if os.path.isfile(os.path.join(old_dir, gsd_name)) else new_dir


def resolve_job_gsd_path(
    jobs_root: str,
    d: int,
    stage: str,
    nc: int,
    epsilon: float,
    eta: float,
    gsd_name: str = "trajdump.gsd",
) -> str:
    """Trajectory file path for (D, stage, nc, eps, eta); see resolve_job_dir."""
    return os.path.join(
        resolve_job_dir(jobs_root, d, stage, nc, epsilon, eta, gsd_name), gsd_name
    )


def jobs_dir_for_d(d: int, stage: str = DEFAULT_STAGE) -> str:
    if d not in VALID_D:
        raise ValueError(f"unsupported D={d}; expected one of {sorted(VALID_D)}")
    return f"./jobs{d}/{stage}"


def output_dir_for_d(d: int, stage: str = DEFAULT_STAGE) -> str:
    if d not in VALID_D:
        raise ValueError(f"unsupported D={d}; expected one of {sorted(VALID_D)}")
    if stage == DEFAULT_STAGE:
        return f"./results/npatch/npatch_{d}"
    return f"./results/npatch/npatch_{d}/{stage}"


def npatch_output_filename(nc: int, epsilon: float, eta: float) -> str:
    return (
        f"npatch_nc{nc}_eps{format_float_for_name(epsilon)}_"
        f"eta{format_float_for_name(eta)}.dat"
    )


def parse_npatch_filename(path: str) -> Optional[dict[str, Any]]:
    base = os.path.basename(path)
    m = FILENAME_RE.match(base)
    if not m:
        return None
    return {
        "nc": int(m.group("nc")),
        "epsilon": float(m.group("eps")),
        "eta": float(m.group("eta")),
    }


def parse_pair_header_line(line: str) -> list[dict[str, Any]]:
    """Parse '# pair1=mol0(A)-mol2(B) ...' into structured pair metadata."""
    pairs: list[dict[str, Any]] = []
    for m in PAIR_HEADER_RE.finditer(line):
        pairs.append(
            {
                "idx": int(m.group("idx")),
                "mol_i": int(m.group("i")),
                "mol_j": int(m.group("j")),
                "species_i": m.group("si"),
                "species_j": m.group("sj"),
                "label": (
                    f"mol{m.group('i')}({m.group('si')})-"
                    f"mol{m.group('j')}({m.group('sj')})"
                ),
            }
        )
    pairs.sort(key=lambda p: p["idx"])
    return pairs


def parse_npatch_dat(path: str) -> dict[str, Any]:
    """Read npatch .dat file into metadata and arrays."""
    import numpy as np

    meta: dict[str, Any] = {
        "d": None,
        "nc": None,
        "epsilon": None,
        "eta": None,
        "particles_per_molecule": None,
        "pairs": [],
    }
    steps: list[int] = []
    counts_cols: list[list[int]] = []

    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                body = s.lstrip("#").strip()
                if body.startswith("D="):
                    for token in body.split():
                        if "=" not in token:
                            continue
                        key, val = token.split("=", 1)
                        if key == "D":
                            meta["d"] = int(val)
                        elif key == "nc":
                            meta["nc"] = int(val)
                        elif key == "epsilon":
                            meta["epsilon"] = float(val)
                        elif key == "eta":
                            meta["eta"] = float(val)
                        elif key == "particles_per_molecule":
                            meta["particles_per_molecule"] = int(val)
                if "pair1=" in body:
                    meta["pairs"] = parse_pair_header_line(body)
                continue

            parts = s.split()
            if len(parts) < 2:
                continue
            steps.append(int(parts[0]))
            row_counts = [int(x) for x in parts[1:]]
            if not counts_cols:
                counts_cols = [[] for _ in row_counts]
            elif len(counts_cols) != len(row_counts):
                raise ValueError(f"Inconsistent column count in {path}")
            for col, val in zip(counts_cols, row_counts):
                col.append(val)

    if not steps:
        return {
            **meta,
            "steps": np.array([], dtype=np.int64),
            "counts": np.zeros((0, 0), dtype=np.int64),
        }

    counts = np.asarray(counts_cols, dtype=np.int64).T
    return {
        **meta,
        "steps": np.asarray(steps, dtype=np.int64),
        "counts": counts,
    }
