#!/usr/bin/env python3
"""Naming and path helpers for dbondt dynamic bond counting."""

from __future__ import annotations

import os
import re
import sys
from typing import Any, Optional

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_NPATCH_DIR = os.path.join(_SCRIPT_DIR, "..", "npatch_code")
if _NPATCH_DIR not in sys.path:
    sys.path.insert(0, _NPATCH_DIR)

from npatch_naming import (  # noqa: E402
    DEFAULT_STAGE,
    VALID_D,
    expected_particles_per_molecule,
    format_float_for_name,
    patches_per_molecule,
    patches_per_molecule_from_ppm,
)

FILENAME_RE = re.compile(
    r"^dbondt_nc(?P<nc>\d+)_eps(?P<eps>[-+]?\d+(?:\.\d+)?)_eta(?P<eta>[-+]?\d+(?:\.\d+)?)\.dat$"
)

DBONDT_DIR_RE = re.compile(r"^dbondt_(?P<d>\d+)$")


def jobs_dir_for_d(d: int, stage: str = DEFAULT_STAGE) -> str:
    if d not in VALID_D:
        raise ValueError(f"unsupported D={d}; expected one of {sorted(VALID_D)}")
    return f"./jobs{d}/{stage}"


def output_dir_for_d(d: int, stage: str = DEFAULT_STAGE) -> str:
    if d not in VALID_D:
        raise ValueError(f"unsupported D={d}; expected one of {sorted(VALID_D)}")
    if stage == DEFAULT_STAGE:
        return f"./results/dbondt/dbondt_{d}"
    return f"./results/dbondt/dbondt_{d}/{stage}"


def dbondt_output_filename(nc: int, epsilon: float, eta: float) -> str:
    return (
        f"dbondt_nc{nc}_eps{format_float_for_name(epsilon)}_"
        f"eta{format_float_for_name(eta)}.dat"
    )


def parse_dbondt_filename(path: str) -> Optional[dict[str, Any]]:
    base = os.path.basename(path)
    m = FILENAME_RE.match(base)
    if not m:
        return None
    return {
        "nc": int(m.group("nc")),
        "epsilon": float(m.group("eps")),
        "eta": float(m.group("eta")),
    }


def infer_d_from_path(data_dir: str) -> Optional[int]:
    """Infer D from a path segment dbondt_{D} if present."""
    parts = os.path.normpath(data_dir).split(os.sep)
    for part in reversed(parts):
        m = DBONDT_DIR_RE.match(part)
        if m is not None:
            d = int(m.group("d"))
            if d in VALID_D:
                return d
    return None


def parse_dbondt_dat(path: str) -> dict[str, Any]:
    """Read dbondt .dat file into metadata and arrays."""
    import numpy as np

    meta: dict[str, Any] = {
        "d": None,
        "nc": None,
        "epsilon": None,
        "eta": None,
        "particles_per_molecule": None,
    }
    steps: list[int] = []
    counts: list[int] = []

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
                continue

            parts = s.split()
            if len(parts) < 2:
                continue
            steps.append(int(parts[0]))
            counts.append(int(parts[1]))

    if not steps:
        return {
            **meta,
            "steps": np.array([], dtype=np.int64),
            "counts": np.array([], dtype=np.int64),
        }

    return {
        **meta,
        "steps": np.asarray(steps, dtype=np.int64),
        "counts": np.asarray(counts, dtype=np.int64),
    }
