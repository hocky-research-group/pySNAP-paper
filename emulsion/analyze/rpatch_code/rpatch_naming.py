#!/usr/bin/env python3
"""Naming and path helpers for rpatch ring radius analysis."""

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
    D_TO_PARTICLES_PER_MOLECULE,
    DEFAULT_STAGE,
    VALID_D,
    expected_particles_per_molecule,
    format_float_for_name,
    parse_pair_header_line,
    patches_per_molecule,
    patches_per_molecule_from_ppm,
)

JOBS_D_RE = re.compile(r"^jobs(?P<d>\d+)$")

RING_AXIAL_FILENAME = "ring_axial.png"
RING_SIDE_FILENAME = "ring_side.png"
RING_SLICE_FILENAME = "ring_slice.png"

FILENAME_RE = re.compile(
    r"^rpatch_nc(?P<nc>\d+)_eps(?P<eps>[-+]?\d+(?:\.\d+)?)_eta(?P<eta>[-+]?\d+(?:\.\d+)?)\.dat$"
)

COLUMN_HEADER_RE = re.compile(
    r"^timestep\s+(?P<cols>.+)$"
)


def jobs_dir_for_d(d: int, stage: str = DEFAULT_STAGE) -> str:
    if d not in VALID_D:
        raise ValueError(f"unsupported D={d}; expected one of {sorted(VALID_D)}")
    return f"./jobs{d}/{stage}"


def output_dir_for_d(d: int, stage: str = DEFAULT_STAGE) -> str:
    if d not in VALID_D:
        raise ValueError(f"unsupported D={d}; expected one of {sorted(VALID_D)}")
    if stage == DEFAULT_STAGE:
        return f"./results/rpatch/rpatch_{d}"
    return f"./results/rpatch/rpatch_{d}/{stage}"


def rpatch_data_dir(results_dir: str, d: int, stage: str = DEFAULT_STAGE) -> str:
    """Per-D data dir under an arbitrary results root, matching output_dir_for_d:
    the default stage ('prod') lives directly in rpatch_{d}/, other stages in
    rpatch_{d}/{stage}/."""
    base = os.path.join(results_dir, f"rpatch_{d}")
    return base if stage == DEFAULT_STAGE else os.path.join(base, stage)


def projection_dir_for_d(d: int, stage: str = DEFAULT_STAGE) -> str:
    if d not in VALID_D:
        raise ValueError(f"unsupported D={d}; expected one of {sorted(VALID_D)}")
    if stage == DEFAULT_STAGE:
        return f"./results/rpatch/projection_{d}"
    return f"./results/rpatch/projection_{d}/{stage}"


def projection_job_output_dir(
    d: int,
    job_basename: str,
    stage: str = DEFAULT_STAGE,
    output_dir: str | None = None,
) -> str:
    parent = output_dir or projection_dir_for_d(d, stage)
    return os.path.join(parent, job_basename)


def projection_output_paths(
    output_dir: str,
    ext: str = "png",
) -> tuple[str, str, str]:
    """Axial/side/slice output paths.  `ext` selects the image format;
    matplotlib infers the writer from the suffix, so "pdf" gives vector
    output.  Defaults to png, matching the original behaviour."""
    suffix = "." + ext.lstrip(".")

    def _with_ext(name: str) -> str:
        return os.path.splitext(name)[0] + suffix

    return (
        os.path.join(output_dir, _with_ext(RING_AXIAL_FILENAME)),
        os.path.join(output_dir, _with_ext(RING_SIDE_FILENAME)),
        os.path.join(output_dir, _with_ext(RING_SLICE_FILENAME)),
    )


def infer_d_from_jobs_path(path: str) -> Optional[int]:
    for part in os.path.normpath(path).split(os.sep):
        m = JOBS_D_RE.fullmatch(part)
        if m is not None:
            d = int(m.group("d"))
            if d in VALID_D:
                return d
    return None


def resolve_projection_job_dir(
    job_dir_arg: str,
    d: int | None,
    stage: str,
) -> str:
    if os.path.isdir(job_dir_arg):
        return os.path.abspath(job_dir_arg)
    if d is not None:
        candidate = os.path.join(jobs_dir_for_d(d, stage), job_dir_arg)
        if os.path.isdir(candidate):
            return os.path.abspath(candidate)
    return os.path.abspath(job_dir_arg)


def resolve_projection_context(
    *,
    d: int | None,
    stage: str,
    job_dir_arg: str,
    output_dir: str | None,
) -> tuple[int, str, str]:
    job_dir = resolve_projection_job_dir(job_dir_arg, d, stage)
    if not os.path.isdir(job_dir):
        raise ValueError(f"Job directory not found: {job_dir}")

    job_basename = os.path.basename(os.path.normpath(job_dir))
    d_val = d if d is not None else infer_d_from_jobs_path(job_dir)
    if d_val is None:
        raise ValueError(
            "Provide --D or use a jobs{D}/... path so colloid diameter can be resolved."
        )
    if d_val not in VALID_D:
        raise ValueError(
            f"Unsupported D={d_val}; expected one of {sorted(VALID_D)}"
        )

    out_dir = os.path.abspath(
        projection_job_output_dir(d_val, job_basename, stage, output_dir)
    )
    return d_val, job_dir, out_dir


def rpatch_output_filename(nc: int, epsilon: float, eta: float) -> str:
    return (
        f"rpatch_nc{nc}_eps{format_float_for_name(epsilon)}_"
        f"eta{format_float_for_name(eta)}.dat"
    )


def parse_rpatch_filename(path: str) -> Optional[dict[str, Any]]:
    base = os.path.basename(path)
    m = FILENAME_RE.match(base)
    if not m:
        return None
    return {
        "nc": int(m.group("nc")),
        "epsilon": float(m.group("eps")),
        "eta": float(m.group("eta")),
    }


def _split_columns_from_header(body: str) -> list[str]:
    m = COLUMN_HEADER_RE.match(body)
    if m is None:
        return []
    return m.group("cols").split()


def parse_rpatch_dat(path: str) -> dict[str, Any]:
    """Read rpatch .dat file into metadata and arrays."""
    import numpy as np

    meta: dict[str, Any] = {
        "d": None,
        "nc": None,
        "epsilon": None,
        "eta": None,
        "particles_per_molecule": None,
        "metric": None,
        "pairs": [],
        "column_names": [],
    }
    steps: list[int] = []
    data_cols: list[list[float]] = []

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
                if body.startswith("metric="):
                    meta["metric"] = body.split("=", 1)[1]
                if "pair1=" in body:
                    meta["pairs"] = parse_pair_header_line(body)
                if body.startswith("timestep "):
                    meta["column_names"] = _split_columns_from_header(body)
                continue

            parts = s.split()
            if len(parts) < 2:
                continue
            steps.append(int(parts[0]))
            row_vals = [float(x) for x in parts[1:]]
            if not data_cols:
                data_cols = [[] for _ in row_vals]
            elif len(data_cols) != len(row_vals):
                raise ValueError(f"Inconsistent column count in {path}")
            for col, val in zip(data_cols, row_vals):
                col.append(val)

    empty = {
        **meta,
        "steps": np.array([], dtype=np.int64),
        "mean_radii": np.zeros((0, 0), dtype=np.float64),
        "std_radii": np.zeros((0, 0), dtype=np.float64),
        "rg_radii": np.zeros((0, 0), dtype=np.float64),
        "separations": np.zeros((0, 0), dtype=np.float64),
        "outer_radii": np.zeros((0, 0), dtype=np.float64),
    }
    if not steps:
        return empty

    data = np.asarray(data_cols, dtype=np.float64).T
    col_names = meta["column_names"]
    metric = meta.get("metric") or ""
    separations = np.zeros((0, 0), dtype=np.float64)

    if col_names and any(name.startswith("d_coll_pair") for name in col_names):
        d_coll_idx = [
            i for i, name in enumerate(col_names) if name.startswith("d_coll_pair")
        ]
        mean_idx = [
            i for i, name in enumerate(col_names) if name.startswith("r_mean_pair")
        ]
        std_idx = [
            i for i, name in enumerate(col_names) if name.startswith("r_std_pair")
        ]
        rg_idx = [
            i for i, name in enumerate(col_names) if name.startswith("r_rg_pair")
        ]
        separations = data[:, d_coll_idx]
        mean_radii = data[:, mean_idx]
        std_radii = data[:, std_idx]
        rg_radii = data[:, rg_idx] if rg_idx else np.zeros((0, 0), dtype=np.float64)
        outer_radii = np.zeros((0, 0), dtype=np.float64)
    elif col_names and all(
        name.startswith("r_mean_pair") or name.startswith("r_std_pair")
        for name in col_names
    ):
        mean_idx = [i for i, name in enumerate(col_names) if name.startswith("r_mean_pair")]
        std_idx = [i for i, name in enumerate(col_names) if name.startswith("r_std_pair")]
        mean_radii = data[:, mean_idx]
        std_radii = data[:, std_idx]
        rg_radii = np.zeros((0, 0), dtype=np.float64)
        outer_radii = np.zeros((0, 0), dtype=np.float64)
    elif col_names and all(name.startswith("r_outer_pair") for name in col_names):
        mean_radii = np.zeros((0, 0), dtype=np.float64)
        std_radii = np.zeros((0, 0), dtype=np.float64)
        rg_radii = np.zeros((0, 0), dtype=np.float64)
        outer_radii = data
    elif "outer_cylindrical" in metric:
        mean_radii = np.zeros((0, 0), dtype=np.float64)
        std_radii = np.zeros((0, 0), dtype=np.float64)
        rg_radii = np.zeros((0, 0), dtype=np.float64)
        outer_radii = data
    elif data.shape[1] % 2 == 0:
        mean_radii = data[:, 0::2]
        std_radii = data[:, 1::2]
        rg_radii = np.zeros((0, 0), dtype=np.float64)
        outer_radii = np.zeros((0, 0), dtype=np.float64)
    else:
        mean_radii = np.zeros((0, 0), dtype=np.float64)
        std_radii = np.zeros((0, 0), dtype=np.float64)
        rg_radii = np.zeros((0, 0), dtype=np.float64)
        outer_radii = data

    return {
        **meta,
        "steps": np.asarray(steps, dtype=np.int64),
        "mean_radii": mean_radii,
        "std_radii": std_radii,
        "rg_radii": rg_radii,
        "separations": separations,
        "outer_radii": outer_radii,
    }
