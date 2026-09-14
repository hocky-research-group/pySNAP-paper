#!/usr/bin/env python3
"""I/O for rpatch outer-radius (top-fraction) time series."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_OUTER_DIR = "./results/rpatch/outer"


@dataclass(frozen=True)
class OuterFrameRow:
    timestep: int
    frame_index: int
    tau: float
    r_outer: float
    n_patches: int
    n_top: int


@dataclass(frozen=True)
class OuterTrajectoryResult:
    d: int
    nc: int
    epsilon: float
    eta: float
    stage: str
    pair_index: int
    pair_label: str
    gsd_path: str
    top_fraction: float | None
    frames: list[OuterFrameRow]
    top_count: int | None = None


@dataclass(frozen=True)
class OuterSummaryRow:
    d: int
    nc: int
    epsilon: float
    eta: float
    pair_index: int
    pair_label: str
    r_outer: float
    r_outer_std: float
    n_tail_used: int


def outer_output_dir(base_dir: str = DEFAULT_OUTER_DIR) -> str:
    return os.path.abspath(base_dir)


def top_fraction_percent(top_fraction: float) -> int:
    pct = int(round(top_fraction * 100.0))
    if not (0 < pct <= 100):
        raise ValueError(f"top_fraction must map to 1..100 %, got {top_fraction}")
    return pct


def top_fraction_tag(top_fraction: float) -> str:
    return f"top{top_fraction_percent(top_fraction)}"


def top_count_tag(top_count: int) -> str:
    if int(top_count) < 1:
        raise ValueError(f"top_count must be >= 1, got {top_count}")
    return f"topn{int(top_count)}"


def outer_tag(
    top_fraction: float | None = None,
    top_count: int | None = None,
) -> str:
    """Filename tag: `topn{N}` for a fixed count, else `top{pct}` for a fraction."""
    if top_count is not None:
        return top_count_tag(top_count)
    if top_fraction is not None:
        return top_fraction_tag(top_fraction)
    raise ValueError("Either top_fraction or top_count must be provided")


def outer_dat_filename(
    stage: str,
    d: int,
    *,
    top_fraction: float | None = None,
    top_count: int | None = None,
) -> str:
    return f"rpatch_outer_{stage}_{outer_tag(top_fraction, top_count)}_D{d}.dat"


def outer_summary_basename(
    top_fraction: float | None = None,
    *,
    top_count: int | None = None,
) -> str:
    return f"rpatch_outer_{outer_tag(top_fraction, top_count)}_vs_D"


def write_outer_dat(result: OuterTrajectoryResult, out_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        f.write(
            f"# stage={result.stage} D={result.d} nc={result.nc} "
            f"epsilon={result.epsilon:g} eta={result.eta:g}\n"
        )
        f.write(
            f"# pair_index={result.pair_index} pair_label={result.pair_label}\n"
        )
        # Relative to the directory the analysis runs from, so the output
        # carries no machine-specific path.
        f.write(f"# gsd_path={os.path.relpath(result.gsd_path)}\n")
        if result.top_count is not None:
            f.write(f"# top_count={result.top_count}\n")
        else:
            f.write(f"# top_fraction={result.top_fraction:g}\n")
        f.write("# timestep frame_index tau r_outer n_patches n_top\n")
        for fr in result.frames:
            r_str = "nan" if np.isnan(fr.r_outer) else f"{fr.r_outer:g}"
            f.write(
                f"{fr.timestep} {fr.frame_index} {fr.tau:g} {r_str} "
                f"{fr.n_patches} {fr.n_top}\n"
            )
    return out_path


def parse_outer_dat(path: str) -> OuterTrajectoryResult:
    meta: dict[str, Any] = {
        "stage": "",
        "d": 0,
        "nc": 0,
        "epsilon": 0.0,
        "eta": 0.0,
        "pair_index": 0,
        "pair_label": "",
        "gsd_path": "",
        "top_fraction": None,
        "top_count": None,
    }
    frames: list[OuterFrameRow] = []

    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                body = s.lstrip("#").strip()
                if body.startswith("stage="):
                    for token in body.split():
                        if "=" not in token:
                            continue
                        key, val = token.split("=", 1)
                        if key == "stage":
                            meta["stage"] = val
                        elif key == "D":
                            meta["d"] = int(val)
                        elif key == "nc":
                            meta["nc"] = int(val)
                        elif key == "epsilon":
                            meta["epsilon"] = float(val)
                        elif key == "eta":
                            meta["eta"] = float(val)
                elif body.startswith("pair_index="):
                    for token in body.split():
                        if token.startswith("pair_index="):
                            meta["pair_index"] = int(token.split("=", 1)[1])
                        elif token.startswith("pair_label="):
                            meta["pair_label"] = token.split("=", 1)[1]
                elif body.startswith("gsd_path="):
                    meta["gsd_path"] = body.split("=", 1)[1]
                elif body.startswith("top_fraction="):
                    meta["top_fraction"] = float(body.split("=", 1)[1])
                elif body.startswith("top_count="):
                    meta["top_count"] = int(body.split("=", 1)[1])
                continue

            parts = s.split()
            if len(parts) < 6:
                continue
            frames.append(
                OuterFrameRow(
                    timestep=int(parts[0]),
                    frame_index=int(parts[1]),
                    tau=float(parts[2]),
                    r_outer=float(parts[3]),
                    n_patches=int(parts[4]),
                    n_top=int(parts[5]),
                )
            )

    top_count = None if meta["top_count"] is None else int(meta["top_count"])
    top_fraction = None if meta["top_fraction"] is None else float(meta["top_fraction"])
    if top_fraction is None and top_count is None:
        top_fraction = 0.1
    return OuterTrajectoryResult(
        d=int(meta["d"]),
        nc=int(meta["nc"]),
        epsilon=float(meta["epsilon"]),
        eta=float(meta["eta"]),
        stage=str(meta["stage"]),
        pair_index=int(meta["pair_index"]),
        pair_label=str(meta["pair_label"]),
        gsd_path=str(meta["gsd_path"]),
        top_fraction=top_fraction,
        frames=frames,
        top_count=top_count,
    )


def load_outer_results_from_dir(
    data_dir: str,
    stage: str,
    top_fraction: float | None = None,
    *,
    top_count: int | None = None,
) -> list[OuterTrajectoryResult]:
    tag = outer_tag(top_fraction, top_count)
    pat = re.compile(
        rf"^rpatch_outer_{re.escape(stage)}_{re.escape(tag)}_D(?P<d>\d+)\.dat$"
    )
    results: list[OuterTrajectoryResult] = []
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(data_dir)
    for name in sorted(os.listdir(data_dir)):
        if pat.match(name) is None:
            continue
        results.append(parse_outer_dat(os.path.join(data_dir, name)))
    if not results:
        raise FileNotFoundError(
            f"No rpatch_outer_{stage}_{tag}_D*.dat files under {data_dir}"
        )
    return sorted(results, key=lambda r: r.d)


def summarize_outer_tail(
    result: OuterTrajectoryResult,
    n_tail: int,
) -> OuterSummaryRow:
    values = np.asarray([fr.r_outer for fr in result.frames], dtype=np.float64)
    if values.size == 0:
        raise ValueError(f"No frames in {result.d}")
    n_use = min(n_tail, values.size)
    tail = values[-n_use:]
    finite = tail[np.isfinite(tail)]
    if finite.size == 0:
        r_outer = float("nan")
        r_std = float("nan")
    else:
        r_outer = float(np.mean(finite))
        r_std = float(np.sqrt(np.var(finite)))
    return OuterSummaryRow(
        d=result.d,
        nc=result.nc,
        epsilon=result.epsilon,
        eta=result.eta,
        pair_index=result.pair_index,
        pair_label=result.pair_label,
        r_outer=r_outer,
        r_outer_std=r_std,
        n_tail_used=n_use,
    )
