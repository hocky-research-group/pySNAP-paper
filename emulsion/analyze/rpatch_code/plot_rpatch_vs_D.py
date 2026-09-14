#!/usr/bin/env python3
"""Plot rpatch mean ring radius and Rg vs colloid diameter D (tail-frame summary)."""

from __future__ import annotations

import argparse
import os
import re
import sys
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_RPATCH_CODE = _SCRIPT_DIR
_NPATCH_CODE = os.path.join(_SCRIPT_DIR, "..", "npatch_code")
for _p in (_RPATCH_CODE, _NPATCH_CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from npatch_naming import VALID_D  # noqa: E402
from rpatch_naming import (  # noqa: E402
    parse_rpatch_dat,
    parse_rpatch_filename,
    rpatch_data_dir,
)

RPATCH_DIR_RE = re.compile(r"^rpatch_(?P<d>\d+)$")


@dataclass(frozen=True)
class SummaryRow:
    d: int
    nc: int
    epsilon: float
    eta: float
    pair_index: int
    pair_label: str
    r_mean: float
    r_std: float
    r_rg: float
    r_rg_std: float
    n_tail_used: int


def discover_d_values(results_dir: str, stage: str) -> list[int]:
    """Find D values with rpatch data under results_dir/rpatch_{D}/{stage}/."""
    d_values: list[int] = []
    if not os.path.isdir(results_dir):
        return d_values
    for name in sorted(os.listdir(results_dir)):
        m = RPATCH_DIR_RE.match(name)
        if m is None:
            continue
        d = int(m.group("d"))
        if d not in VALID_D:
            warnings.warn(f"Skipping unsupported D={d} in {results_dir}")
            continue
        data_dir = rpatch_data_dir(results_dir, d, stage)
        if os.path.isdir(data_dir):
            d_values.append(d)
    return sorted(d_values)


def list_rpatch_basenames(data_dir: str) -> list[str]:
    names: list[str] = []
    if not os.path.isdir(data_dir):
        return names
    for fname in os.listdir(data_dir):
        if not fname.endswith(".dat") or not fname.startswith("rpatch_nc"):
            continue
        if parse_rpatch_filename(os.path.join(data_dir, fname)) is None:
            continue
        names.append(fname)
    return sorted(names)


def summarize_file(
    parsed: dict[str, Any],
    n_tail: int,
) -> dict[str, Any] | None:
    """Pick the pair with largest tail-averaged mean radius in one .dat file."""
    mean_r = parsed["mean_radii"]
    rg_r = parsed["rg_radii"]
    if mean_r.size == 0:
        if parsed["outer_radii"].size > 0:
            raise ValueError(
                "legacy outer-radius format; rerun calculate_rpatch_batch.py"
            )
        return None

    n_frames = mean_r.shape[0]
    n_use = min(n_tail, n_frames)
    tail = mean_r[-n_use:]
    pair_means = np.nanmean(tail, axis=0)
    if not np.any(~np.isnan(pair_means)):
        return None

    j = int(np.nanargmax(pair_means))
    pairs = parsed["pairs"]
    pair_label = pairs[j]["label"] if j < len(pairs) else f"pair{j + 1}"
    r_rg = float("nan")
    r_rg_std = float("nan")
    if rg_r.size > 0:
        if rg_r.shape[1] <= j:
            raise ValueError(
                "rg_radii column count does not match mean_radii; "
                "rerun calculate_rpatch_batch.py with --overwrite"
            )
        rg_tail = rg_r[-n_use:, j]
        r_rg = float(np.nanmean(rg_tail))
        r_rg_std = float(np.sqrt(np.nanvar(rg_tail)))
    return {
        "pair_index": j + 1,
        "pair_label": pair_label,
        "r_mean": float(pair_means[j]),
        "r_std": float(np.sqrt(np.nanvar(tail[:, j]))),
        "r_rg": r_rg,
        "r_rg_std": r_rg_std,
        "n_tail_used": n_use,
    }


def collect_summary_rows(
    results_dir: str,
    stage: str,
    n_tail: int,
) -> list[SummaryRow]:
    rows: list[SummaryRow] = []
    for d in discover_d_values(results_dir, stage):
        data_dir = rpatch_data_dir(results_dir, d, stage)
        best: SummaryRow | None = None

        for bn in list_rpatch_basenames(data_dir):
            path = os.path.join(data_dir, bn)
            file_meta = parse_rpatch_filename(path)
            if file_meta is None:
                continue
            parsed = parse_rpatch_dat(path)
            try:
                summary = summarize_file(parsed, n_tail)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
            if summary is None:
                continue

            row = SummaryRow(
                d=d,
                nc=int(file_meta["nc"]),
                epsilon=float(file_meta["epsilon"]),
                eta=float(file_meta["eta"]),
                pair_index=int(summary["pair_index"]),
                pair_label=str(summary["pair_label"]),
                r_mean=float(summary["r_mean"]),
                r_std=float(summary["r_std"]),
                r_rg=float(summary["r_rg"]),
                r_rg_std=float(summary["r_rg_std"]),
                n_tail_used=int(summary["n_tail_used"]),
            )
            if best is None or row.r_mean > best.r_mean:
                best = row

        if best is None:
            warnings.warn(f"No plottable data for D={d} in {data_dir}")
            continue
        rows.append(best)

    return rows


def fit_sqrt_d_coefficient(
    d_vals: np.ndarray,
    y_vals: np.ndarray,
) -> float:
    """Least-squares fit y = c * sqrt(D) (through origin)."""
    x = np.sqrt(d_vals.astype(np.float64))
    y = y_vals.astype(np.float64)
    mask = ~np.isnan(y)
    x = x[mask]
    y = y[mask]
    if x.size == 0:
        raise ValueError("Cannot fit c*sqrt(D): no finite y values")
    denom = float(np.dot(x, x))
    if denom == 0.0:
        raise ValueError("Cannot fit c*sqrt(D): all D values are zero")
    return float(np.dot(x, y) / denom)


def write_summary_dat(
    rows: list[SummaryRow],
    out_path: str,
    *,
    stage: str,
    n_tail: int,
    metric: str,
    value_cols: tuple[str, str],
    fit_label: str | None = None,
    fit_c: float | None = None,
) -> str:
    n_tail_used = rows[0].n_tail_used if rows else n_tail
    with open(out_path, "w") as f:
        f.write(
            f"# stage={stage} n_tail_frames={n_tail} "
            f"n_tail_used={n_tail_used} "
            f"metric={metric}\n"
        )
        if fit_c is not None and fit_label is not None:
            f.write(f"# fit {fit_label} = c * sqrt(D), c = {fit_c:g}\n")
        f.write(
            f"# D nc epsilon eta pair_index pair_label {value_cols[0]} {value_cols[1]}\n"
        )
        for row in rows:
            y_val, y_std = getattr(row, value_cols[0]), getattr(row, value_cols[1])
            f.write(
                f"{row.d} {row.nc} {row.epsilon:g} {row.eta:g} "
                f"{row.pair_index} {row.pair_label} "
                f"{y_val:g} {y_std:g}\n"
            )
    return out_path


def plot_radius_vs_d(
    rows: list[SummaryRow],
    out_path: str,
    *,
    stage: str,
    n_tail: int,
    y_attr: str,
    yerr_attr: str,
    ylabel: str,
    title: str,
    fit_label: str,
    dpi: int = 300,
    show_fit: bool = True,
) -> str:
    import matplotlib.pyplot as plt

    if not rows:
        raise ValueError("No summary rows to plot")

    d_vals = np.array([row.d for row in rows], dtype=np.float64)
    y_vals = np.array([getattr(row, y_attr) for row in rows], dtype=np.float64)
    y_err = np.array([getattr(row, yerr_attr) for row in rows], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.errorbar(
        d_vals,
        y_vals,
        yerr=y_err,
        fmt="o-",
        capsize=4,
        linewidth=1.6,
        markersize=7,
        label="data",
    )
    if show_fit and d_vals.size >= 2 and np.any(~np.isnan(y_vals)):
        fit_c = fit_sqrt_d_coefficient(d_vals, y_vals)
        d_fit = np.linspace(float(np.min(d_vals)), float(np.max(d_vals)), 200)
        ax.plot(
            d_fit,
            fit_c * np.sqrt(d_fit),
            "--",
            linewidth=1.6,
            label=rf"$c\sqrt{{D}}$, $c={fit_c:.4g}$",
        )
    ax.set_xlabel(r"Colloid diameter $D$")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(sorted({row.d for row in rows}))
    if show_fit and d_vals.size >= 2 and np.any(~np.isnan(y_vals)):
        ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_rpatch_vs_d(
    rows: list[SummaryRow],
    out_path: str,
    *,
    stage: str,
    n_tail: int,
    dpi: int = 300,
    show_fit: bool = True,
) -> str:
    return plot_radius_vs_d(
        rows,
        out_path,
        stage=stage,
        n_tail=n_tail,
        y_attr="r_mean",
        yerr_attr="r_std",
        ylabel=r"Mean ring radius $\langle r_\perp \rangle$",
        title=rf"Patch ring radius vs $D$ (stage={stage}, last {n_tail} frames)",
        fit_label="r_mean",
        dpi=dpi,
        show_fit=show_fit,
    )


def plot_rpatch_rg_vs_d(
    rows: list[SummaryRow],
    out_path: str,
    *,
    stage: str,
    n_tail: int,
    dpi: int = 300,
    show_fit: bool = True,
) -> str:
    return plot_radius_vs_d(
        rows,
        out_path,
        stage=stage,
        n_tail=n_tail,
        y_attr="r_rg",
        yerr_attr="r_rg_std",
        ylabel=r"Radius of gyration $R_g$",
        title=rf"Patch ring $R_g$ vs $D$ (stage={stage}, last {n_tail} frames)",
        fit_label="R_g",
        dpi=dpi,
        show_fit=show_fit,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Plot rpatch mean ring radius and Rg vs colloid diameter D. "
            "For each D, picks the largest tail-averaged mean radius "
            "among all pairs and nc files, then reports mean/Rg for that pair."
        )
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="./results/rpatch",
        help="Root directory containing rpatch_{D}/ subdirs (default: ./results/rpatch)",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="prod1",
        help=f"Stage subdirectory under each rpatch_{{D}}/ (default: prod1)",
    )
    parser.add_argument(
        "--n-tail",
        type=int,
        default=50,
        help="Number of trailing frames for mean and std (default: 50)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for PNG and .dat (default: same as --results-dir)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Figure DPI (default: 300)",
    )
    parser.add_argument(
        "--no-fit",
        action="store_true",
        help="Do not overlay c*sqrt(D) least-squares fit",
    )
    args = parser.parse_args()

    if args.n_tail < 1:
        raise SystemExit("--n-tail must be at least 1")

    results_dir = os.path.abspath(args.results_dir)
    out_dir = os.path.abspath(args.out_dir or results_dir)
    os.makedirs(out_dir, exist_ok=True)

    rows = collect_summary_rows(results_dir, args.stage, args.n_tail)
    if not rows:
        raise SystemExit(
            f"No plottable rpatch data found under {results_dir}/rpatch_*/{args.stage}/"
        )

    d_vals = np.array([row.d for row in rows], dtype=np.float64)
    r_mean = np.array([row.r_mean for row in rows], dtype=np.float64)
    r_rg = np.array([row.r_rg for row in rows], dtype=np.float64)
    fit_c_mean = (
        fit_sqrt_d_coefficient(d_vals, r_mean)
        if not args.no_fit and d_vals.size >= 2
        else None
    )
    fit_c_rg = (
        fit_sqrt_d_coefficient(d_vals, r_rg)
        if not args.no_fit and d_vals.size >= 2 and np.any(~np.isnan(r_rg))
        else None
    )

    out_dat = os.path.join(out_dir, "rpatch_vs_D.dat")
    write_summary_dat(
        rows,
        out_dat,
        stage=args.stage,
        n_tail=args.n_tail,
        metric="cylindrical_radius_mean_std_tail",
        value_cols=("r_mean", "r_std"),
        fit_label="r_mean",
        fit_c=fit_c_mean,
    )
    print(f"Wrote {out_dat}")
    if fit_c_mean is not None:
        print(f"Fit r_mean = c * sqrt(D), c = {fit_c_mean:g}")

    out_png = os.path.join(out_dir, "rpatch_vs_D.png")
    plot_rpatch_vs_d(
        rows,
        out_png,
        stage=args.stage,
        n_tail=args.n_tail,
        dpi=args.dpi,
        show_fit=not args.no_fit,
    )
    print(f"Wrote {out_png}")

    if not np.any(~np.isnan(r_rg)):
        raise SystemExit(
            "No radius-of-gyration data found; "
            "rerun calculate_rpatch_batch.py with --overwrite"
        )

    out_rg_dat = os.path.join(out_dir, "rpatch_rg_vs_D.dat")
    write_summary_dat(
        rows,
        out_rg_dat,
        stage=args.stage,
        n_tail=args.n_tail,
        metric="cylindrical_radius_rg_tail",
        value_cols=("r_rg", "r_rg_std"),
        fit_label="R_g",
        fit_c=fit_c_rg,
    )
    print(f"Wrote {out_rg_dat}")
    if fit_c_rg is not None:
        print(f"Fit R_g = c * sqrt(D), c = {fit_c_rg:g}")

    out_rg_png = os.path.join(out_dir, "rpatch_rg_vs_D.png")
    plot_rpatch_rg_vs_d(
        rows,
        out_rg_png,
        stage=args.stage,
        n_tail=args.n_tail,
        dpi=args.dpi,
        show_fit=not args.no_fit,
    )
    print(f"Wrote {out_rg_png}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
