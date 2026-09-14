#!/usr/bin/env python3
"""Compute normalized time autocorrelation of r_mean and R_g from rpatch .dat files."""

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
_NPATCH_DIR = os.path.join(_SCRIPT_DIR, "..", "npatch_code")
if _NPATCH_DIR not in sys.path:
    sys.path.insert(0, _NPATCH_DIR)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from npatch_naming import VALID_D  # noqa: E402
from rpatch_naming import (  # noqa: E402
    parse_rpatch_dat,
    parse_rpatch_filename,
    rpatch_data_dir,
)

RPATCH_DIR_RE = re.compile(r"^rpatch_(?P<d>\d+)$")
TAU_SCALE = 2000.0


@dataclass(frozen=True)
class AutocorrSelection:
    d: int
    nc: int
    epsilon: float
    eta: float
    pair_index: int
    pair_label: str
    pair_col: int
    source_path: str
    n_frames_used: int
    n_tail_pair_select: int
    delta_step: int


@dataclass(frozen=True)
class AutocorrResult:
    selection: AutocorrSelection
    lag_frames: np.ndarray
    lag_step: np.ndarray
    lag_tau: np.ndarray
    c_r_mean: np.ndarray
    c_r_rg: np.ndarray
    tau_int_r_mean: float
    tau_int_r_rg: float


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
        "pair_col": j,
        "pair_label": pair_label,
        "r_mean": float(pair_means[j]),
        "r_std": float(np.sqrt(np.nanvar(tail[:, j]))),
        "r_rg": r_rg,
        "r_rg_std": r_rg_std,
        "n_tail_used": n_use,
    }


def select_best_per_d(
    results_dir: str,
    stage: str,
    n_tail: int,
) -> list[tuple[AutocorrSelection, dict[str, Any]]]:
    """For each D, pick the best file+pair and return selection plus parsed data."""
    selections: list[tuple[AutocorrSelection, dict[str, Any]]] = []

    for d in discover_d_values(results_dir, stage):
        data_dir = rpatch_data_dir(results_dir, d, stage)
        best_summary: dict[str, Any] | None = None
        best_meta: dict[str, Any] | None = None
        best_path: str | None = None
        best_parsed: dict[str, Any] | None = None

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

            if best_summary is None or summary["r_mean"] > best_summary["r_mean"]:
                best_summary = summary
                best_meta = file_meta
                best_path = path
                best_parsed = parsed

        if best_summary is None or best_meta is None or best_path is None:
            warnings.warn(f"No plottable data for D={d} in {data_dir}")
            continue
        if best_parsed is None:
            continue

        steps = best_parsed["steps"]
        if steps.size >= 2:
            delta_step = int(steps[1] - steps[0])
        elif steps.size == 1:
            delta_step = 0
        else:
            delta_step = 0

        selection = AutocorrSelection(
            d=d,
            nc=int(best_meta["nc"]),
            epsilon=float(best_meta["epsilon"]),
            eta=float(best_meta["eta"]),
            pair_index=int(best_summary["pair_index"]),
            pair_label=str(best_summary["pair_label"]),
            pair_col=int(best_summary["pair_col"]),
            source_path=best_path,
            n_frames_used=0,
            n_tail_pair_select=int(best_summary["n_tail_used"]),
            delta_step=delta_step,
        )
        selections.append((selection, best_parsed))

    return selections


def normalized_autocorr(
    x: np.ndarray,
    *,
    max_lag: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (lags_in_frames, C) with C[0] == 1."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    x = x - x.mean()
    var = float(np.dot(x, x))
    if var == 0.0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    full = np.correlate(x, x, mode="full")
    ac = full[x.size - 1 :] / var
    lags = np.arange(ac.size, dtype=np.int64)
    if max_lag is not None:
        lags = lags[: max_lag + 1]
        ac = ac[: max_lag + 1]
    return lags, ac


def integral_timescale(lag_tau: np.ndarray, c: np.ndarray) -> float:
    """Estimate integral timescale as sum(C * d_tau) with trapezoidal rule."""
    if lag_tau.size < 2 or c.size < 2:
        return float("nan")
    return float(np.trapz(c, lag_tau))


def extract_series(
    parsed: dict[str, Any],
    pair_col: int,
    last_n_frames: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (r_mean, r_rg) time series for one pair column."""
    mean_r = parsed["mean_radii"]
    rg_r = parsed["rg_radii"]
    if mean_r.size == 0:
        raise ValueError("no mean_radii data in parsed file")
    if rg_r.size == 0:
        raise ValueError(
            "no rg_radii data; rerun calculate_rpatch_batch.py with --overwrite"
        )
    if pair_col >= mean_r.shape[1]:
        raise ValueError(f"pair column {pair_col} out of range")

    r_mean = mean_r[:, pair_col].copy()
    r_rg = rg_r[:, pair_col].copy()

    if last_n_frames is not None:
        n_use = min(last_n_frames, r_mean.size)
        r_mean = r_mean[-n_use:]
        r_rg = r_rg[-n_use:]

    mask = np.isfinite(r_mean) & np.isfinite(r_rg)
    return r_mean[mask], r_rg[mask]


def compute_autocorr_for_selection(
    selection: AutocorrSelection,
    parsed: dict[str, Any],
    *,
    last_n_frames: int | None,
    max_lag: int | None,
) -> AutocorrResult:
    r_mean, r_rg = extract_series(parsed, selection.pair_col, last_n_frames)
    n_frames_used = r_mean.size
    if n_frames_used < 2:
        raise ValueError(
            f"D={selection.d}: fewer than 2 finite frames after filtering"
        )

    lag_frames_rm, c_rm = normalized_autocorr(r_mean, max_lag=max_lag)
    lag_frames_rg, c_rg = normalized_autocorr(r_rg, max_lag=max_lag)

    n_lag = min(lag_frames_rm.size, lag_frames_rg.size)
    lag_frames = lag_frames_rm[:n_lag]
    c_rm = c_rm[:n_lag]
    c_rg = c_rg[:n_lag]

    delta_step = selection.delta_step
    lag_step = lag_frames.astype(np.float64) * float(delta_step)
    lag_tau = lag_step / TAU_SCALE

    sel = AutocorrSelection(
        d=selection.d,
        nc=selection.nc,
        epsilon=selection.epsilon,
        eta=selection.eta,
        pair_index=selection.pair_index,
        pair_label=selection.pair_label,
        pair_col=selection.pair_col,
        source_path=selection.source_path,
        n_frames_used=n_frames_used,
        n_tail_pair_select=selection.n_tail_pair_select,
        delta_step=delta_step,
    )

    return AutocorrResult(
        selection=sel,
        lag_frames=lag_frames,
        lag_step=lag_step,
        lag_tau=lag_tau,
        c_r_mean=c_rm,
        c_r_rg=c_rg,
        tau_int_r_mean=integral_timescale(lag_tau, c_rm),
        tau_int_r_rg=integral_timescale(lag_tau, c_rg),
    )


def write_per_d_dat(result: AutocorrResult, out_path: str, *, stage: str) -> str:
    sel = result.selection
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        f.write(
            f"# stage={stage} D={sel.d} nc={sel.nc} "
            f"epsilon={sel.epsilon:g} eta={sel.eta:g}\n"
        )
        f.write(
            f"# pair_index={sel.pair_index} pair_label={sel.pair_label}\n"
        )
        f.write(
            f"# source={sel.source_path}\n"
        )
        f.write(
            f"# n_frames_used={sel.n_frames_used} "
            f"n_tail_pair_select={sel.n_tail_pair_select} "
            f"delta_step={sel.delta_step}\n"
        )
        f.write(
            f"# tau_int_r_mean={result.tau_int_r_mean:g} "
            f"tau_int_r_rg={result.tau_int_r_rg:g}\n"
        )
        f.write("# lag_frames lag_step lag_tau C_r_mean C_R_g\n")
        for lf, ls, lt, crm, crg in zip(
            result.lag_frames,
            result.lag_step,
            result.lag_tau,
            result.c_r_mean,
            result.c_r_rg,
        ):
            f.write(f"{lf} {ls:g} {lt:g} {crm:g} {crg:g}\n")
    return out_path


def write_summary_dat(
    results: list[AutocorrResult],
    out_path: str,
    *,
    stage: str,
    n_tail: int,
    last_n_frames: int | None,
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        f.write(f"# stage={stage} n_tail_pair_select={n_tail}\n")
        if last_n_frames is not None:
            f.write(f"# last_n_frames={last_n_frames}\n")
        f.write(
            "# D nc epsilon eta pair_index pair_label n_frames_used "
            "tau_int_r_mean tau_int_r_rg source\n"
        )
        for res in results:
            sel = res.selection
            f.write(
                f"{sel.d} {sel.nc} {sel.epsilon:g} {sel.eta:g} "
                f"{sel.pair_index} {sel.pair_label} {sel.n_frames_used} "
                f"{res.tau_int_r_mean:g} {res.tau_int_r_rg:g} {sel.source_path}\n"
            )
    return out_path


def plot_autocorr(
    results: list[AutocorrResult],
    out_path: str,
    *,
    stage: str,
    dpi: int = 300,
) -> str:
    import matplotlib.pyplot as plt

    if not results:
        raise ValueError("No autocorrelation results to plot")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), sharex=True)

    for res in results:
        sel = res.selection
        label = rf"$D={sel.d}$, {sel.pair_label}"
        axes[0].plot(res.lag_tau, res.c_r_mean, linewidth=1.4, label=label)
        axes[1].plot(res.lag_tau, res.c_r_rg, linewidth=1.4, label=label)

    axes[0].set_ylabel(r"$C_{r_\mathrm{mean}}(\tau)$")
    axes[0].set_title(rf"$r_\mathrm{{mean}}$ autocorrelation (stage={stage})")
    axes[1].set_ylabel(r"$C_{R_g}(\tau)$")
    axes[1].set_title(rf"$R_g$ autocorrelation (stage={stage})")
    for ax in axes:
        ax.set_xlabel(r"Lag $\tau$")
        ax.axhline(0.0, color="0.7", linewidth=0.8, linestyle="--")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compute normalized time autocorrelation of r_mean and R_g "
            "from rpatch .dat time series.\n"
            "For each D, selects the same best pair as plot_rpatch_vs_D.py "
            "(largest tail-averaged r_mean among all nc files)."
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
        help="Stage subdirectory under each rpatch_{D}/ (default: prod1)",
    )
    parser.add_argument(
        "--last-n-frames",
        type=int,
        default=None,
        help="Use only the last N frames for autocorrelation (default: all frames)",
    )
    parser.add_argument(
        "--max-lag",
        type=int,
        default=None,
        help="Maximum lag in frames (default: all lags)",
    )
    parser.add_argument(
        "--n-tail",
        type=int,
        default=50,
        help="Trailing frames for pair selection only (default: 50)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory (default: same as --results-dir)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Write comparison PNG of C_r_mean and C_R_g vs lag_tau",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Figure DPI when --plot is set (default: 300)",
    )
    args = parser.parse_args()

    if args.n_tail < 1:
        raise SystemExit("--n-tail must be at least 1")
    if args.last_n_frames is not None and args.last_n_frames < 2:
        raise SystemExit("--last-n-frames must be at least 2")
    if args.max_lag is not None and args.max_lag < 0:
        raise SystemExit("--max-lag must be non-negative")

    results_dir = os.path.abspath(args.results_dir)
    out_dir = os.path.abspath(args.out_dir or results_dir)
    os.makedirs(out_dir, exist_ok=True)

    selections = select_best_per_d(results_dir, args.stage, args.n_tail)
    if not selections:
        raise SystemExit(f"No rpatch data found under {results_dir} stage={args.stage}")

    autocorr_results: list[AutocorrResult] = []
    for selection, parsed in selections:
        result = compute_autocorr_for_selection(
            selection,
            parsed,
            last_n_frames=args.last_n_frames,
            max_lag=args.max_lag,
        )
        autocorr_results.append(result)

        per_d_path = os.path.join(
            out_dir, f"rpatch_autocorr_{args.stage}_D{selection.d}.dat"
        )
        write_per_d_dat(result, per_d_path, stage=args.stage)
        print(f"Wrote {per_d_path}")

    summary_path = os.path.join(out_dir, f"rpatch_autocorr_{args.stage}_summary.dat")
    write_summary_dat(
        autocorr_results,
        summary_path,
        stage=args.stage,
        n_tail=args.n_tail,
        last_n_frames=args.last_n_frames,
    )
    print(f"Wrote {summary_path}")

    if args.plot:
        plot_path = os.path.join(out_dir, f"rpatch_autocorr_{args.stage}.png")
        plot_autocorr(
            autocorr_results,
            plot_path,
            stage=args.stage,
            dpi=args.dpi,
        )
        print(f"Wrote {plot_path}")

    for res in autocorr_results:
        sel = res.selection
        c0_rm = float(res.c_r_mean[0]) if res.c_r_mean.size else float("nan")
        c0_rg = float(res.c_r_rg[0]) if res.c_r_rg.size else float("nan")
        print(
            f"D={sel.d} pair={sel.pair_label} "
            f"n_frames={sel.n_frames_used} "
            f"C_r_mean[0]={c0_rm:.6g} C_R_g[0]={c0_rg:.6g} "
            f"tau_int_r_mean={res.tau_int_r_mean:.4g} "
            f"tau_int_r_rg={res.tau_int_r_rg:.4g}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
