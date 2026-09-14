#!/usr/bin/env python3
"""Plot tail-averaged outer radius vs colloid diameter D."""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_RPATCH_CODE = _SCRIPT_DIR
if _RPATCH_CODE not in sys.path:
    sys.path.insert(0, _RPATCH_CODE)

from plot_rpatch_vs_D import fit_sqrt_d_coefficient  # noqa: E402
from rpatch_outer_io import (  # noqa: E402
    DEFAULT_OUTER_DIR,
    OuterSummaryRow,
    load_outer_results_from_dir,
    outer_output_dir,
    outer_summary_basename,
    summarize_outer_tail,
)


def _top_selection_str(
    top_fraction: float | None,
    top_count: int | None,
) -> str:
    """Human-readable description of the outer-radius selection mode."""
    if top_count is not None:
        return f"top {top_count} particles"
    return f"top {100 * (top_fraction or 0.0):g}%"


def write_summary_dat(
    rows: list[OuterSummaryRow],
    out_path: str,
    *,
    stage: str,
    n_tail: int,
    top_fraction: float | None,
    top_count: int | None = None,
    fit_c: float | None = None,
) -> str:
    n_tail_used = rows[0].n_tail_used if rows else n_tail
    top_token = (
        f"top_count={top_count}"
        if top_count is not None
        else f"top_fraction={top_fraction:g}"
    )
    with open(out_path, "w") as f:
        f.write(
            f"# stage={stage} n_tail_frames={n_tail} n_tail_used={n_tail_used} "
            f"{top_token}\n"
        )
        if fit_c is not None:
            f.write(f"# fit r_outer = c * sqrt(D), c = {fit_c:g}\n")
        f.write("# D nc epsilon eta pair_index pair_label r_outer r_outer_std\n")
        for row in rows:
            f.write(
                f"{row.d} {row.nc} {row.epsilon:g} {row.eta:g} "
                f"{row.pair_index} {row.pair_label} "
                f"{row.r_outer:g} {row.r_outer_std:g}\n"
            )
    return out_path


def plot_outer_vs_d(
    rows: list[OuterSummaryRow],
    out_path: str,
    *,
    stage: str,
    n_tail: int,
    top_fraction: float | None,
    top_count: int | None = None,
    dpi: int = 300,
    show_fit: bool = True,
    vs_sqrtd: bool = False,
    show_title: bool = True,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> str:
    import matplotlib.pyplot as plt

    if not rows:
        raise ValueError("No summary rows to plot")

    d_vals = np.array([row.d for row in rows], dtype=np.float64)
    y_vals = np.array([row.r_outer for row in rows], dtype=np.float64)
    y_err = np.array([row.r_outer_std for row in rows], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    x_vals = np.sqrt(d_vals) if vs_sqrtd else d_vals
    ax.errorbar(
        x_vals,
        y_vals,
        yerr=y_err,
        fmt="o",
        capsize=4,
        markersize=7,
        label="data",
    )
    if show_fit and d_vals.size >= 2 and np.any(~np.isnan(y_vals)):
        fit_c = fit_sqrt_d_coefficient(d_vals, y_vals)
        # coefficient of determination of the c*sqrt(D) fit
        y_hat = fit_c * np.sqrt(d_vals)
        ss_res = float(np.sum((y_vals - y_hat) ** 2))
        ss_tot = float(np.sum((y_vals - np.mean(y_vals)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        # fit line: extend to the requested xlim so it spans the axes
        d_max = float(np.max(d_vals))
        if xlim is not None:
            d_max = max(d_max, (xlim[1] ** 2) if vs_sqrtd else xlim[1])
        d_fit = np.linspace(0.0, d_max, 200)
        x_fit = np.sqrt(d_fit) if vs_sqrtd else d_fit
        ax.plot(
            x_fit,
            fit_c * np.sqrt(d_fit),
            "--",
            linewidth=1.6,
            label=rf"${fit_c:.3g}\sqrt{{D}}$, $R^2={r2:.2f}$",
        )
    ax.set_xlabel(
        r"$\sqrt{D}\,/\,\sigma^{1/2}$" if vs_sqrtd else r"$D\,/\,\sigma$",
        fontsize=15,
    )
    ax.set_ylabel(r"Outer radius $r_{o}/\sigma$", fontsize=15)
    if show_title:
        sel = _top_selection_str(top_fraction, top_count)
        ax.set_title(
            rf"Outer radius vs $D$ (stage={stage}, {sel} "
            rf"$r_\mathrm{{patch}}$, last {n_tail} frames)"
        )
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", frameon=False, fontsize=13)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Plot tail-averaged outer radius vs D from "
            "calculate_rpatch_outer_batch.py output."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help=(
            f"Directory with rpatch_outer_*_topNN_D*.dat files "
            f"(default: {DEFAULT_OUTER_DIR})"
        ),
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="prod1",
        help="Stage tag in outer-radius filenames (default: prod1)",
    )
    parser.add_argument(
        "--top-fraction",
        type=float,
        default=0.1,
        help="Top fraction used in input filenames (default: 0.1 = top10)",
    )
    parser.add_argument(
        "--top-count",
        type=int,
        default=None,
        help=(
            "Fixed particle count used in input filenames (e.g. --top-count 5 "
            "reads topn5 files). Overrides --top-fraction when set."
        ),
    )
    parser.add_argument(
        "--n-tail",
        type=int,
        default=50,
        help="Number of trailing frames to average (default: 50)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="./results/rpatch",
        help="Output directory for summary .dat and PNG (default: ./results/rpatch)",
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
    parser.add_argument(
        "--vs-sqrtd",
        action="store_true",
        help="Plot outer radius against sqrt(D) instead of D (c*sqrt(D) fit is a line through origin)",
    )
    parser.add_argument(
        "--no-title",
        action="store_true",
        help="Do not draw a plot title",
    )
    parser.add_argument(
        "--xlim",
        type=float,
        nargs=2,
        default=None,
        metavar=("MIN", "MAX"),
        help="x-axis limits, e.g. --xlim 5 15",
    )
    parser.add_argument(
        "--ylim",
        type=float,
        nargs=2,
        default=None,
        metavar=("MIN", "MAX"),
        help="y-axis limits, e.g. --ylim 6 22",
    )
    parser.add_argument(
        "--format",
        choices=("png", "pdf", "both"),
        default="png",
        help="Output figure format (default: png)",
    )
    args = parser.parse_args()

    if args.n_tail < 1:
        raise SystemExit("--n-tail must be at least 1")
    use_count = args.top_count is not None
    if use_count:
        if args.top_count < 1:
            raise SystemExit("--top-count must be at least 1")
        load_fraction = None
        load_count = args.top_count
    else:
        if not (0.0 < args.top_fraction <= 1.0):
            raise SystemExit("--top-fraction must be in (0, 1]")
        load_fraction = args.top_fraction
        load_count = None

    data_dir = outer_output_dir(args.data_dir or DEFAULT_OUTER_DIR)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    results = load_outer_results_from_dir(
        data_dir, args.stage, load_fraction, top_count=load_count
    )
    rows = [summarize_outer_tail(res, args.n_tail) for res in results]
    top_fraction = results[0].top_fraction
    top_count = results[0].top_count
    out_base = outer_summary_basename(top_fraction, top_count=top_count)

    d_vals = np.array([row.d for row in rows], dtype=np.float64)
    y_vals = np.array([row.r_outer for row in rows], dtype=np.float64)
    fit_c = (
        fit_sqrt_d_coefficient(d_vals, y_vals)
        if not args.no_fit and d_vals.size >= 2 and np.any(~np.isnan(y_vals))
        else None
    )

    out_dat = os.path.join(out_dir, f"{out_base}.dat")
    write_summary_dat(
        rows,
        out_dat,
        stage=args.stage,
        n_tail=args.n_tail,
        top_fraction=top_fraction,
        top_count=top_count,
        fit_c=fit_c,
    )
    print(f"Wrote {out_dat}")
    if fit_c is not None:
        print(f"Fit r_outer = c * sqrt(D), c = {fit_c:g}")

    exts = ("png", "pdf") if args.format == "both" else (args.format,)
    for ext in exts:
        out_fig = os.path.join(out_dir, f"{out_base}.{ext}")
        plot_outer_vs_d(
            rows,
            out_fig,
            stage=args.stage,
            n_tail=args.n_tail,
            top_fraction=top_fraction,
            top_count=top_count,
            dpi=args.dpi,
            show_fit=not args.no_fit,
            vs_sqrtd=args.vs_sqrtd,
            show_title=not args.no_title,
            xlim=tuple(args.xlim) if args.xlim is not None else None,
            ylim=tuple(args.ylim) if args.ylim is not None else None,
        )
        print(f"Wrote {out_fig}")

    for row in rows:
        print(
            f"D={row.d} pair={row.pair_label} "
            f"r_outer={row.r_outer:g} +/- {row.r_outer_std:g}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
