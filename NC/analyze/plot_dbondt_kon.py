"""
Figure 1 -- fraction of dynamic (RXNAB) bonds vs simulation time.

One figure per epsilon, one curve per kon, in the style of
../../tPNC5/analyze/dbondt_code/plot_dbondt_batch.py (x-axis = time/tau,
measured from the start of production).

The fraction is n_RXNAB / (N_NC * 6 / 2) = n_RXNAB / 6000, i.e. 1.0 means every
patchA arm in the system is paired.

Reads the .npz caches written by extract_traj.py.

Usage:  python plot_dbondt_kon.py [--logx] [--outdir DIR]
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spoint_config import (
    FS_ANNOT,
    FS_LABEL,
    FS_LEGEND,
    FS_TICK,
    filter_spoints,
    kon_color,
    parse_value_list,
    EQUIL_STEPS,
    MAX_DYNAMIC_BONDS,
    RESULTS_DIR,
    TAU,
    cache_path,
    discover_spoints,
    fmt_num,
)

plt.rc("xtick", labelsize=FS_TICK)
plt.rc("ytick", labelsize=FS_TICK)
# TrueType rather than matplotlib's default Type 3, which many journals
# and some PDF viewers reject
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42



def load_series(sp):
    """(time/tau, fraction of arms bonded), time measured from prod start."""
    c = cache_path(sp)
    if not c.exists():
        return None
    d = np.load(c)
    t_tau = (d["steps"].astype(np.float64) - EQUIL_STEPS) / float(TAU)
    frac = d["n_dynamic"].astype(np.float64) / float(MAX_DYNAMIC_BONDS)
    return t_tau, frac


def plot_one(eps, runs, tmin, tmax, logx, outdir, ext="png", kon_all=(),
             no_legend=False):
    fig, ax = plt.subplots(figsize=(7.0, 5.5))

    for kon, (t_tau, frac) in sorted(runs, key=lambda r: r[0]):
        ax.plot(
            t_tau,
            frac,
            "-",
            linewidth=1.6,
            color=kon_color(kon, kon_all),
            alpha=0.9,
            label=rf"$k_{{on}} = {fmt_num(kon)}$",
        )

    ax.axhline(1.0, color="k", ls=":", lw=1.2)
    ax.set_xlabel(r"Time / $\tau$", fontsize=FS_LABEL)
    ax.set_ylabel("Fraction of dynamic bonds", fontsize=FS_LABEL)
    if logx:
        ax.set_xscale("log")
        ax.set_xlim(max(tmin, 1.0), tmax)
    else:
        ax.set_xlim(0, tmax)
        ax.xaxis.set_major_locator(MultipleLocator(20000))
    ax.set_ylim(0, 1.06)
    ax.grid(True, alpha=0.3, which="both")
    if not no_legend:
        ax.legend(fontsize=FS_LEGEND, frameon=False, loc="lower right")

    plt.tight_layout()
    out = Path(outdir) / (
        f"dbondt_kon_eps{fmt_num(eps)}" + ("_logx" if logx else "") + f".{ext}"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description="NC5 dynamic bond fraction vs time, per kon")
    ap.add_argument("--logx", action="store_true", help="log-scale the time axis")
    ap.add_argument("--format", dest="fmt", default="png",
                    choices=["png", "pdf", "svg"],
                    help="output file format")
    ap.add_argument("--epsilon", type=float, default=None,
                    help="only plot this epsilon (default: all)")
    ap.add_argument("--no-legend", action="store_true",
                    help="omit the legend (e.g. when one panel carries it for the set)")
    ap.add_argument("--kon", type=str, default=None,
                    help="only plot these kon values, e.g. '2,10,50' (default: all)")
    ap.add_argument("--outdir", type=str, default=str(RESULTS_DIR))
    args = ap.parse_args()

    data = {}
    kon_want = parse_value_list(args.kon)
    for sp in filter_spoints(discover_spoints(), kon=kon_want):
        s = load_series(sp)
        if s is None:
            print(f"  missing cache for {sp['folder']} -- run extract_traj.py first")
            continue
        data.setdefault(sp["epsilon"], []).append((sp["kon"], s))

    if not data:
        raise SystemExit("No cached data found. Run extract_traj.py first.")

    # Select which epsilon to draw WITHOUT dropping the others from `data`:
    # axis limits below are computed over every run so that a figure made with
    # --epsilon has the same axes as the full set and the two can be placed
    # side by side.
    # colours are ranked within the kon actually plotted, so a 3-curve
    # subset still reads low->high as blue/green/red
    kon_all = sorted({k for runs in data.values() for k, _ in runs})
    eps_list = sorted(data.keys(), reverse=True)
    if args.epsilon is not None:
        eps_list = [e for e in eps_list if abs(e - args.epsilon) < 1e-9]
        if not eps_list:
            raise SystemExit(f"no data for epsilon = {args.epsilon}")

    # common axis limits so the separate figures stay comparable
    tmax = max(np.max(s[0]) for runs in data.values() for _, s in runs)
    tmin = min(np.min(s[0]) for runs in data.values() for _, s in runs)

    for eps in eps_list:     # 10 then 8
        out = plot_one(eps, data[eps], tmin, tmax, args.logx, args.outdir,
                       args.fmt, kon_all, args.no_legend)
        print(f"Saved: {out}")

    print("\nPlateau (mean of last 100 frames):")
    for eps in eps_list:
        for kon, (t_tau, frac) in sorted(data[eps], key=lambda r: r[0]):
            f = float(np.mean(frac[-100:]))
            print(
                f"  epsilon={fmt_num(eps):>3s} kon={fmt_num(kon):>4s} : "
                f"fraction {f:.3f}  ({f * MAX_DYNAMIC_BONDS:.0f} of {MAX_DYNAMIC_BONDS} bonds)"
            )


if __name__ == "__main__":
    main()
