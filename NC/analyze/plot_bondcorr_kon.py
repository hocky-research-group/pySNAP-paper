"""
Bond correlation function C(t) for the NC5 RXNAB (patchA-patchA) bonds.

Adapted from ../../20NCligand/analyze/bondcorr_code/calculate_bondcorr_core.py.
That system had two bond classes (tPEGA-tPEGB and tPEGA-NC) and identified a
bond by frozenset(patch_i, patch_j); NC5 has no tPEG, so there is a single
patchA-patchA class.

C(t) is the fraction of the patch-patch bonds present at a reference time that
are still present (or present again) a time t later, averaged over many
reference times.

Because a pair that breaks and later reforms still counts, this measures bond
PERSISTENCE rather than continuous lifetime -- it is the INTERMITTENT
correlation function, the same quantity as Eq. 9 of Kwon, Wilcoxson, Milliron &
Truskett, J. Chem. Phys. 157, 184902 (2022), whose decay time is their tau_c.

Two pair-identity levels are available:
  --pair-level patch  (default)  a bond is a pair of patchA particles, as in
                                 the 20NCligand reference code
  --pair-level nc                a bond is a pair of NANOCOLLOIDS (patch // 7),
                                 which is the paper's colloid-colloid
                                 definition and the one to use when comparing
                                 tau_c against tau_alpha

Two changes from the reference implementation, for consistency with the Fs and
MSD analysis in this directory:
  * C(t) is averaged over many time origins inside the same steady-state window
    (frames 1200-1599) rather than using the single first frame as t0;
  * lags sit on the same log-spaced grid (`log_spaced_lags`).

Usage:
  python plot_bondcorr_kon.py [--pair-level patch|nc] [--start-frame 1200]
                              [--max-origins 100] [--outdir DIR]
"""

import argparse
import sys
from pathlib import Path

import gsd.hoomd
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spoint_config import (
    FS_ANNOT,
    FS_LABEL,
    FS_LEGEND,
    FS_TICK,
    filter_spoints,
    kon_color,
    parse_value_list,
    NC_BEADS,
    RESULTS_DIR,
    TAU,
    discover_spoints,
    fmt_num,
)
from plot_fskt_kon import log_spaced_lags          # identical lag grid to Fs/MSD

plt.rc("xtick", labelsize=FS_TICK)
plt.rc("ytick", labelsize=FS_TICK)
# TrueType rather than matplotlib's default Type 3, which many journals
# and some PDF viewers reject
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

BOND_TYPE_NAME = "RXNAB"


def read_bond_pairs(traj_file, start_frame, end_frame, pair_level="patch"):
    """
    Per-frame sorted arrays of unique bond-pair ids over [start_frame, end_frame).

    A pair id is min*N + max of the two endpoint indices, so it is a single
    integer that survives set intersection.  At the 'nc' level the endpoints are
    first mapped patch -> nanocolloid (index // NC_BEADS) and intra-NC bonds
    (both arms on the same colloid) are dropped, matching the colloid-colloid
    definition of a bond.
    """
    frames = []
    with gsd.hoomd.open(str(traj_file), "r") as traj:
        n_total = len(traj)
        end_frame = n_total if end_frame is None else min(end_frame, n_total)
        s0 = traj[start_frame]
        btypes = list(s0.bonds.types)
        if BOND_TYPE_NAME not in btypes:
            raise ValueError(f"no {BOND_TYPE_NAME} in bond types {btypes}")
        rx = btypes.index(BOND_TYPE_NAME)
        n_part = int(s0.particles.N)

        for fi in range(start_frame, end_frame):
            snap = traj[fi]
            g = np.asarray(snap.bonds.group, dtype=np.int64)
            g = g[np.asarray(snap.bonds.typeid, dtype=np.int64) == rx]
            if g.size == 0:
                frames.append(np.empty(0, dtype=np.int64))
                continue
            a, b = g[:, 0], g[:, 1]
            if pair_level == "nc":
                a, b = a // NC_BEADS, b // NC_BEADS
                keep = a != b                      # drop intra-colloid bonds
                a, b = a[keep], b[keep]
                stride = n_part // NC_BEADS + 1
            else:
                stride = n_part
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            frames.append(np.unique(lo * stride + hi))
    return frames


def bond_correlation(frames, max_origins=100, n_lag_points=60):
    """Multi-origin intermittent bond correlation C(t) on a log-spaced lag grid."""
    n_win = len(frames)
    if n_win < 3:
        raise ValueError("analysis window too short")
    lags = log_spaced_lags(n_win - 1, n_lag_points)

    c = np.zeros(len(lags))
    n_origins = np.zeros(len(lags), dtype=np.int64)
    for i, lag in enumerate(lags):
        n_avail = n_win - lag
        stride = max(1, int(np.ceil(n_avail / max_origins)))
        t0s = np.arange(0, n_avail, stride)
        num = den = 0
        for t0 in t0s:
            a, b = frames[t0], frames[t0 + lag]
            if a.size == 0:
                continue
            num += np.intersect1d(a, b, assume_unique=True).size
            den += a.size
        c[i] = num / den if den else np.nan
        n_origins[i] = len(t0s)
    return {"lags_frames": lags, "C": c, "n_origins": n_origins}


def fit_stretched(t, c, lo=0.03, hi=0.97):
    """
    Fit C(t) = exp[-(t/tau_c)^beta], the paper's Eq. 9 form.

    Linearised as ln(-ln C) = beta*ln t - beta*ln tau_c over the points where C
    is well inside (0,1).  Returns (tau_c, beta) or (None, None) when the decay
    is not resolved inside the window.
    """
    m = np.isfinite(c) & (c > lo) & (c < hi)
    if m.sum() < 3:
        return None, None
    y = np.log(-np.log(c[m]))
    x = np.log(t[m])
    beta, intercept = np.polyfit(x, y, 1)
    if beta <= 0:
        return None, None
    return float(np.exp(-intercept / beta)), float(beta)


def cross_1e(t, c):
    """Fit-free 1/e crossing of C(t), interpolated in log t (as for tau_alpha)."""
    below = np.where(c < 1.0 / np.e)[0]
    if len(below) == 0 or below[0] == 0:
        return None
    j = below[0]
    c0, c1 = c[j - 1], c[j]
    if c0 == c1:
        return float(t[j])
    w = (c0 - 1.0 / np.e) / (c0 - c1)
    return float(np.exp(np.log(t[j - 1]) + w * (np.log(t[j]) - np.log(t[j - 1]))))


def main():
    ap = argparse.ArgumentParser(description="NC5 RXNAB bond correlation C(t), per kon")
    ap.add_argument("--pair-level", choices=["patch", "nc"], default="patch",
                    help="bond identity: patch pair (reference code) or colloid pair (paper)")
    ap.add_argument("--start-frame", type=int, default=1200)
    ap.add_argument("--end-frame", type=int, default=None)
    ap.add_argument("--max-origins", type=int, default=100)
    ap.add_argument("--n-lags", type=int, default=60)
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

    print("=" * 78)
    print(f"NC5 RXNAB bond correlation C(t) -- {args.pair_level}-pair identity")
    print("=" * 78)
    print(f"window: frames [{args.start_frame}, {args.end_frame or 'end'})   "
          f"max origins per lag: {args.max_origins}")

    data = {}
    frame_dt_tau = None
    kon_want = parse_value_list(args.kon)
    for sp in filter_spoints(discover_spoints(), kon=kon_want):
        if not sp["traj"].exists():
            print(f"  missing {sp['traj']}")
            continue
        with gsd.hoomd.open(str(sp["traj"]), "r") as t:
            steps = np.array([t[args.start_frame].configuration.step,
                              t[args.start_frame + 1].configuration.step], dtype=float)
        if frame_dt_tau is None:
            frame_dt_tau = (steps[1] - steps[0]) / float(TAU)
        frames = read_bond_pairs(sp["traj"], args.start_frame, args.end_frame,
                                 args.pair_level)
        res = bond_correlation(frames, args.max_origins, args.n_lags)
        res["t_tau"] = res["lags_frames"] * frame_dt_tau
        res["n_bonds_mean"] = float(np.mean([f.size for f in frames]))
        tau_c, beta = fit_stretched(res["t_tau"], res["C"])
        res["tau_c"], res["beta"] = tau_c, beta
        res["t_1e"] = cross_1e(res["t_tau"], res["C"])
        data.setdefault(sp["epsilon"], []).append((sp["kon"], res))
        fit = (f"tau_c={tau_c:9.4g} beta={beta:.2f}" if tau_c
               else "tau_c > window (C stays high)")
        print(f"  epsilon={fmt_num(sp['epsilon']):>3s} kon={fmt_num(sp['kon']):>4s} : "
              f"<n_bonds>={res['n_bonds_mean']:7.0f}  "
              f"C({res['t_tau'][0]:.0f}tau)={res['C'][0]:.3f}  "
              f"C({res['t_tau'][-1]:.0f}tau)={res['C'][-1]:.3f}  {fit}")

    if not data:
        raise SystemExit("No trajectories found.")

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

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tmin = min(r["t_tau"][0] for runs in data.values() for _, r in runs)
    tmax = max(r["t_tau"][-1] for runs in data.values() for _, r in runs)
    tag = "" if args.pair_level == "patch" else "_ncpair"

    for eps in eps_list:     # 10 then 8
        fig, ax = plt.subplots(figsize=(7.0, 5.5))
        for kon, res in sorted(data[eps], key=lambda r: r[0]):
            ax.semilogx(res["t_tau"], res["C"], "-o", markersize=3.5, linewidth=1.7,
                        color=kon_color(kon, kon_all), alpha=0.9,
                        label=rf"$k_{{on}} = {fmt_num(kon)}$")
        ax.axhline(1.0 / np.e, color="0.4", ls="--", lw=1.0)
        ax.text(tmax * 0.95, 1.0 / np.e + 0.02, "1/e",
                fontsize=FS_ANNOT, color="0.4", ha="right", va="bottom")
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xlabel(r"Time $t$ / $\tau$", fontsize=FS_LABEL)
        ax.set_ylabel(r"$C(t)$", fontsize=FS_LABEL)
        ax.set_xlim(tmin, tmax)
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, alpha=0.3, which="both")
        if not args.no_legend:
            ax.legend(fontsize=FS_LEGEND, frameon=False, loc="lower left")
        plt.tight_layout()
        out = outdir / f"bondcorr_kon_eps{fmt_num(eps)}{tag}.{args.fmt}"
        plt.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out}")

    save = {}
    for eps, runs in data.items():
        for kon, res in runs:
            k = f"eps{fmt_num(eps)}_kon{fmt_num(kon)}"
            save[f"t_tau_{k}"] = res["t_tau"]
            save[f"C_{k}"] = res["C"]
            save[f"n_origins_{k}"] = res["n_origins"]
            # .dat alongside, in the spirit of save_bondcorr_dat()
            dat = outdir / f"bondcorr_eps{fmt_num(eps)}_kon{fmt_num(kon)}{tag}.dat"
            np.savetxt(
                dat, np.column_stack([res["t_tau"], res["C"], res["n_origins"]]),
                fmt="%.8e\t%.8e\t%d", comments="",
                header=("# RXNAB bond correlation C(t), intermittent (bond may reform)\n"
                        f"# pair identity: {args.pair_level}\n"
                        f"# epsilon={eps:g}  kon={kon:g}  eta=0.05  nc=2000\n"
                        f"# window frames [{args.start_frame}, {args.end_frame or 'end'}), "
                        f"multi-origin (max {args.max_origins})\n"
                        f"# <n_bonds per frame>={res['n_bonds_mean']:.1f}\n"
                        f"# tau_c={res['tau_c'] if res['tau_c'] else float('nan'):.6g}  "
                        f"beta={res['beta'] if res['beta'] else float('nan'):.4g}  "
                        f"t(1/e)={res['t_1e'] if res['t_1e'] else float('nan'):.6g}\n"
                        "# Columns: t_tau\tC\tn_origins"),
            )
    npz = outdir / f"bondcorr_kon{tag}.npz"
    np.savez(npz, **save)
    print(f"Saved: {npz}")


if __name__ == "__main__":
    main()
