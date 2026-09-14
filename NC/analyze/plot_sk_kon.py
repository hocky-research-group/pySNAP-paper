"""
Static structure factor S(k) of the NC centers.

One figure per epsilon, one curve per kon, over the same steady-state window
(frames 1200-1599) used for Fs, MSD and C(t).  Uses the binned-density + FFT
pipeline of ../../20NCligand/analyze/sk_code/ via the adapted `sk_core.py`
in this directory.

Two things this is meant to settle:

  * where the first peak of S(k) actually is, i.e. whether k* = 2*pi/5.12 =
    1.2272 (the centerNC-centerNC contact distance used in plot_fskt_kon.py) is
    the wavevector the paper's convention would pick;
  * how big S(k -> 0) is.  Kwon et al. (2022) call a state point phase
    separated when the Ornstein-Zernike extrapolation S(0) exceeds 10.

Usage:
  python plot_sk_kon.py [--start-frame 1200] [--n-frames 40] [--cell-size 1.0]
                        [--kmax 4.0] [--outdir DIR]
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spoint_config import (FS_ANNOT, FS_LABEL, FS_LEGEND, FS_TICK, RESULTS_DIR, cache_path, discover_spoints,
                           filter_spoints, fmt_num, kon_color, parse_value_list)
from sk_core import (build_k_vectors, first_peak, lorentzian_S0,
                     low_k_slope, shell_average, sk_frame_direct)

plt.rc("xtick", labelsize=FS_TICK)
plt.rc("ytick", labelsize=FS_TICK)
# TrueType rather than matplotlib's default Type 3, which many journals
# and some PDF viewers reject
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

K_CONTACT = 2.0 * np.pi / 5.12       # centerNC core-core contact; the old k*
K_FSKT = K_CONTACT


def main():
    ap = argparse.ArgumentParser(description="NC5 S(k) of NC centers, per kon")
    ap.add_argument("--start-frame", type=int, default=1200)
    ap.add_argument("--end-frame", type=int, default=None)
    ap.add_argument("--n-frames", type=int, default=40,
                    help="frames sampled evenly across the window")
    ap.add_argument("--k-full", dest="k_full", type=float, default=0.63,
                    help="all lattice vectors below this |k| are used exactly")
    ap.add_argument("--n-kbins", type=int, default=120)
    ap.add_argument("--n-per-bin", type=int, default=100)
    ap.add_argument("--n-shells", type=int, default=140)
    ap.add_argument("--min-count", type=int, default=40,
                    help="merge |k| bins upward until each holds this many vectors")
    ap.add_argument("--kmax", type=float, default=4.0, help="plotted |k| ceiling")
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
    print("NC5 static structure factor S(k) -- centerNC")
    print("=" * 78)
    print(f"window: frames [{args.start_frame}, {args.end_frame or 'end'})   "
          f"frames sampled: {args.n_frames}   exact k-sum up to |k|={args.kmax}")

    data = {}
    kon_want = parse_value_list(args.kon)
    for sp in filter_spoints(discover_spoints(), kon=kon_want):
        c = cache_path(sp)
        if not c.exists():
            print(f"  missing cache for {sp['folder']} -- run extract_traj.py first")
            continue
        d = np.load(c)
        pos = d["pos_center"]
        L = np.asarray(d["box"], dtype=float)
        end = pos.shape[0] if args.end_frame is None else args.end_frame
        idx = np.linspace(args.start_frame, end - 1, args.n_frames).astype(int)

        kvec, kmag = build_k_vectors(L[0], k_full=args.k_full, k_max=args.kmax,
                                     n_bins=args.n_kbins, n_per_bin=args.n_per_bin)
        acc = np.zeros(kvec.shape[0])
        for i in idx:
            acc += sk_frame_direct(pos[i].astype(np.float64), kvec)
        acc /= len(idx)
        k, sk, cnt, sem = shell_average(kmag, acc, n_bins=args.n_shells,
                                        k_max=args.kmax, min_count=args.min_count)

        kp, s_peak = first_peak(k, sk)
        S0, xi = lorentzian_S0(k, sk)
        p_low = low_k_slope(k, sk)
        res = {"k": k, "S": sk, "nvec": cnt, "sem": sem, "k_peak": kp,
               "S_peak": s_peak, "S0": S0, "xi": xi, "p_low": p_low}
        data.setdefault(sp["epsilon"], []).append((sp["kon"], res))

        oz = (f"S(0)={S0:7.1f} xi={xi:5.2f}" if S0
              else "OZ fit rejected (S rises faster than Lorentzian)")
        print(f"  epsilon={fmt_num(sp['epsilon']):>3s} kon={fmt_num(sp['kon']):>4s} : "
              f"k_peak={kp:.3f} (s*={2*np.pi/kp:4.2f}) S_peak={s_peak:5.2f} | "
              f"S(k*=1.227)={np.interp(K_FSKT, k, sk):5.2f} | "
              f"S(k_min={k[0]:.3f})={sk[0]:7.1f}  low-k slope={p_low:4.2f} | {oz}")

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

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    smax = max(r["S"][r["k"] <= args.kmax].max() for runs in data.values() for _, r in runs)
    smin = min(r["S"][r["k"] <= args.kmax].min() for runs in data.values() for _, r in runs)
    kmin = min(r["k"].min() for runs in data.values() for _, r in runs)

    for eps in eps_list:     # 10 then 8
        fig, ax = plt.subplots(figsize=(7.0, 5.5))
        for kon, r in sorted(data[eps], key=lambda x: x[0]):
            m = r["k"] <= args.kmax
            col = kon_color(kon, kon_all)
            ax.loglog(r["k"][m], r["S"][m], "-", linewidth=1.5, color=col,
                      alpha=0.9, label=rf"$k_{{on}} = {fmt_num(kon)}$")
            ax.fill_between(r["k"][m],
                            np.maximum(r["S"][m] - r["sem"][m], 1e-3),
                            r["S"][m] + r["sem"][m],
                            color=col, alpha=0.22, linewidth=0)
        # the single k* that plot_fskt_kon.py uses for this epsilon: the mean
        # first-peak position over the kon runs
        kp = float(np.mean([r["k_peak"] for _, r in data[eps]]))
        ax.axvline(kp, color="0.35", ls="--", lw=1.4)
        ax.text(kp * 1.08, smax * 1.6,
                rf"$k^* = {kp:.3f}\,\sigma^{{-1}}$" + "\n" + r"(used for $F_s$)",
                fontsize=FS_ANNOT, color="0.35", ha="left", va="top")
        ax.axhline(1.0, color="k", ls=":", lw=1.0)
        ax.set_xlabel(r"$k$ / $\sigma^{-1}$", fontsize=FS_LABEL)
        ax.set_ylabel(r"$S(k)$", fontsize=FS_LABEL)
        ax.set_xlim(kmin * 0.9, args.kmax)
        ax.set_ylim(smin * 0.6, smax * 2.5)
        ax.grid(True, alpha=0.3, which="both")
        if not args.no_legend:
            ax.legend(fontsize=FS_LEGEND, frameon=False, loc="lower left")
        plt.tight_layout()
        out = outdir / f"sk_kon_eps{fmt_num(eps)}.{args.fmt}"
        plt.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out}")

    save = {}
    for eps, runs in data.items():
        for kon, r in runs:
            tag = f"eps{fmt_num(eps)}_kon{fmt_num(kon)}"
            save[f"k_{tag}"] = r["k"]
            save[f"S_{tag}"] = r["S"]
            save[f"nvec_{tag}"] = r["nvec"]
            save[f"sem_{tag}"] = r["sem"]
            dat = outdir / f"sk_eps{fmt_num(eps)}_kon{fmt_num(kon)}.dat"
            np.savetxt(
                dat, np.column_stack([r["k"], r["S"], r["sem"], r["nvec"]]),
                fmt="%.8e\t%.8e\t%.8e\t%.3f", comments="",
                header=("# Static structure factor S(k), centerNC particles\n"
                        f"# epsilon={eps:g}  kon={kon:g}  eta=0.05  nc=2000\n"
                        f"# window frames [{args.start_frame}, {args.end_frame or 'end'}), "
                        f"{args.n_frames} frames, exact reciprocal-lattice sum\n"
                        f"# first peak: k={r['k_peak']:.4f}  S={r['S_peak']:.4f}\n"
                        f"# Ornstein-Zernike: S(0)={r['S0'] if r['S0'] else float('nan'):.4f}  "
                        f"xi={r['xi'] if r['xi'] else float('nan'):.4f}  "
                        f"(nan = OZ form rejected)\n"
                        f"# low-k power law: S ~ k^-{r['p_low']:.2f}\n"
                        "# Columns: k\tS(k)\tSEM_over_kvectors\tn_vectors_in_shell"),
            )
    np.savez(outdir / "sk_kon.npz", **save)
    print(f"Saved: {outdir / 'sk_kon.npz'}")


if __name__ == "__main__":
    main()
