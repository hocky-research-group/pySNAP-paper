"""
Figure 2 -- self-intermediate scattering function Fs(k*,t) of the NC centers.

k* = 2*pi/s* with s* = 5.12 (sigma).  Follows ../fskt/fskt_analysis.py:
Fs(k,t) = < exp[i k . (r_j(t0+t) - r_j(t0))] >, averaged over the 26 cubic
directions (axes + face diagonals + body diagonals) and over the centerNC
particles.

Two changes from that reference, both needed here:

  * displacements come from image-flag-UNWRAPPED coordinates, not the minimum
    image convention.  Over 8e4 tau the NC centers move a mean of ~40 sigma
    with a tail past 200 sigma > L/2 = 70, so minimum-imaging would fold long
    displacements back and artificially flatten the tail of Fs.
  * Fs is averaged over many time origins inside a steady-state window (default
    frames 1200-1599, t >= 60000 tau) instead of using one origin, which is what
    makes the long-lag points usable.

Because the 26 directions come in +-k pairs the imaginary part cancels exactly,
so cos() is used and Fs is real by construction.

Usage:
  python plot_fskt_kon.py [--sstar 5.12] [--start-frame 1200]
                          [--max-origins 200] [--outdir DIR]
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sk_core import first_peak
from spoint_config import (
    FS_ANNOT,
    FS_LABEL,
    FS_LEGEND,
    FS_TICK,
    filter_spoints,
    kon_color,
    parse_value_list,
    EQUIL_STEPS,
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



def generate_k_directions():
    """26 cubic directions: 6 axes + 12 face diagonals + 8 body diagonals."""
    directions = []
    directions += [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    directions += [[1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0]]
    directions += [[1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1]]
    directions += [[0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1]]
    directions += [
        [1, 1, 1], [-1, -1, -1], [1, 1, -1], [-1, -1, 1],
        [1, -1, 1], [-1, 1, -1], [-1, 1, 1], [1, -1, -1],
    ]
    d = np.array(directions, dtype=np.float64)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def log_spaced_lags(max_lag, n_points=60):
    """Unique, log-spaced lag times in frames, 1 .. max_lag."""
    lags = np.unique(
        np.round(np.logspace(0, np.log10(max_lag), n_points)).astype(int)
    )
    return lags[(lags >= 1) & (lags <= max_lag)]


def calculate_fskt(pos, k_star, start_frame=0, end_frame=None,
                   max_origins=200, n_lag_points=60):
    """
    Multi-origin Fs(k*, t) from unwrapped positions.

    Parameters
    ----------
    pos : (n_frames, n_particles, 3) unwrapped coordinates
    k_star : wavevector magnitude
    start_frame, end_frame : steady-state window (frame indices)
    max_origins : cap on the number of time origins averaged per lag
    """
    n_frames = pos.shape[0]
    if end_frame is None:
        end_frame = n_frames
    window = pos[start_frame:end_frame]
    n_win = window.shape[0]
    if n_win < 3:
        raise ValueError("analysis window too short")

    k_vectors = (k_star * generate_k_directions()).astype(np.float32)  # (26, 3)
    lags = log_spaced_lags(n_win - 1, n_lag_points)

    fs = np.zeros(len(lags), dtype=np.float64)
    n_origins_used = np.zeros(len(lags), dtype=np.int64)

    for i, lag in enumerate(lags):
        n_avail = n_win - lag
        stride = max(1, int(np.ceil(n_avail / max_origins)))
        t0 = np.arange(0, n_avail, stride)
        disp = window[t0 + lag] - window[t0]            # (n_o, N, 3) float32
        kdot = disp @ k_vectors.T                        # (n_o, N, 26)
        fs[i] = float(np.mean(np.cos(kdot, dtype=np.float32)))
        n_origins_used[i] = len(t0)

    return {
        "lags_frames": lags,
        "fskt": fs,
        "n_origins": n_origins_used,
        "k_star": k_star,
        "n_particles": pos.shape[1],
        "window": (start_frame, end_frame),
    }


def fit_stretched(t, fs, lo=0.05, hi=0.90):
    """
    Fit Fs(t) = exp[-(t/tau_s)^beta] and return (beta, tau_s).

    beta is not a cosmetic fit parameter here.  For Gaussian displacements
    Fs = exp(-k^2 <dr^2>/6), so an MSD going as t^a gives Fs stretched with
    beta = a: the stretching exponent of Fs IS the MSD exponent.  Reporting only
    tau_alpha throws that away and makes Fs look like a featureless decay.
    Linearised as ln(-ln Fs) = beta ln t - beta ln tau_s.
    """
    m = np.isfinite(fs) & (fs > lo) & (fs < hi)
    if m.sum() < 4:
        return None, None
    beta, intercept = np.polyfit(np.log(t[m]), np.log(-np.log(fs[m])), 1)
    if beta <= 0:
        return None, None
    return float(beta), float(np.exp(-intercept / beta))


def tau_alpha(t, fs, level=1.0 / np.e):
    """Interpolate the time where Fs first drops through `level` (log-t)."""
    below = np.where(fs < level)[0]
    if len(below) == 0 or below[0] == 0:
        return None
    j = below[0]
    f1, f0 = fs[j], fs[j - 1]
    if f0 == f1:
        return float(t[j])
    w = (f0 - level) / (f0 - f1)
    return float(np.exp(np.log(t[j - 1]) + w * (np.log(t[j]) - np.log(t[j - 1]))))


def main():
    ap = argparse.ArgumentParser(description="NC5 Fs(k*,t) of NC centers, per kon")
    ap.add_argument("--kstar", type=str, default="auto",
                    help="'auto' reads the measured S(k) primary peak per epsilon "
                         "from results/kon_sweep/sk_kon.npz (the paper's convention); "
                         "or give a number to use one k* for every run")
    ap.add_argument("--sstar", type=float, default=None,
                    help="legacy: set k* = 2 pi / sstar for every run "
                         "(5.12 was the NC core-core contact distance)")
    ap.add_argument("--start-frame", type=int, default=1200,
                    help="first frame of the steady-state window (default 1200 = 60000 tau)")
    ap.add_argument("--end-frame", type=int, default=None)
    ap.add_argument("--max-origins", type=int, default=200)
    ap.add_argument("--n-lags", type=int, default=60)
    ap.add_argument("--show-fit", action="store_true",
                    help="overlay the stretched-exponential fit on the semilog "
                         "Fs figure as unlabelled dashed curves, written to a "
                         "separate *_fit.png")
    ap.add_argument("--fs-min", type=float, default=0.02,
                    help="lowest Fs plotted in --stretched mode (noise floor)")
    ap.add_argument("--stretched", action="store_true",
                    help="plot -ln Fs vs t on log-log, where the slope is beta, "
                         "with the Gaussian prediction k^2*MSD/6 overlaid")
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

    # --- choose k* ----------------------------------------------------------
    # The paper defines k* as the position of the static structure factor's
    # primary peak, which sk_kon.npz measures separately for each epsilon
    # (1.39 at eps=10, 1.33 at eps=8 -- kon does not shift it).  The old default,
    # k* = 2*pi/5.12 = 1.2272, was the centerNC-centerNC contact distance, which
    # sits 10-14% below the real peak.
    k_star_by_eps = {}
    k_star_fixed = None
    if args.sstar is not None:
        k_star_fixed = 2.0 * np.pi / args.sstar
    elif args.kstar != "auto":
        k_star_fixed = float(args.kstar)
    else:
        skfile = Path(RESULTS_DIR) / "sk_kon.npz"
        if not skfile.exists():
            raise SystemExit(
                f"--kstar auto needs {skfile}; run plot_sk_kon.py first "
                "(or pass --kstar <value>)"
            )
        z = np.load(skfile)
        peaks = {}
        for key in z.files:
            if not key.startswith("k_eps"):
                continue
            tag = key[2:]                       # eps<E>_kon<K>
            eps = float(tag.split("_")[0][3:])
            kp, _ = first_peak(z[f"k_{tag}"], z[f"S_{tag}"])
            if kp is not None:
                peaks.setdefault(eps, []).append(kp)
        k_star_by_eps = {e: float(np.mean(v)) for e, v in peaks.items()}

    print("=" * 70)
    print("NC5 Fs(k*,t) -- centerNC")
    print("=" * 70)
    if k_star_fixed is not None:
        print(f"k* = {k_star_fixed:.4f} (fixed) -> s* = {2*np.pi/k_star_fixed:.3f} sigma")
    else:
        for e in sorted(k_star_by_eps, reverse=True):
            print(f"k* (epsilon={fmt_num(e)}) = {k_star_by_eps[e]:.4f}  "
                  f"-> s* = {2*np.pi/k_star_by_eps[e]:.3f} sigma   "
                  f"[S(k) primary peak]")
    print(f"window: frames [{args.start_frame}, {args.end_frame or 'end'})   "
          f"max origins per lag: {args.max_origins}")

    kon_want = parse_value_list(args.kon)
    spoints = filter_spoints(discover_spoints(), kon=kon_want)
    data = {}
    frame_dt_tau = None

    for sp in spoints:
        c = cache_path(sp)
        if not c.exists():
            print(f"  missing cache for {sp['folder']} -- run extract_traj.py first")
            continue
        d = np.load(c)
        steps = d["steps"].astype(np.float64)
        if frame_dt_tau is None:
            frame_dt_tau = (steps[1] - steps[0]) / float(TAU)
        k_star = (k_star_fixed if k_star_fixed is not None
                  else k_star_by_eps[sp["epsilon"]])
        res = calculate_fskt(
            d["pos_center"],
            k_star,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
            max_origins=args.max_origins,
            n_lag_points=args.n_lags,
        )
        res["k_star"] = k_star
        res["t_tau"] = res["lags_frames"] * frame_dt_tau
        res["window_t_tau"] = (
            (steps[res["window"][0]] - EQUIL_STEPS) / TAU,
            (steps[min(res["window"][1], len(steps)) - 1] - EQUIL_STEPS) / TAU,
        )
        data.setdefault(sp["epsilon"], []).append((sp["kon"], res))
        ta = tau_alpha(res["t_tau"], res["fskt"])
        beta, tau_s = fit_stretched(res["t_tau"], res["fskt"])
        res["beta"], res["tau_s"], res["tau_alpha"] = beta, tau_s, ta
        st = (f"beta={beta:.2f} tau_s={tau_s:.4g}" if beta else "stretched fit failed")
        print(f"  epsilon={fmt_num(sp['epsilon']):>3s} kon={fmt_num(sp['kon']):>4s} : "
              f"Fs(t={res['t_tau'][0]:.0f}tau)={res['fskt'][0]:.3f}  "
              f"tau_alpha={'%.4g' % ta if ta else '>window':>7s} tau  {st}")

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

    # common axis limits so the separate figures stay comparable
    tmin = min(r["t_tau"][0] for runs in data.values() for _, r in runs)
    tmax = max(r["t_tau"][-1] for runs in data.values() for _, r in runs)

    if args.stretched:
        msdz = None
        msdfile = Path(RESULTS_DIR) / "msd_kon.npz"
        if msdfile.exists():
            msdz = np.load(msdfile)
        for eps in eps_list:
            fig, ax = plt.subplots(figsize=(7.0, 5.5))
            for kon, res in sorted(data[eps], key=lambda r: r[0]):
                col = kon_color(kon, kon_all)
                t, fs = res["t_tau"], res["fskt"]
                # Truncate at the FIRST crossing of the noise floor rather than
                # filtering pointwise: past it Fs wanders by +-0.02 about zero
                # and occasionally pops back above the threshold, which would
                # leave stray points decades out.
                below = np.where(fs <= args.fs_min)[0]
                cut = below[0] if below.size else len(fs)
                good = np.zeros(len(fs), dtype=bool)
                good[:cut] = np.isfinite(fs[:cut]) & (fs[:cut] < 1.0)
                ax.loglog(t[good], -np.log(fs[good]), "o", markersize=4,
                          color=col, alpha=0.9,
                          label=rf"$k_{{on}} = {fmt_num(kon)}$")
                if res["beta"]:
                    ax.loglog(t[good], (t[good] / res["tau_s"]) ** res["beta"],
                              "-", lw=1.3, color=col, alpha=0.75)
                tag = f"eps{fmt_num(eps)}_kon{fmt_num(kon)}"
                if msdz is not None and f"msd_{tag}" in msdz:
                    tm, mm = msdz[f"t_tau_{tag}"], msdz[f"msd_{tag}"]
                    tg = t[good]
                    g = res["k_star"] ** 2 * np.interp(np.log(tg), np.log(tm), mm) / 6.0
                    ax.loglog(tg, g, ":", lw=1.4, color=col, alpha=0.65)
            ax.set_xlabel(r"Time $t$ / $\tau$", fontsize=FS_LABEL)
            ax.set_ylabel(r"$-\ln F_s(k^*,t)$", fontsize=FS_LABEL)
            # a narrow log range makes matplotlib label the minor ticks too,
            # which collide; keep decade labels only
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(True, alpha=0.3, which="both")
            if not args.no_legend:
                ax.legend(fontsize=FS_LEGEND, frameon=False, loc="lower right")
            ax.text(0.03, 0.97,
                    "points: measured\nline: $\\exp[-(t/\\tau_s)^\\beta]$ fit\n"
                    "dotted: $k^{*2}\\langle\\Delta r^2\\rangle/6$ (Gaussian)",
                    transform=ax.transAxes, ha="left", va="top",
                    fontsize=FS_ANNOT, color="0.35")
            plt.tight_layout()
            out = outdir / f"fskt_stretched_eps{fmt_num(eps)}.{args.fmt}"
            plt.savefig(out, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved: {out}")

    for eps in eps_list:     # 10 then 8
        fig, ax = plt.subplots(figsize=(7.0, 5.5))
        for kon, res in sorted(data[eps], key=lambda r: r[0]):
            col = kon_color(kon, kon_all)
            if args.show_fit:
                # markers only for the data, so the dashed fit reads clearly
                ax.semilogx(res["t_tau"], res["fskt"], "o", markersize=4.0,
                            color=col, alpha=0.9,
                            label=rf"$k_{{on}} = {fmt_num(kon)}$")
                if res["beta"]:
                    tf = np.geomspace(res["t_tau"][0], res["t_tau"][-1], 300)
                    ax.semilogx(tf,
                                np.exp(-((tf / res["tau_s"]) ** res["beta"])),
                                "--", lw=1.6, color=col, alpha=0.85)
            else:
                ax.semilogx(res["t_tau"], res["fskt"], "-o",
                            markersize=3.5, linewidth=1.7, color=col, alpha=0.9,
                            label=rf"$k_{{on}} = {fmt_num(kon)}$")
        ax.axhline(1.0 / np.e, color="0.4", ls="--", lw=1.0)
        ax.text(tmax * 0.95, 1.0 / np.e + 0.02, "1/e",
                fontsize=FS_ANNOT, color="0.4", ha="right", va="bottom")
        ax.axhline(0.0, color="k", lw=0.8)
        kk = sorted(data[eps], key=lambda r: r[0])[0][1]["k_star"]
        ax.set_xlabel(r"Time $t$ / $\tau$", fontsize=FS_LABEL)
        ax.set_ylabel(r"$F_s(k^*,t)$", fontsize=FS_LABEL)
        ax.set_xlim(tmin, tmax)
        ax.set_ylim(-0.05, 1.02)
        ax.grid(True, alpha=0.3, which="both")
        if not args.no_legend:
            ax.legend(fontsize=FS_LEGEND, frameon=False, loc="upper right")
        plt.tight_layout()
        out = outdir / (f"fskt_kon_eps{fmt_num(eps)}_kstar{kk:.3f}"
                        + ("_fit" if args.show_fit else "")
                        + f".{args.fmt}")
        plt.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"\nSaved: {out}")

    npz_out = str(outdir / "fskt_kon_kstar.npz")
    save = {}
    for eps, runs in data.items():
        for kon, res in runs:
            tag = f"eps{fmt_num(eps)}_kon{fmt_num(kon)}"
            save[f"t_tau_{tag}"] = res["t_tau"]
            save[f"fskt_{tag}"] = res["fskt"]
            save[f"n_origins_{tag}"] = res["n_origins"]
            save[f"k_star_{tag}"] = np.array(res["k_star"])
            save[f"beta_{tag}"] = np.array(res["beta"] if res["beta"] else np.nan)
            save[f"tau_s_{tag}"] = np.array(res["tau_s"] if res["tau_s"] else np.nan)
            save[f"tau_alpha_{tag}"] = np.array(res["tau_alpha"] if res["tau_alpha"] else np.nan)
    np.savez(npz_out, **save)
    print(f"Saved: {npz_out}")


if __name__ == "__main__":
    main()
