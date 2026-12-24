"""
Continuous and intermittent RXNAB bond correlations from the stored bond events.

Frames sample the bonds only every few thousand steps, so a bond that breaks
and re-forms between two frames looks unbroken there, and the frame-based
C(t) of plot_bondcorr_kon.py is the INTERMITTENT correlation.  Production
trajectories also carry every formation and break (``bond_events.py``), which
resolves each bond's lifetime to one DyBond sweep and gives both

    C_c(t)  continuous:   bonds present at t0 that never break through t0 + t
    C_i(t)  intermittent: bonds present at t0 that are present at t0 + t

over origins t0 in the same steady-state window as Fig. 9B (frames 1200 to the
end).  Both are computed at two identity levels: a bond between two patchA
particles, and a bond between two nanocolloids (patch // 7), which holds while
any of its patch bonds does.  The reference exp(-koff t) is the continuous
correlation of a bond that breaks at a constant rate koff = kon exp(-epsilon).

Usage:
  python bondcorr_events_kon.py [--kon 2,10,50] [--start-frame 1200]
                                [--n-lags 60] [--n-origins 100] [--outdir DIR]

Writes bondcorr_events_kon.npz, one bondcorr_events_eps<e>_kon<k>.dat per SPoint
and bondcorr_events_kon.pdf into outdir.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts" / "prod"))

from bond_events import (bond_intervals, continuous_correlation,  # noqa: E402
                         intermittent_correlation, merge_to_groups,
                         read_trajectory)
from spoint_config import (NC_BEADS, RESULTS_DIR, TAU, discover_spoints,  # noqa: E402
                           filter_spoints, fmt_num, kon_color, koff,
                           parse_value_list)

SWEEP_STEPS = 10  # DyBond period in NC production; lags sit on this grid


def lag_grid(span, n_lags):
    """Log-spaced lags in steps, on the sweep grid, from one sweep to half the span.

    Args:
        span (int): Length of the origin window in steps.
        n_lags (int): Number of log-spaced points before rounding.

    Returns:
        numpy.ndarray: Unique int64 lags, the first one 0.
    """
    raw = np.geomspace(SWEEP_STEPS, span // 2, n_lags)
    lags = np.unique((np.round(raw / SWEEP_STEPS) * SWEEP_STEPS).astype(np.int64))
    return np.concatenate([[0], lags])


def lifetime_stats(intervals, window_lo, record):
    """Mean lifetime of bonds born and broken inside the record, in steps.

    Args:
        intervals (tuple): (keys, start, stop) as bond_intervals returns.
        window_lo (int): Only bonds formed at or after this step count.
        record (dict): read_trajectory output; its first and last frame steps
            mark censored intervals.

    Returns:
        tuple: (mean lifetime in steps, number of complete intervals).
    """
    _, start, stop = intervals
    last = int(record["frame_steps"][-1]) + 1
    done = (start >= window_lo) & (start > record["start_step"]) & (stop < last)
    life = stop[done] - start[done]
    return (float(life.mean()) if life.size else np.nan), int(life.size)


def analyse(sp, start_frame, n_lags, n_origins):
    """Both correlations at both identity levels for one SPoint.

    Args:
        sp (dict): A discover_spoints entry.
        start_frame (int): First frame of the origin window.
        n_lags (int): Log-spaced lag count.
        n_origins (int): Origins for the intermittent correlation.

    Returns:
        dict: lag times in tau, C_c and C_i per level, koff, lifetimes.
    """
    record = read_trajectory(sp["traj"])
    steps = record["frame_steps"]
    window = (int(steps[start_frame]), int(steps[-1]) + 1)
    lags = lag_grid(window[1] - window[0], n_lags)
    patch = bond_intervals(record)
    nc = merge_to_groups(*patch, record["n_particles"], NC_BEADS)
    out = {"t": lags / TAU, "koff": koff(sp["epsilon"], sp["kon"]),
           "n_events": len(record["events"])}
    for name, iv in (("patch", patch), ("nc", nc)):
        out[f"Cc_{name}"] = continuous_correlation(iv, lags, window)
        out[f"Ci_{name}"] = intermittent_correlation(iv, lags, window, n_origins)
        mean, count = lifetime_stats(iv, window[0], record)
        out[f"lifetime_{name}"] = mean / TAU
        out[f"n_lifetimes_{name}"] = count
    return out


def main():
    """Compute, save and plot the event-based correlations for every NC SPoint."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--kon", type=str, default=None)
    ap.add_argument("--epsilon", type=float, default=None)
    ap.add_argument("--start-frame", type=int, default=1200)
    ap.add_argument("--n-lags", type=int, default=60)
    ap.add_argument("--n-origins", type=int, default=100)
    ap.add_argument("--outdir", type=str, default=str(RESULTS_DIR))
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    spoints = filter_spoints(discover_spoints(), args.epsilon, parse_value_list(args.kon))
    if not spoints:
        sys.exit("no SPoints found")
    kons = [s["kon"] for s in spoints]

    saved = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for sp in spoints:
        tag = f"eps{fmt_num(sp['epsilon'])}_kon{fmt_num(sp['kon'])}"
        print(f"{tag}: reading {sp['traj']}", flush=True)
        r = analyse(sp, args.start_frame, args.n_lags, args.n_origins)
        print(f"  events {r['n_events']}; koff {r['koff']:.4g}/tau (1/koff "
              f"{1 / r['koff']:.1f} tau); mean lifetime patch {r['lifetime_patch']:.1f} "
              f"tau (n {r['n_lifetimes_patch']}), nc {r['lifetime_nc']:.1f} tau "
              f"(n {r['n_lifetimes_nc']})", flush=True)
        for key, value in r.items():
            saved[f"{tag}_{key}"] = value
        np.savetxt(outdir / f"bondcorr_events_{tag}.dat",
                   np.column_stack([r["t"], r["Cc_patch"], r["Ci_patch"],
                                    r["Cc_nc"], r["Ci_nc"], np.exp(-r["koff"] * r["t"])]),
                   header=("t_tau Cc_patch Ci_patch Cc_nc Ci_nc exp(-koff*t); "
                           f"koff={r['koff']:.6g}/tau"))
        colour = kon_color(sp["kon"], kons)
        for ax, level in zip(axes, ("patch", "nc")):
            t = r["t"][1:]
            ax.plot(t, r[f"Cc_{level}"][1:], "-", color=colour,
                    label=f"$k_{{on}}$={fmt_num(sp['kon'])} $C_c$")
            ax.plot(t, r[f"Ci_{level}"][1:], "--", color=colour, label="$C_i$")
            ax.plot(t, np.exp(-r["koff"] * t), ":", color=colour,
                    label=r"$e^{-k_{off}t}$")
    np.savez(outdir / "bondcorr_events_kon.npz", **saved)
    for ax, title in zip(axes, ("patch-patch bond", "NC-NC bond")):
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(r"$t$ ($\tau$)")
        ax.set_title(title)
    axes[0].set_ylabel(r"$C(t)$")
    axes[1].legend(fontsize=8, ncol=3, loc="lower left")
    fig.tight_layout()
    fig.savefig(outdir / "bondcorr_events_kon.pdf")
    print(f"wrote {outdir}", flush=True)


if __name__ == "__main__":
    main()
