"""
Plot time-averaged multibond batch results for tPNC5.

Reads multibond_nc*_eps*_eta*.npz (mean/std over last 100 frames).
- Stacked bar charts per nc (mean counts, no error bars)
- Optional scaled comparison figure (exactly 2 nc values, errorbar, 2 panels)
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

CONN_DIR = Path(__file__).resolve().parent
ANALYZE_DIR = CONN_DIR.parent
sys.path.insert(0, str(ANALYZE_DIR))

from batch_config import MULTIBOND_SUBDIR, OUTPUT_CONNECTIVITY, fmt_num
from plot_utils import nc_label, parse_multibond_filename, parse_nc_list

COLOR_TT = "#2e7d32"
COLOR_TN = "#1565c0"
COLOR_NN = "#c62828"

AXIS_LABEL_SIZE = 18
PANEL_TITLE_SIZE = 20
LEGEND_SIZE = 14
TICK_LABEL_SIZE = 16


def load_multibond(path):
    """Load time-averaged multibond .npz."""
    d = np.load(path, allow_pickle=False)
    out = {
        "k_list": np.atleast_1d(d["k_list"]).astype(int),
        "counts_tpeg_tpeg_mean": np.atleast_1d(d["counts_tpeg_tpeg_mean"]).astype(float),
        "counts_tpeg_tpeg_std": np.atleast_1d(d["counts_tpeg_tpeg_std"]).astype(float),
        "counts_tpeg_nc_mean": np.atleast_1d(d["counts_tpeg_nc_mean"]).astype(float),
        "counts_tpeg_nc_std": np.atleast_1d(d["counts_tpeg_nc_std"]).astype(float),
        "counts_nc_nc_mean": np.atleast_1d(d["counts_nc_nc_mean"]).astype(float),
        "counts_nc_nc_std": np.atleast_1d(d["counts_nc_nc_std"]).astype(float),
        "nc": int(d["nc"]),
        "Nt": int(d["Nt"]),
        "Nc": int(d["Nc"]),
        "epsilon": float(d["epsilon"]),
        "eta": float(d["eta"]),
        "n_frames_averaged": int(d["n_frames_averaged"]),
    }
    return out


def find_multibond_files(multibond_dir):
    """Return dict nc -> filepath."""
    files = {}
    for path in glob.glob(os.path.join(multibond_dir, "multibond_nc*_eps*_eta*.npz")):
        meta = parse_multibond_filename(path)
        if meta:
            files[meta["nc"]] = path
    return files


def plot_one_multibond(data, out_path, label_counts="on"):
    """Stacked bar chart using mean counts (no error bars)."""
    k_list = data["k_list"]
    c_tt = data["counts_tpeg_tpeg_mean"]
    c_tn = data["counts_tpeg_nc_mean"]
    c_nn = data["counts_nc_nc_mean"]

    if len(k_list) == 0:
        fig, ax = plt.subplots()
        ax.set_title(
            f"{nc_label(data['nc'])}, $\\epsilon$={data['epsilon']}, "
            f"$\\eta$={data['eta']} (no bonds)"
        )
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return

    x = np.arange(len(k_list))
    width = 0.6

    fig, ax = plt.subplots(figsize=(max(6, len(k_list) * 0.5), 5))
    bottom = np.zeros(len(k_list))

    bars_tt = ax.bar(x, c_tt, width, label="tPEG–tPEG", color=COLOR_TT, bottom=bottom)
    bottom += c_tt
    bars_tn = ax.bar(x, c_tn, width, label="tPEG–NC", color=COLOR_TN, bottom=bottom)
    bottom += c_tn
    bars_nn = ax.bar(x, c_nn, width, label="NC–NC", color=COLOR_NN, bottom=bottom)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}-bond" for k in k_list])
    ax.set_ylabel("Mean number of pairs")
    ax.set_xlabel("Bonds between pair")
    ax.legend(loc="upper right")
    ax.set_title(
        f"Multibond distribution (last {data['n_frames_averaged']} frames) — "
        f"{nc_label(data['nc'])}, $\\epsilon$={data['epsilon']}, $\\eta$={data['eta']}"
    )

    def add_labels(bars, counts, v_offset=0):
        if label_counts == "none":
            return
        for bar, cnt in zip(bars, counts):
            if cnt <= 0:
                continue
            x_center = bar.get_x() + bar.get_width() / 2
            y_center = bar.get_y() + bar.get_height() / 2 + v_offset
            y_top = bar.get_y() + bar.get_height() + v_offset
            if label_counts == "on":
                ax.annotate(
                    f"{cnt:.0f}",
                    xy=(x_center, y_center),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="black",
                    fontweight="bold",
                )
            elif label_counts == "beside":
                ax.annotate(
                    f"{cnt:.0f}",
                    xy=(x_center, y_top),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="black",
                    fontweight="bold",
                )

    add_labels(bars_tt, c_tt)
    add_labels(bars_tn, c_tn)
    y_max = bottom.max() if bottom.max() > 0 else 1
    add_labels(bars_nn, c_nn, v_offset=y_max * 0.02)

    ax.set_ylim(0, bottom.max() * 1.15 if bottom.max() > 0 else 1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _align_k_series(k_list, values, all_k):
    """Map values onto unified k_list, filling missing with 0."""
    lookup = {int(k): float(v) for k, v in zip(k_list, values)}
    return np.array([lookup.get(int(k), 0.0) for k in all_k])


def _scale_pair_density(data, mean_key, std_key, n_molecules, all_k):
    """
    Scale mean pair counts to per-molecule density using this system's Nt or Nc.

    Each trajectory uses its own molecule count (solid vs dashed may differ).
    """
    mean = _align_k_series(data["k_list"], data[mean_key], all_k)
    std = _align_k_series(data["k_list"], data[std_key], all_k)
    if n_molecules <= 0:
        return np.zeros_like(mean), np.zeros_like(std)
    return mean / n_molecules, std / n_molecules


def plot_scaled_comparison(data1, data2, nc1, nc2, epsilon, eta, save_path):
    """
    Two-panel scaled multibond comparison with errorbars (side by side).
    nc1 = solid lines, nc2 = dashed lines.

    Left panel (pairs per tPEG): raw counts / Nt for each system.
    Right panel (pairs per NC): raw counts / Nc for each system.
    """
    all_k = sorted(set(data1["k_list"]).union(set(data2["k_list"])))
    if not all_k:
        raise ValueError("No multibond k values to plot")

    k_arr = np.array(all_k, dtype=float)
    styles = [(nc1, data1, "-"), (nc2, data2, "--")]

    fig, (ax_tpeg, ax_nc) = plt.subplots(1, 2, figsize=(12, 5), sharey=True, sharex=True)

    # Left panel: per tPEG (divide by each system's Nt)
    for data, ls in [(d, s) for _, d, s in styles]:
        nt = data["Nt"]
        if nt <= 0:
            continue
        tt_mean, tt_std = _scale_pair_density(
            data, "counts_tpeg_tpeg_mean", "counts_tpeg_tpeg_std", nt, all_k
        )
        tn_mean, tn_std = _scale_pair_density(
            data, "counts_tpeg_nc_mean", "counts_tpeg_nc_std", nt, all_k
        )

        ax_tpeg.errorbar(
            k_arr, tt_mean, yerr=tt_std, fmt="o" + ls, color=COLOR_TT,
            linewidth=1.5, markersize=5, capsize=3,
        )
        ax_tpeg.errorbar(
            k_arr, tn_mean, yerr=tn_std, fmt="s" + ls, color=COLOR_TN,
            linewidth=1.5, markersize=5, capsize=3,
        )

    ax_tpeg.set_ylabel("Pairs per tPEG", fontsize=AXIS_LABEL_SIZE)
    ax_tpeg.set_xlabel("Bond multiplicity", fontsize=AXIS_LABEL_SIZE)
    #ax_tpeg.set_title("tPEG", fontsize=PANEL_TITLE_SIZE)
    ax_tpeg.set_xticks(k_arr)
    ax_tpeg.set_xticklabels([f"{int(k)}-bond" for k in k_arr])
    ax_tpeg.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    ax_tpeg.grid(True, alpha=0.3, axis="y")

    # Right panel: per NC (divide by each system's Nc)
    for data, ls in [(d, s) for _, d, s in styles]:
        nc = data["Nc"]
        if nc <= 0:
            continue
        tn_mean, tn_std = _scale_pair_density(
            data, "counts_tpeg_nc_mean", "counts_tpeg_nc_std", nc, all_k
        )
        nn_mean, nn_std = _scale_pair_density(
            data, "counts_nc_nc_mean", "counts_nc_nc_std", nc, all_k
        )

        ax_nc.errorbar(
            k_arr, tn_mean, yerr=tn_std, fmt="s" + ls, color=COLOR_TN,
            linewidth=1.5, markersize=5, capsize=3,
        )
        ax_nc.errorbar(
            k_arr, nn_mean, yerr=nn_std, fmt="^" + ls, color=COLOR_NN,
            linewidth=1.5, markersize=5, capsize=3,
        )

    ax_nc.set_xlabel("Bond multiplicity", fontsize=AXIS_LABEL_SIZE)
    ax_nc.set_ylabel("Pairs per NC", fontsize=AXIS_LABEL_SIZE)
    #ax_nc.set_title("NC", fontsize=PANEL_TITLE_SIZE)
    ax_nc.set_xticks(k_arr)
    ax_nc.set_xticklabels([f"{int(k)}-bond" for k in k_arr])
    ax_nc.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    ax_nc.grid(True, alpha=0.3, axis="y")

    legend_handles = [
        Line2D([], [], color=COLOR_TT, marker="o", linestyle="-", linewidth=1.5, markersize=5, label="tPEG–tPEG"),
        Line2D([], [], color=COLOR_TN, marker="s", linestyle="-", linewidth=1.5, markersize=5, label="tPEG–NC"),
        Line2D([], [], color=COLOR_NN, marker="^", linestyle="-", linewidth=1.5, markersize=5, label="NC–NC"),
        Line2D([], [], color="black", linestyle="-", linewidth=1.5, label=nc_label(nc1)),
        Line2D([], [], color="black", linestyle="--", linewidth=1.5, label=nc_label(nc2)),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.08),
        ncol=5,
        frameon=False,
        fontsize=LEGEND_SIZE,
        borderaxespad=0,
    )

    plt.tight_layout()
    fig.subplots_adjust(bottom=0.2)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot tPNC5 multibond batch results")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(OUTPUT_CONNECTIVITY / MULTIBOND_SUBDIR),
        help="Directory with multibond .npz files",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for PNGs (default: same as data-dir)",
    )
    parser.add_argument(
        "--nc-list",
        type=str,
        default=None,
        help="Comma-separated nc values. Stacked: any number. Scaled: exactly 2.",
    )
    parser.add_argument(
        "--scaled",
        action="store_true",
        help="Also write scaled 2-nc errorbar comparison (requires exactly 2 nc in --nc-list)",
    )
    parser.add_argument(
        "--no-stacked",
        action="store_true",
        help="Skip stacked bar charts",
    )
    parser.add_argument(
        "--label-counts",
        choices=("on", "beside", "none"),
        default="on",
        help="Show count on bar, beside bar, or not (stacked bars only)",
    )
    args = parser.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    out_dir = os.path.abspath(args.out_dir or data_dir)
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.isdir(data_dir):
        print(f"ERROR: Directory not found: {data_dir}")
        return

    file_by_nc = find_multibond_files(data_dir)
    if not file_by_nc:
        print(f"No multibond .npz files found in {data_dir}")
        return

    nc_list = parse_nc_list(args.nc_list, available=file_by_nc.keys())
    if not nc_list:
        print("No nc values selected.")
        return

    print("=" * 70)
    print("Multibond Plotting (tPNC5)")
    print("=" * 70)
    print(f"Data directory: {data_dir}")
    print(f"Output directory: {out_dir}")
    print(f"nc values: {nc_list}")
    print()

    if not args.no_stacked:
        for nc in nc_list:
            path = file_by_nc[nc]
            data = load_multibond(path)
            base = Path(path).stem
            out_path = os.path.join(out_dir, base + "_multibond.png")
            plot_one_multibond(data, out_path, label_counts=args.label_counts)
            print(f"  Stacked: {nc_label(nc)} -> {out_path}")

    if args.scaled:
        if len(nc_list) != 2:
            print("ERROR: --scaled requires exactly 2 nc values in --nc-list")
            return
        nc1, nc2 = nc_list
        data1 = load_multibond(file_by_nc[nc1])
        data2 = load_multibond(file_by_nc[nc2])
        epsilon = data1["epsilon"]
        eta = data1["eta"]
        scaled_path = os.path.join(
            out_dir,
            f"multibond_scaled_nc{nc1}_nc{nc2}_eps{fmt_num(epsilon)}_eta{fmt_num(eta)}.pdf",
        )
        plot_scaled_comparison(data1, data2, nc1, nc2, epsilon, eta, scaled_path)
        print(f"  Scaled comparison: {scaled_path}")

    print("Done.")


if __name__ == "__main__":
    main()
