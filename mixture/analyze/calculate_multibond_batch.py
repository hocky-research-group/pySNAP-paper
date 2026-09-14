"""
Batch multibond analysis for tPNC5 prod trajectories.

Auto-discovers workflow SPoint runs under prod/spoints/ (one trajdump.gsd each,
no prod1 concatenation). Counts molecule pairs by bond multiplicity and type,
averaged over the last N_FRAMES_AVG frames.
"""

import os
import sys
from pathlib import Path

import numpy as np

CONN_DIR = Path(__file__).resolve().parent
ANALYZE_DIR = CONN_DIR.parent
sys.path.insert(0, str(ANALYZE_DIR))

from batch_config import (
    BASE_DIR,
    MULTIBOND_SUBDIR,
    N_FRAMES_AVG,
    OUTPUT_CONNECTIVITY,
    OUTPUT_PATTERN_MULTIBOND,
    discover_spoints,
    fmt_num,
)
from connectivity_analysis import analyze_connectivity_averaged
from molecule_utils import nt_from_nc


def save_multibond_results(mb, nc, epsilon, eta, Nt, output_path):
    """Save time-averaged multibond counts and scaled per-molecule values to .npz."""
    arrays = {
        "n_frames_averaged": mb["n_frames_averaged"],
        "Nt": Nt,
        "Nc": nc,
        "nc": nc,
        "epsilon": epsilon,
        "eta": eta,
        "k_list": mb["k_list"],
        "counts_tpeg_tpeg_mean": mb["counts_tpeg_tpeg_mean"],
        "counts_tpeg_tpeg_std": mb["counts_tpeg_tpeg_std"],
        "counts_tpeg_nc_mean": mb["counts_tpeg_nc_mean"],
        "counts_tpeg_nc_std": mb["counts_tpeg_nc_std"],
        "counts_nc_nc_mean": mb["counts_nc_nc_mean"],
        "counts_nc_nc_std": mb["counts_nc_nc_std"],
    }

    for key in (
        "per_tpeg_tt_mean",
        "per_tpeg_tt_std",
        "per_tpeg_tn_mean",
        "per_tpeg_tn_std",
        "per_nc_tn_mean",
        "per_nc_tn_std",
        "per_nc_nn_mean",
        "per_nc_nn_std",
    ):
        if key in mb:
            arrays[key] = mb[key]

    np.savez(output_path, **arrays)


def calculate_multibond_batch(
    base_dir,
    output_base_dir,
    n_frames=N_FRAMES_AVG,
    multibond_subdir=MULTIBOND_SUBDIR,
    output_pattern=OUTPUT_PATTERN_MULTIBOND,
    overwrite=False,
):
    """Auto-discover SPoints and save time-averaged multibond counts."""
    out_dir = os.path.join(output_base_dir, multibond_subdir)
    os.makedirs(out_dir, exist_ok=True)

    successful = []
    failed = []

    spoints = discover_spoints(base_dir)
    total = len(spoints)

    print("=" * 70)
    print("Batch Multibond Analysis (tPNC5)")
    print("=" * 70)
    print(f"Base directory: {base_dir}")
    print(f"Output: {out_dir}")
    print(f"Frames averaged: {n_frames}")
    print(f"SPoints discovered: {total}")
    print("=" * 70)

    if total == 0:
        print(f"No SPoint folders (epsilon_*_eta_*_nc_*) found under {base_dir}")
        return {"successful": successful, "failed": failed, "total": 0}

    for current, sp in enumerate(spoints, start=1):
        epsilon, eta, nc = sp["epsilon"], sp["eta"], sp["nc"]
        traj_file = str(sp["traj"])
        Nt = nt_from_nc(nc)
        Nc = nc
        out_file = os.path.join(
            out_dir,
            output_pattern.format(epsilon=fmt_num(epsilon), eta=fmt_num(eta), nc=nc),
        )

        print(f"[{current}/{total}] {sp['folder']} (Nt={Nt}, Nc={Nc})")

        if not os.path.exists(traj_file):
            print("  ERROR: Trajectory not found")
            failed.append(
                {"epsilon": epsilon, "eta": eta, "nc": nc, "error": "File not found"}
            )
            continue

        if not overwrite and os.path.exists(out_file):
            print("  Output exists, skipping (use --overwrite)")
            successful.append(
                {"epsilon": epsilon, "eta": eta, "nc": nc, "status": "skipped"}
            )
            continue

        try:
            results = analyze_connectivity_averaged(
                traj_file, Nt, Nc, n_frames=n_frames, verbose=False
            )
            mb = results["multibond_averaged"]
            save_multibond_results(mb, nc, epsilon, eta, Nt, out_file)
            n_k = len(mb["k_list"])
            total_pairs = (
                mb["counts_tpeg_tpeg_mean"].sum()
                + mb["counts_tpeg_nc_mean"].sum()
                + mb["counts_nc_nc_mean"].sum()
            )
            print(
                f"  OK ({mb['n_frames_averaged']} frames) -> "
                f"{n_k} k-values, mean pairs={total_pairs:.1f}"
            )
            successful.append(
                {"epsilon": epsilon, "eta": eta, "nc": nc, "status": "success"}
            )
        except Exception as e:
            print(f"  ERROR: {e}")
            failed.append({"epsilon": epsilon, "eta": eta, "nc": nc, "error": str(e)})

    print("=" * 70)
    print(f"Successful: {len(successful)}, Failed: {len(failed)}, Total: {total}")
    return {"successful": successful, "failed": failed, "total": total}


def main():
    base_dir = str(BASE_DIR)
    output_base_dir = str(OUTPUT_CONNECTIVITY)

    argv = [a for a in sys.argv[1:] if a != "--overwrite"]
    overwrite = "--overwrite" in sys.argv[1:]

    if len(argv) > 0:
        base_dir = argv[0]
    if len(argv) > 1:
        output_base_dir = argv[1]

    if overwrite:
        print("Overwrite mode enabled.\n")

    results = calculate_multibond_batch(
        base_dir=base_dir,
        output_base_dir=output_base_dir,
        overwrite=overwrite,
    )

    summary_file = os.path.join(output_base_dir, MULTIBOND_SUBDIR, "batch_summary.txt")
    with open(summary_file, "w") as f:
        f.write("Multibond batch summary (tPNC5, time-averaged)\n")
        f.write(f"Base directory: {base_dir}\n")
        f.write(f"Frames averaged: {N_FRAMES_AVG}\n")
        f.write(f"Successful: {len(results['successful'])}\n")
        f.write(f"Failed: {len(results['failed'])}\n")
        for item in results["failed"]:
            f.write(
                f"  epsilon={item['epsilon']}, eta={item['eta']}, "
                f"nc={item['nc']}: {item['error']}\n"
            )
    print(f"Summary saved to: {summary_file}")


if __name__ == "__main__":
    main()
