#!/usr/bin/env python3
"""Compute outer radius (mean of top-fraction r_patch) for rpatch vs D trajectories."""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DBONDT_DIR = os.path.join(_SCRIPT_DIR, "..", "dbondt_code")
_NPATCH_DIR = os.path.join(_SCRIPT_DIR, "..", "npatch_code")
for _p in (_DBONDT_DIR, _NPATCH_DIR, _SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from calculate_dbondt_batch import verify_frame0_layout  # noqa: E402
from calculate_rpatch_autocorr import select_best_per_d  # noqa: E402
from npatch_analysis import (  # noqa: E402
    build_bond_counts,
    infer_particles_per_molecule,
    select_top_pairs,
)
from npatch_naming import format_float_for_name, resolve_job_gsd_path  # noqa: E402
from rpatch_analysis import outer_radius_for_pair  # noqa: E402
from rpatch_outer_io import (  # noqa: E402
    DEFAULT_OUTER_DIR,
    OuterFrameRow,
    OuterTrajectoryResult,
    outer_dat_filename,
    outer_output_dir,
    write_outer_dat,
)

TAU_SCALE = 2000.0
TAU_ORIGIN = 500_000


def gsd_path_for_job(
    jobs_root: str,
    d: int,
    stage: str,
    nc: int,
    epsilon: float,
    eta: float,
    gsd_name: str,
) -> str:
    # Prefer new colloid_D{D}_N{N}/{stage}/ layout; fall back to legacy jobs{D}/...
    return resolve_job_gsd_path(jobs_root, d, stage, nc, epsilon, eta, gsd_name)


def step_to_tau(step: int) -> float:
    return (float(step) - TAU_ORIGIN) / TAU_SCALE


def analyze_outer_trajectory(
    gsd_path: str,
    *,
    nc: int,
    pair_col: int,
    top_fraction: float | None,
    top_count: int | None = None,
    top_n: int = 3,
) -> list[OuterFrameRow]:
    try:
        import gsd.hoomd  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Missing dependency 'gsd'. Install with e.g. `pip install gsd`."
        ) from e

    if not os.path.exists(gsd_path):
        raise FileNotFoundError(gsd_path)

    frames: list[OuterFrameRow] = []

    with gsd.hoomd.open(gsd_path, "r") as traj:
        if len(traj) < 1:
            raise ValueError(f"empty trajectory: {gsd_path}")

        ppm = infer_particles_per_molecule(traj[0], nc)
        from npatch_analysis import SystemLayout  # noqa: WPS433

        layout = SystemLayout(nc=nc, particles_per_molecule=ppm)
        verify_frame0_layout(traj[0], layout)

        last_counts = build_bond_counts(traj[-1], layout)
        tracked_pairs = select_top_pairs(last_counts, layout, n=top_n)
        if pair_col >= len(tracked_pairs):
            raise ValueError(
                f"pair column {pair_col} out of range; "
                f"only {len(tracked_pairs)} tracked pairs"
            )
        pair = tracked_pairs[pair_col]

        for fi, frame in enumerate(traj):
            r_outer, n_patches, n_top = outer_radius_for_pair(
                frame,
                layout,
                pair,
                top_fraction=top_fraction,
                top_count=top_count,
            )
            step = int(frame.configuration.step)
            frames.append(
                OuterFrameRow(
                    timestep=step,
                    frame_index=fi,
                    tau=step_to_tau(step),
                    r_outer=r_outer,
                    n_patches=n_patches,
                    n_top=n_top,
                )
            )

    return frames


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compute outer radius time series for rpatch vs D trajectories.\n"
            "Outer radius at each frame is the mean of the top fraction of "
            "RXNAB-bonded patch cylindrical radii (patchA and patchB).\n"
            "Uses the same best pair/trajectory as plot_rpatch_vs_D.py.\n"
            "Plot with results/rpatch/plot_rpatch_outer_vs_D.py."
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
        help="Stage subdirectory (default: prod1)",
    )
    parser.add_argument(
        "--jobs-root",
        type=str,
        default=".",
        help="Project root containing jobs{D}/ directories (default: .)",
    )
    parser.add_argument(
        "--n-tail",
        type=int,
        default=50,
        help="Trailing frames for pair selection only (default: 50)",
    )
    parser.add_argument(
        "--top-fraction",
        type=float,
        default=0.1,
        help="Top fraction of r_patch values averaged per frame (default: 0.1)",
    )
    parser.add_argument(
        "--top-count",
        type=int,
        default=None,
        help=(
            "Average the largest N r_patch particles per frame (fixed count). "
            "Overrides --top-fraction when set (e.g. --top-count 5)."
        ),
    )
    parser.add_argument(
        "--gsd-name",
        type=str,
        default="trajdump.gsd",
        help="Trajectory filename inside each job dir (default: trajdump.gsd)",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=3,
        help="Top bonded pairs tracked from last frame (default: 3)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help=f"Output directory (default: {DEFAULT_OUTER_DIR})",
    )
    args = parser.parse_args()

    if args.n_tail < 1:
        raise SystemExit("--n-tail must be at least 1")
    use_count = args.top_count is not None
    if use_count:
        if args.top_count < 1:
            raise SystemExit("--top-count must be at least 1")
        top_fraction = None
        top_count = args.top_count
    else:
        if not (0.0 < args.top_fraction <= 1.0):
            raise SystemExit("--top-fraction must be in (0, 1]")
        top_fraction = args.top_fraction
        top_count = None

    results_dir = os.path.abspath(args.results_dir)
    out_dir = outer_output_dir(args.out_dir or DEFAULT_OUTER_DIR)
    jobs_root = os.path.abspath(args.jobs_root)
    os.makedirs(out_dir, exist_ok=True)

    selections = select_best_per_d(results_dir, args.stage, args.n_tail)
    if not selections:
        raise SystemExit(
            f"No rpatch data found under {results_dir} stage={args.stage}"
        )

    for selection, _parsed in selections:
        gsd_path = gsd_path_for_job(
            jobs_root,
            selection.d,
            args.stage,
            selection.nc,
            selection.epsilon,
            selection.eta,
            args.gsd_name,
        )
        if not os.path.exists(gsd_path):
            raise FileNotFoundError(
                f"GSD not found for D={selection.d}: {gsd_path}"
            )

        frame_rows = analyze_outer_trajectory(
            gsd_path,
            nc=selection.nc,
            pair_col=selection.pair_col,
            top_fraction=top_fraction,
            top_count=top_count,
            top_n=args.top_n,
        )

        result = OuterTrajectoryResult(
            d=selection.d,
            nc=selection.nc,
            epsilon=selection.epsilon,
            eta=selection.eta,
            stage=args.stage,
            pair_index=selection.pair_index,
            pair_label=selection.pair_label,
            gsd_path=gsd_path,
            top_fraction=top_fraction,
            frames=frame_rows,
            top_count=top_count,
        )

        out_path = os.path.join(
            out_dir,
            outer_dat_filename(
                args.stage,
                selection.d,
                top_fraction=top_fraction,
                top_count=top_count,
            ),
        )
        write_outer_dat(result, out_path)
        print(
            f"Wrote {out_path} ({len(frame_rows)} frames, "
            f"pair={selection.pair_label})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
