#!/usr/bin/env python3
"""Project each patchA local chain onto its slice plane on one aligned panel."""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from typing import Any

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_RPATCH_CODE = _SCRIPT_DIR
_DBONDT_CODE = os.path.join(_SCRIPT_DIR, "..", "dbondt_code")
_NPATCH_CODE = os.path.join(_SCRIPT_DIR, "..", "npatch_code")
for _p in (_RPATCH_CODE, _DBONDT_CODE, _NPATCH_CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from calculate_dbondt_batch import (  # noqa: E402
    derive_layout_from_gsd,
    parse_job_dirname,
    verify_frame0_layout,
)
from npatch_analysis import (  # noqa: E402
    SystemLayout,
    build_bond_counts,
    infer_particles_per_molecule,
    pair_label,
    select_top_pairs,
)
from rpatch_analysis import (  # noqa: E402
    anchor_index_for_patch,
    extract_ring_geometry,
    minimum_image,
    patch_slice_basis,
    project_to_patch_slice,
)
from rpatch_naming import (  # noqa: E402
    DEFAULT_STAGE,
    RING_SLICE_FILENAME,
    VALID_D,
    resolve_projection_context,
)

COLOR_PATCH_A = "#2166ac"
COLOR_ANCHOR = "#666666"
COLOR_PATCH_B = "#b2182b"
COLOR_CBOND = "#1b7837"
COLOR_LIGAND = "#7570b3"
COLOR_RXNAB = "#d95f02"
COLOR_CENTERC = "black"
COLOR_COM = "#1a1a1a"
COLOR_RADIUS_LINE = "0.45"


def load_frame_and_geometry(
    gsd_path: str,
    nc: int,
    *,
    frame_spec: str | int = "last",
    particles_per_molecule: int | None = None,
) -> tuple[Any, SystemLayout, Any, dict[str, Any], int]:
    try:
        import gsd.hoomd  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Missing dependency 'gsd'. Install with e.g. `pip install gsd`."
        ) from e

    with gsd.hoomd.open(gsd_path, "r") as traj:
        if len(traj) < 1:
            raise ValueError(f"empty trajectory: {gsd_path}")

        ppm = particles_per_molecule
        if ppm is None:
            ppm = infer_particles_per_molecule(traj[0], nc)
        layout = SystemLayout(nc=nc, particles_per_molecule=ppm)
        verify_frame0_layout(traj[0], layout)

        if frame_spec == "last":
            fi = len(traj) - 1
        else:
            fi = int(frame_spec)
            if fi < 0 or fi >= len(traj):
                raise ValueError(
                    f"frame index {fi} out of range [0, {len(traj) - 1}]"
                )

        frame = traj[fi]
        counts = build_bond_counts(frame, layout)
        top_pairs = select_top_pairs(counts, layout, n=1)
        if not top_pairs:
            raise ValueError("no RXNAB-bonded cross-species colloid pair in frame")

        pair = top_pairs[0]
        geometry = extract_ring_geometry(frame, layout, pair)
        geometry["layout"] = layout
        step = int(frame.configuration.step)
        return frame, layout, pair, geometry, step


def _mic_relative(pos: np.ndarray, ref: np.ndarray, box_L: np.ndarray) -> np.ndarray:
    return minimum_image(pos - ref, box_L)


def _proj(
    rel: np.ndarray, e_axis: np.ndarray, e_radial: np.ndarray
) -> tuple[float, float]:
    return project_to_patch_slice(rel, e_axis, e_radial)


def _segment(
    ax,
    rel_a: np.ndarray,
    rel_b: np.ndarray,
    e_axis: np.ndarray,
    e_radial: np.ndarray,
    *,
    color: str,
    lw: float = 1.0,
    zorder: int = 2,
) -> None:
    x1, y1 = _proj(rel_a, e_axis, e_radial)
    x2, y2 = _proj(rel_b, e_axis, e_radial)
    ax.plot([x1, x2], [y1, y2], color=color, lw=lw, zorder=zorder)


def plot_ring_slice_projection(
    geometry: dict[str, Any],
    pos: np.ndarray,
    *,
    pair,
    layout: SystemLayout,
    n_bonds: int,
    step: int,
    out_path: str,
    colloid_radius: float,
    dpi: int = 150,
) -> str:
    import matplotlib.pyplot as plt

    frame_data = geometry["frame"]
    mid = frame_data["mid"]
    axis = frame_data["axis"]
    box_L = frame_data["box_L"]
    idx_a, idx_b = geometry["centers"]
    edges = geometry["rxnab_edges"]

    def rel(idx: int) -> np.ndarray:
        return _mic_relative(pos[idx], mid, box_L)

    rel_center_a = rel(idx_a)
    x_center_a = float(np.dot(rel_center_a, axis / np.linalg.norm(axis)))

    fig, ax = plt.subplots(figsize=(6.5, 5.2), constrained_layout=True)
    n_plotted = 0
    first_basis: tuple[np.ndarray, np.ndarray] | None = None
    proj_patch_a_x: list[float] = []
    proj_patch_a_y: list[float] = []

    for pa, pb in edges:
        rel_patch_a = rel(pa)
        basis = patch_slice_basis(axis, rel_patch_a)
        if basis is None:
            warnings.warn(
                f"patchA {pa} lies on colloid axis; skipping slice",
                stacklevel=1,
            )
            continue

        e_axis, e_radial = basis
        if first_basis is None:
            first_basis = (e_axis, e_radial)

        anchor_a = anchor_index_for_patch(pa, layout)
        anchor_b = anchor_index_for_patch(pb, layout)
        rel_anchor_a = rel(anchor_a)
        rel_anchor_b = rel(anchor_b)
        rel_patch_b = rel(pb)

        _segment(
            ax,
            rel_center_a,
            rel_anchor_a,
            e_axis,
            e_radial,
            color=COLOR_CBOND,
            zorder=1,
        )
        _segment(
            ax,
            rel_anchor_a,
            rel_patch_a,
            e_axis,
            e_radial,
            color=COLOR_LIGAND,
            zorder=2,
        )
        _segment(
            ax,
            rel_patch_a,
            rel_patch_b,
            e_axis,
            e_radial,
            color=COLOR_RXNAB,
            lw=1.2,
            zorder=3,
        )
        _segment(
            ax,
            rel_anchor_b,
            rel_patch_b,
            e_axis,
            e_radial,
            color=COLOR_LIGAND,
            zorder=2,
        )
        _segment(
            ax,
            rel(idx_b),
            rel_anchor_b,
            e_axis,
            e_radial,
            color=COLOR_CBOND,
            zorder=1,
        )

        for rel_pt, color, ms, zorder in (
            (rel_anchor_a, COLOR_ANCHOR, 5, 4),
            (rel_anchor_b, COLOR_ANCHOR, 5, 4),
            (rel_patch_b, COLOR_PATCH_B, 7, 5),
        ):
            x, y = _proj(rel_pt, e_axis, e_radial)
            ax.plot(x, y, "o", ms=ms, color=color, zorder=zorder)

        patch_a_x, patch_a_y = _proj(rel_patch_a, e_axis, e_radial)
        ax.plot(
            patch_a_x,
            patch_a_y,
            "o",
            ms=7,
            color=COLOR_PATCH_A,
            zorder=5,
        )
        proj_patch_a_x.append(patch_a_x)
        proj_patch_a_y.append(patch_a_y)

        n_plotted += 1

    if n_plotted == 0:
        raise ValueError("no plottable patchA slices (all degenerate)")
    assert first_basis is not None

    e_axis0, e_radial0 = first_basis
    cx, cy = _proj(rel_center_a, e_axis0, e_radial0)
    ax.plot(cx, cy, "o", ms=9, color=COLOR_CENTERC, zorder=6)

    com_x = float(np.mean(proj_patch_a_x))
    com_y = float(np.mean(proj_patch_a_y))

    ax.axvline(
        x_center_a + colloid_radius,
        color=COLOR_RADIUS_LINE,
        ls="--",
        lw=1.2,
        zorder=0,
    )

    ax.set_xlim(-4, 2)
    ax.set_ylim(5, 20)
    ax.set_aspect("auto")
    ax.set_xlabel(r"Colloid-axis component")
    ax.set_ylabel(r"In-plane radial toward patchA")
    ax.set_title(
        f"Patch-slice projection | {pair_label(pair, layout)} | "
        f"{n_bonds} bonds | step={step}"
    )
    ax.grid(True, alpha=0.25)

    # Draw patchA COM last so the star sits above all blue patch markers.
    ax.plot(
        com_x,
        com_y,
        "*",
        ms=14,
        color=COLOR_COM,
        markeredgecolor=COLOR_COM,
        clip_on=False,
        zorder=30,
    )

    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Plot aligned patch-slice projections for each patchA in the "
            "top-RXNAB colloid pair at one trajectory frame."
        )
    )
    parser.add_argument(
        "--D",
        type=int,
        default=None,
        choices=sorted(VALID_D),
        help=(
            "Colloid diameter (50, 100, 150, 200). Sets default "
            "jobs-dir=./jobs{D}/{stage} and output parent "
            "./results/rpatch/projection_{D}/ (or .../projection_{D}/{stage}/)."
        ),
    )
    parser.add_argument(
        "--stage",
        type=str,
        default=DEFAULT_STAGE,
        help=(
            "Simulation stage subdirectory under jobs{D}/ "
            f"(default: {DEFAULT_STAGE}). Non-default stages write to "
            "./results/rpatch/projection_{D}/{stage}/."
        ),
    )
    parser.add_argument(
        "--job-dir",
        type=str,
        required=True,
        help=(
            "Job directory containing trajdump.gsd (full path or name under "
            "./jobs{D}/{stage}/ when --D is set)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=(
            "Parent output directory for projection PNGs "
            "(default: ./results/rpatch/projection_{D}/ or "
            ".../projection_{D}/{stage}/; job name appended as subfolder)"
        ),
    )
    parser.add_argument(
        "--gsd-name",
        type=str,
        default="trajdump.gsd",
        help="Trajectory filename inside job dir (default: trajdump.gsd)",
    )
    parser.add_argument(
        "--frame",
        type=str,
        default="last",
        help="Frame index or 'last' (default: last)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=(
            "Output PNG path (default: "
            ".../projection_{D}/[{stage}/]{job}/ring_slice.png)"
        ),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Figure DPI (default: 150)",
    )
    parser.add_argument(
        "--particles-per-molecule",
        type=int,
        default=None,
        help="Override particles per colloid molecule (default: infer from GSD)",
    )
    args = parser.parse_args()

    try:
        d_val, job_dir, out_dir = resolve_projection_context(
            d=args.D,
            stage=args.stage,
            job_dir_arg=args.job_dir,
            output_dir=args.output_dir,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    gsd_path = os.path.join(job_dir, args.gsd_name)
    if not os.path.isfile(gsd_path):
        raise SystemExit(f"Trajectory not found: {gsd_path}")

    base = os.path.basename(os.path.normpath(job_dir))
    params = parse_job_dirname(base)
    if params is not None:
        nc = params.nc
    else:
        # new colloid_D*_N* layout: nc is not in the dir name — derive from the GSD
        nc, _ppm = derive_layout_from_gsd(gsd_path)

    frame_spec: str | int = "last" if args.frame == "last" else int(args.frame)
    frame, layout, pair, geometry, step = load_frame_and_geometry(
        gsd_path,
        nc,
        frame_spec=frame_spec,
        particles_per_molecule=args.particles_per_molecule,
    )

    n_bonds = len(geometry["rxnab_edges"])
    out_path = args.out or os.path.join(out_dir, RING_SLICE_FILENAME)
    pos = np.asarray(frame.particles.position, dtype=np.float64)
    plot_ring_slice_projection(
        geometry,
        pos,
        pair=pair,
        layout=layout,
        n_bonds=n_bonds,
        step=step,
        out_path=out_path,
        colloid_radius=0.5 * float(d_val),
        dpi=args.dpi,
    )
    print(
        f"Wrote {out_path} "
        f"({pair_label(pair, layout)}, {n_bonds} bonds, step={step})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
