#!/usr/bin/env python3
"""Project ring geometry for the top-RXNAB colloid pair onto axial and side views."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Callable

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
    axial_plane_radii_for_pair,
    extract_ring_geometry,
    minimum_image,
)
from rpatch_naming import (  # noqa: E402
    DEFAULT_STAGE,
    VALID_D,
    expected_particles_per_molecule,
    projection_output_paths,
    resolve_projection_context,
)

from plot_ring_slice_projection import plot_ring_slice_projection  # noqa: E402


Projector = Callable[[np.ndarray], tuple[float, float]]


def _mic_relative(pos: np.ndarray, ref: np.ndarray, box_L: np.ndarray) -> np.ndarray:
    return minimum_image(pos - ref, box_L)


def _make_projectors(
    axis: np.ndarray, e_perp1: np.ndarray, e_perp2: np.ndarray
) -> tuple[Projector, Projector]:
    def axial(rel: np.ndarray) -> tuple[float, float]:
        return float(np.dot(rel, e_perp1)), float(np.dot(rel, e_perp2))

    def side(rel: np.ndarray) -> tuple[float, float]:
        return float(np.dot(rel, axis)), float(np.dot(rel, e_perp1))

    return axial, side


def _set_equal_limits(
    ax,
    xs: list[float],
    ys: list[float],
    *,
    pad_frac: float = 0.08,
) -> None:
    if not xs or not ys:
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        return
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    span = max(xmax - xmin, ymax - ymin, 1e-6)
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    half = 0.5 * span * (1.0 + pad_frac)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal", adjustable="box")


def _plot_panel(
    ax,
    *,
    pos: np.ndarray,
    geometry: dict[str, Any],
    projector: Projector,
    title: str,
    xlabel: str,
    ylabel: str,
    show_centers: bool = True,
    show_anchors: bool = True,
    draw_axis_line: bool = False,
    xlim: tuple[float, float] | None = None,
    panel_text: str | None = None,
    show_legend: bool = False,
    true_size_patches: bool = False,
) -> None:
    from matplotlib.patches import Circle

    frame = geometry["frame"]
    mid = frame["mid"]
    box_L = frame["box_L"]
    layout: SystemLayout = geometry["layout"]

    idx_a, idx_b = geometry["centers"]
    patches_a = geometry["patches_a"]
    patches_b = geometry["patches_b"]
    edges = geometry["rxnab_edges"]

    def rel(idx: int) -> np.ndarray:
        return _mic_relative(pos[idx], mid, box_L)

    def proj_idx(idx: int) -> tuple[float, float]:
        return projector(rel(idx))

    xs: list[float] = []
    ys: list[float] = []

    def track(x: float, y: float) -> None:
        xs.append(x)
        ys.append(y)

    def plot_idx(idx: int, *args, **kwargs) -> None:
        x, y = proj_idx(idx)
        track(x, y)
        ax.plot(x, y, *args, **kwargs)

    for pa, pb in edges:
        x1, y1 = proj_idx(pa)
        x2, y2 = proj_idx(pb)
        ax.plot([x1, x2], [y1, y2], color="0.45", ls="--", lw=1.0, zorder=1)

    for patch_idx in patches_a + patches_b:
        if show_anchors:
            anchor_idx = anchor_index_for_patch(patch_idx, layout)
            x1, y1 = proj_idx(anchor_idx)
            x2, y2 = proj_idx(patch_idx)
            ax.plot([x1, x2], [y1, y2], color="0.65", lw=0.8, zorder=2)

    if draw_axis_line and show_centers:
        ca = projector(rel(idx_a))
        cb = projector(rel(idx_b))
        ax.plot([ca[0], cb[0]], [ca[1], cb[1]], color="0.75", lw=1.2, zorder=0)

    if show_anchors:
        for patch_idx in patches_a + patches_b:
            anchor_idx = anchor_index_for_patch(patch_idx, layout)
            plot_idx(anchor_idx, "o", ms=4, color="0.35", zorder=3)

    def draw_patch(patch_idx: int, color: str) -> None:
        x, y = proj_idx(patch_idx)
        track(x, y)
        if true_size_patches:
            # true bead size: diameter 1 sigma (radius 0.5) in data units
            ax.add_patch(Circle((x, y), 0.5, facecolor=color, edgecolor="0.2",
                                 lw=0.3, zorder=4))
        else:
            ax.plot(x, y, "o", ms=7, color=color, zorder=4)

    for patch_idx in patches_a:
        draw_patch(patch_idx, "#2166ac")
    for patch_idx in patches_b:
        draw_patch(patch_idx, "#b2182b")

    if show_centers:
        plot_idx(idx_a, "o", ms=10, color="black", zorder=5)
        plot_idx(idx_b, "o", ms=10, color="black", zorder=5)

    if xlim is not None:
        ax.set_xlim(xlim)
        if ys:
            pad_frac = 0.08
            ymin, ymax = min(ys), max(ys)
            span = max(ymax - ymin, 1e-6)
            cy = 0.5 * (ymin + ymax)
            half = 0.5 * span * (1.0 + pad_frac)
            ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("auto")
    else:
        _set_equal_limits(ax, xs, ys)
    ax.set_title(title)
    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.grid(True, alpha=0.25)
    if panel_text:
        ax.text(
            0.03,
            0.97,
            panel_text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=10,
        )
    if show_legend:
        ax.plot([], [], "o", ms=4, color="0.35", label="anchor")
        ax.plot([], [], "o", ms=7, color="#2166ac", label="patchA")
        ax.plot([], [], "o", ms=7, color="#b2182b", label="patchB")
        ax.plot([], [], ls="--", color="0.45", lw=1.0, label="RXNAB")
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            borderaxespad=0.0,
            frameon=True,
        )


def _save_single_figure(
    *,
    pos: np.ndarray,
    geometry: dict[str, Any],
    projector: Projector,
    title: str,
    xlabel: str,
    ylabel: str,
    out_path: str,
    dpi: int,
    show_centers: bool,
    show_anchors: bool,
    draw_axis_line: bool,
    xlim: tuple[float, float] | None = None,
    panel_text: str | None = None,
    show_legend: bool = False,
    true_size_patches: bool = False,
) -> None:
    import matplotlib.pyplot as plt

    fig_w = 6.8 if show_legend else 5.5
    fig, ax = plt.subplots(figsize=(fig_w, 5.2))
    _plot_panel(
        ax,
        pos=pos,
        geometry=geometry,
        projector=projector,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        show_centers=show_centers,
        show_anchors=show_anchors,
        draw_axis_line=draw_axis_line,
        xlim=xlim,
        panel_text=panel_text,
        show_legend=show_legend,
        true_size_patches=true_size_patches,
    )
    fig.tight_layout()

    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    save_kw = {"dpi": dpi}
    if show_legend:
        save_kw["bbox_inches"] = "tight"
    fig.savefig(out_path, **save_kw)
    plt.close(fig)


def _axial_radius_text(r_mean: float, r_g: float) -> str:
    if np.isnan(r_mean) or np.isnan(r_g):
        return r"$\langle r \rangle$ = nan" + "\n" + r"$R_g$ = nan"
    return rf"$\langle r \rangle$ = {r_mean:.2f}" + "\n" + rf"$R_g$ = {r_g:.2f}"


def plot_ring_projection(
    geometry: dict[str, Any],
    pos: np.ndarray,
    *,
    frame,
    layout: SystemLayout,
    pair,
    n_bonds: int,
    out_axial: str,
    out_side: str,
    out_slice: str,
    step: int,
    colloid_radius: float,
    dpi: int = 150,
) -> tuple[str, str, str]:
    frame_data = geometry["frame"]
    axial, side = _make_projectors(
        frame_data["axis"], frame_data["e_perp1"], frame_data["e_perp2"]
    )
    r_mean, r_g = axial_plane_radii_for_pair(frame, layout, pair)
    axial_title = f"Axial plot | {n_bonds} dynamic bonds"
    side_title = f"Side plot | {n_bonds} dynamic bonds"

    _save_single_figure(
        pos=pos,
        geometry=geometry,
        projector=axial,
        title=axial_title,
        xlabel=r"$e_{\perp 1}$",
        ylabel=r"$e_{\perp 2}$",
        out_path=out_axial,
        dpi=dpi,
        show_centers=True,
        show_anchors=False,
        draw_axis_line=False,
        panel_text=_axial_radius_text(r_mean, r_g),
        true_size_patches=True,
    )
    _save_single_figure(
        pos=pos,
        geometry=geometry,
        projector=side,
        title=side_title,
        xlabel="axis component",
        ylabel=r"$e_{\perp 1}$ (radial)",
        out_path=out_side,
        dpi=dpi,
        show_centers=False,
        show_anchors=True,
        draw_axis_line=False,
        xlim=(-2.5, 2.5),
        show_legend=True,
    )
    plot_ring_slice_projection(
        geometry,
        pos,
        pair=pair,
        layout=layout,
        n_bonds=n_bonds,
        step=step,
        out_path=out_slice,
        colloid_radius=colloid_radius,
        dpi=dpi,
    )
    return out_axial, out_side, out_slice


def load_frame_and_geometry(
    gsd_path: str,
    nc: int,
    *,
    frame_spec: str | int = "last",
    particles_per_molecule: int | None = None,
    pair_index: int = 1,
    top_n: int = 3,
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
        if pair_index < 1:
            raise ValueError(f"pair_index must be >= 1, got {pair_index}")
        n_track = max(top_n, pair_index)
        top_pairs = select_top_pairs(counts, layout, n=n_track)
        if len(top_pairs) < pair_index:
            raise ValueError(
                f"pair_index {pair_index} out of range; only {len(top_pairs)} "
                "tracked pairs at this frame"
            )

        pair = top_pairs[pair_index - 1]
        geometry = extract_ring_geometry(frame, layout, pair)
        geometry["layout"] = layout
        step = int(frame.configuration.step)
        return frame, layout, pair, geometry, step


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Plot axial, side, and patch-slice projections of the ring formed "
            "by the top-RXNAB colloid pair at one trajectory frame."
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
        "--dpi",
        type=int,
        default=150,
        help="Figure DPI (default: 150)",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="png",
        choices=("png", "pdf", "both"),
        help="Output image format (default: png). 'pdf' gives vector output.",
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
    pos = np.asarray(frame.particles.position, dtype=np.float64)
    ppm = args.particles_per_molecule
    if ppm is None:
        ppm = expected_particles_per_molecule(d_val)
    exts = ("png", "pdf") if args.format == "both" else (args.format,)
    for _ext in exts:
        out_axial, out_side, out_slice = projection_output_paths(out_dir, _ext)
        plot_ring_projection(
            geometry,
            pos,
            frame=frame,
            layout=layout,
            pair=pair,
            n_bonds=n_bonds,
            out_axial=out_axial,
            out_side=out_side,
            out_slice=out_slice,
            step=step,
            colloid_radius=0.5 * float(d_val),
            dpi=args.dpi,
        )
        print(
            f"Wrote {out_axial}, {out_side}, and {out_slice} "
            f"({pair_label(pair, layout)}, {n_bonds} bonds, step={step})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
