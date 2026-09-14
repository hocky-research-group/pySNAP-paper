#!/usr/bin/env python3
"""Render last-frame OVITO snapshots in a 2×3 nc comparison panel.

Run from the repository root with OVITO Pro:

    ovitos analyze/plot_last_frame_comparison.py
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
from ovito.io import import_file
from ovito.modifiers import PythonScriptModifier
from ovito.qt_compat import QtWidgets
from ovito.vis import OSPRayRenderer, Viewport

SNAPSHOT_DIR = Path(__file__).resolve().parent
ANALYZE_DIR = SNAPSHOT_DIR.parent
for path in (SNAPSHOT_DIR, ANALYZE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from molecule_utils import nt_from_nc  # noqa: E402
from batch_config import find_spoint  # noqa: E402

from snapshot_config import (  # noqa: E402
    BACKGROUND,
    BASE_DIR,
    CAMERA_DIR,
    CAMERA_FOV_DEG,
    DEFAULT_ETA,
    DEFAULT_EPSILON,
    DEFAULT_RADIUS,
    FIG_DPI,
    FOLDER_PATTERN,
    IMAGE_SIZE,
    NC_PANEL_LIST,
    NCOLS,
    NROWS,
    OUTPUT_DIR,
    OUTPUT_FILENAME,
    PANEL_FIGSIZE_SCALE,
    RADIUS_BY_TYPE,
    REPO_ROOT,
    TRAJ_FILENAME,
)


def panel_title(nc: int) -> str:
    return f"{nc} NCs, {nt_from_nc(nc)} tPEGs"


def traj_path(jobs_dir: Path, epsilon: float, eta: float, nc: int) -> Optional[Path]:
    """Resolve the trajectory for (epsilon, eta, nc) by discovering the SPoint folder."""
    sp = find_spoint(jobs_dir, nc, epsilon=epsilon, eta=eta, traj_filename=TRAJ_FILENAME)
    if sp is None:
        return None
    return sp["traj"]


def _apply_radius_from_type(
    frame: int,
    data,
    radius_by_type: Dict[str, float],
    default_radius: float,
) -> None:
    del frame
    type_prop = data.particles["Particle Type"]
    type_ids = np.asarray(type_prop)
    type_id_to_name = {ptype.id: ptype.name for ptype in type_prop.types}
    radii = np.array(
        [
            float(radius_by_type.get(type_id_to_name[int(tid)], default_radius))
            for tid in type_ids
        ],
        dtype=np.float32,
    )
    data.particles_.create_property("Radius", data=radii)


def render_last_frame_image(
    gsd_path: Path,
    image_path: Path,
    radius_by_type: Dict[str, float],
    default_radius: float,
    width: int,
    height: int,
) -> None:
    pipeline = import_file(str(gsd_path))
    num_frames = int(pipeline.source.num_frames)
    if num_frames <= 0:
        raise RuntimeError("Trajectory contains no frames")

    pipeline.modifiers.append(
        PythonScriptModifier(
            function=lambda frame, data: _apply_radius_from_type(
                frame, data, radius_by_type, default_radius
            )
        )
    )
    pipeline.add_to_scene()
    try:
        viewport = Viewport(type=Viewport.Type.Perspective)
        viewport.camera_dir = CAMERA_DIR
        viewport.fov = np.deg2rad(CAMERA_FOV_DEG)
        last_frame = num_frames - 1
        pipeline.compute(last_frame)
        viewport.zoom_all()
        renderer = OSPRayRenderer()
        viewport.render_image(
            filename=str(image_path),
            size=(width, height),
            frame=last_frame,
            background=BACKGROUND,
            renderer=renderer,
        )
    finally:
        pipeline.remove_from_scene()


def make_comparison_figure(
    nc_list: List[int],
    cell_images: Dict[int, Optional[Path]],
    out_path: Path,
    nrows: int,
    ncols: int,
) -> None:
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(PANEL_FIGSIZE_SCALE * ncols, PANEL_FIGSIZE_SCALE * nrows),
        squeeze=False,
    )

    for idx, nc in enumerate(nc_list):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(panel_title(nc), fontsize=14)

        image_path = cell_images.get(nc)
        if image_path is None or not image_path.is_file():
            ax.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax.transAxes)
            continue
        ax.imshow(plt.imread(image_path))

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def parse_nc_list(nc_list_str: str) -> List[int]:
    return [int(x.strip()) for x in nc_list_str.split(",") if x.strip()]


def main() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if QtWidgets.QApplication.instance() is None:
        QtWidgets.QApplication([])

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs-dir", type=Path, default=BASE_DIR)
    parser.add_argument(
        "--nc-list",
        default=",".join(str(nc) for nc in NC_PANEL_LIST),
        help="Comma-separated nc values in panel order (row-major)",
    )
    parser.add_argument("--epsilon", type=float, default=DEFAULT_EPSILON)
    parser.add_argument("--eta", type=float, default=DEFAULT_ETA)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / OUTPUT_FILENAME)
    parser.add_argument("--nrows", type=int, default=NROWS)
    parser.add_argument("--ncols", type=int, default=NCOLS)
    args = parser.parse_args()

    jobs_dir = args.jobs_dir.resolve()
    out_path = args.out.resolve()
    nc_list = parse_nc_list(args.nc_list)

    if len(nc_list) != args.nrows * args.ncols:
        raise ValueError(
            f"nc-list length ({len(nc_list)}) must equal nrows*ncols "
            f"({args.nrows * args.ncols})"
        )
    if not jobs_dir.is_dir():
        raise FileNotFoundError(f"Jobs directory not found: {jobs_dir}")

    width, height = IMAGE_SIZE
    cell_images: Dict[int, Optional[Path]] = {}

    with tempfile.TemporaryDirectory(prefix="ovito_snapshots_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for nc in nc_list:
            gsd_path = traj_path(jobs_dir, args.epsilon, args.eta, nc)
            if gsd_path is None or not gsd_path.is_file():
                print(f"[warn] Missing trajectory for nc={nc} under {jobs_dir}")
                cell_images[nc] = None
                continue
            image_path = tmp_path / f"nc_{nc}.png"
            print(f"[info] Rendering nc={nc}: {gsd_path}")
            try:
                render_last_frame_image(
                    gsd_path,
                    image_path,
                    RADIUS_BY_TYPE,
                    DEFAULT_RADIUS,
                    width,
                    height,
                )
            except Exception as exc:
                print(f"[warn] Failed {gsd_path}: {exc}")
                cell_images[nc] = None
                continue
            cell_images[nc] = image_path

        print(f"[info] Saving {out_path}")
        make_comparison_figure(
            nc_list=nc_list,
            cell_images=cell_images,
            out_path=out_path,
            nrows=args.nrows,
            ncols=args.ncols,
        )


if __name__ == "__main__":
    main()
