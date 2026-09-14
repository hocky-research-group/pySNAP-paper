#!/usr/bin/env python3
"""Render every snapshot the paper's figures need, with OVITO Pro.

Run once, under OVITO Pro's own interpreter, from this directory:

    ovitos render_snapshots.py                 # everything it can find
    ovitos render_snapshots.py --only mixture  # one figure's snapshots

Images land in figures/snapshots/ as PNG and are read by paper_figures.ipynb, which
does the rest in plain Python. Keeping the two apart means the figures can be rebuilt,
and the data panels changed, without OVITO Pro or a GPU; only a change of view or
colouring needs this script run again.

Particles take the colours of paper_style.PARTICLE_COLOURS, so a species looks the same
in a snapshot as in a plot. OSPRay, which renders these, ships with OVITO Pro and not with
the free `ovito` Python package.
"""

import argparse
import ast
import sys
from pathlib import Path

import numpy as np
from ovito.io import import_file
from ovito.modifiers import (DeleteSelectedModifier, InvertSelectionModifier,
                             PythonScriptModifier, SelectTypeModifier)
from ovito.vis import OSPRayRenderer, Viewport

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUTPUT = HERE / "snapshots"

#: Particle radii by type, for every example. Types not named here take DEFAULT_RADIUS.
RADII = {
    "centerNC": 2.5,
    "centerC": None,      # the droplet core; set from the geometry being drawn
    "centertpeg": 0.5,
}
DEFAULT_RADIUS = 0.5

#: What to render. Each entry names a frame under the repository, the image to write,
#: and how to look at it. `palette` names a colour table in paper_style laid over
#: PARTICLE_COLOURS.
SNAPSHOTS = [
    # Fig. 9A inset: a gel at the fastest binding rate. The trajectory is 1.7 GB, so the
    # render reads its last frame, extracted to figures/frames/.
    # Every particle is drawn, patches included, as in the mixture snapshots
    # (mixture/analyze/snapshot_config.py).
    dict(figure="NC", name="nc_gel_kon50",
         glob="figures/frames/nc_kon50_last.gsd",
         keep=None, camera=(-1.0, -1.0, -0.8), fov=35.0, size=(900, 900),
         palette="NANOCRYSTAL_COLOURS"),
    # Fig. 10B: the mixture across the composition sweep, from each run's last frame
    # extracted to figures/frames/ (the trajectories are several GB).
    *[dict(figure="mixture", name=f"mixture_nc{nc}",
           glob=f"figures/frames/mixture_nc{nc}_last.gsd",
           keep=None, camera=(-1.0, -1.0, -0.8), fov=35.0, size=(900, 900),
           palette="NANOCRYSTAL_COLOURS")
      for nc in (400, 800, 1200, 1600, 1800, 2000)],
    # Fig. 11A: a droplet pair, binders and anchors on the surface, from the last frame of
    # the rigid-core D = 100 production, made whole and laid along x by prepare_frames.py
    # (its tether beads sit inside the core). The camera looks across that axis, so the
    # two droplets sit level in the image.
    dict(figure="emulsion", name="droplet_pair_D100",
         glob="figures/frames/rigid_D100_whole.gsd",
         keep=None, camera=(0.0, -1.0, -0.35), fov=24.0, size=(1400, 900),
         core_radius=50.0, hide_cell=True, zoom=2.2),
    # Fig. 11A inset: the adhesion ring side on, from the pair's own view direction, close
    # up on the neck. The ring reaches 15 sigma from the axis, so a field 36 sigma across
    # lets it span almost the full height.
    dict(figure="emulsion", name="droplet_ring_D100",
         glob="figures/frames/rigid_D100_whole.gsd",
         keep=None, camera=(0.0, -1.0, -0.35), size=(900, 900),
         core_radius=50.0, hide_cell=True,
         look_at=(0.0, 0.0, 0.0), view_width=36.0, distance=400.0),
]


def style_colours():
    """Return ({table name: {type name: (r, g, b)}}, default rgb) from paper_style.

    Read from the source rather than imported: paper_style imports matplotlib, which
    OVITO's interpreter does not carry.
    """
    tree = ast.parse((HERE / "paper_style.py").read_text())
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id.endswith("_COLOURS") or node.targets[0].id == "DEFAULT_PARTICLE_COLOUR":
                values[node.targets[0].id] = ast.literal_eval(node.value)

    def rgb(hex_colour):
        return tuple(int(hex_colour[i:i + 2], 16) / 255.0 for i in (1, 3, 5))

    tables = {table: {name: rgb(value) for name, value in entries.items()}
              for table, entries in values.items() if isinstance(entries, dict)}
    return tables, rgb(values["DEFAULT_PARTICLE_COLOUR"])


PALETTES, DEFAULT_COLOUR = style_colours()


def style_particles(frame, data, core_radius, hide_cell, colours):
    """Give every particle its type's radius and colour, and hide bonds (and the cell).

    frame: the frame being computed, unused.
    data: OVITO's data collection, modified in place.
    core_radius: radius for the droplet core, whose size varies by geometry.
    hide_cell: do not draw the simulation box.
    colours: {type name: (r, g, b)}; types not named take DEFAULT_COLOUR.
    """
    del frame
    types = data.particles_.particle_types_
    names = {ptype.id: ptype.name for ptype in types.types}
    for ptype in types.types_:
        ptype.color = colours.get(ptype.name, DEFAULT_COLOUR)
    radii = {**RADII, "centerC": core_radius}
    data.particles_.create_property("Radius", data=np.array(
        [float(radii.get(names[int(t)], DEFAULT_RADIUS) or DEFAULT_RADIUS)
         for t in np.asarray(types)], dtype=np.float32))
    if data.particles.bonds is not None:
        data.particles_.bonds_.vis.enabled = False
    if hide_cell and data.cell is not None:
        data.cell_.vis.enabled = False


def render(spec, trajectory, image):
    """Render the last frame of one trajectory.

    spec: an entry of SNAPSHOTS.
    trajectory: the GSD file to read.
    image: the PNG to write.
    """
    pipeline = import_file(str(trajectory))
    frames = int(pipeline.source.num_frames)
    if frames <= 0:
        raise RuntimeError(f"{trajectory} holds no frames")

    core_radius = spec.get("core_radius", 0.5)
    hide_cell = spec.get("hide_cell", False)
    colours = {**PALETTES["PARTICLE_COLOURS"], **PALETTES.get(spec.get("palette"), {})}
    pipeline.modifiers.append(PythonScriptModifier(
        function=lambda frame, data: style_particles(frame, data, core_radius, hide_cell, colours)))
    if spec.get("keep"):
        # Select the types to keep, invert, and delete: what is left is the selection.
        pipeline.modifiers.append(SelectTypeModifier(
            operate_on="particles", types=set(spec["keep"])))
        pipeline.modifiers.append(InvertSelectionModifier())
        pipeline.modifiers.append(DeleteSelectedModifier())

    pipeline.add_to_scene()
    try:
        viewport = Viewport(type=Viewport.Type.Perspective)
        viewport.camera_dir = spec["camera"]
        pipeline.compute(frames - 1)
        if "look_at" in spec:
            # A close-up: the camera sits `distance` back from `look_at` along the view
            # direction, with a field of view `view_width` across at that point.
            direction = np.asarray(spec["camera"], dtype=float)
            direction /= np.linalg.norm(direction)
            viewport.camera_pos = np.asarray(spec["look_at"]) - spec["distance"] * direction
            viewport.fov = 2.0 * np.arctan(0.5 * spec["view_width"] / spec["distance"])
        else:
            viewport.fov = np.deg2rad(spec["fov"])
            viewport.zoom_all()
            # zoom_all frames the whole scene, the box included even when it is not drawn;
            # narrowing the field of view after it brings the particles up to fill the image.
            viewport.fov = viewport.fov / spec.get("zoom", 1.0)
        viewport.render_image(filename=str(image), size=spec["size"],
                              frame=frames - 1, background=(1.0, 1.0, 1.0),
                              renderer=OSPRayRenderer())
    finally:
        pipeline.remove_from_scene()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", help="render one figure's snapshots: NC, mixture, emulsion")
    parser.add_argument("--repo", type=Path, default=REPO,
                        help="where to look for the trajectories")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    rendered, missing = 0, []
    for spec in SNAPSHOTS:
        if args.only and spec["figure"] != args.only:
            continue
        matches = sorted(Path(args.repo).glob(spec["glob"]))
        image = args.output / f"{spec['name']}.png"
        if not matches:
            missing.append(spec["glob"])
            continue
        print(f"rendering {spec['name']} from {matches[0].relative_to(args.repo)}")
        render(spec, matches[0], image)
        rendered += 1

    print(f"\n{rendered} image(s) in {args.output}")
    if missing:
        print("no trajectory yet for:")
        for pattern in missing:
            print(f"  {pattern}")
    return 0 if rendered else 1


if __name__ == "__main__":
    sys.exit(main())
