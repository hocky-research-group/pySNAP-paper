#!/usr/bin/env python3
"""Prepare a droplet-pair frame for rendering: both droplets whole, centred, along x.

A production frame stores particles wrapped into the periodic box, so a droplet near an
edge is drawn in pieces and the pair can appear in opposite corners. This writes one frame
in which each droplet is whole around its core, the second droplet is the image nearest the
first, their midpoint is at the origin, and the axis through the two cores lies along x,
so a fixed camera sees both droplets and the adhesion patch between them. Droplets are
found through bonds and rigid bodies (place_droplets.droplet_members), not by distance,
since binding sites in the patch are nearly as close to one core as to the other.

    python prepare_frames.py <in.gsd> <out.gsd>

The output is for pictures only: image flags are cleared and particles may lie outside
the box.
"""

import sys
from pathlib import Path

import numpy as np
import gsd.hoomd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "emulsion_rigid_core" / "scripts"))
from place_droplets import droplet_members  # noqa: E402


def minimum_image(delta, box):
    """Return separations wrapped to the nearest periodic image.

    delta: (..., 3) separation vectors.
    box: the three box lengths.
    """
    return delta - box * np.round(delta / box)


def rotation_to_x(axis):
    """Return the rotation matrix taking the unit vector `axis` onto +x.

    axis: a unit 3-vector.
    """
    x = np.array([1.0, 0.0, 0.0])
    v = np.cross(axis, x)
    c = float(np.dot(axis, x))
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([-1.0, -1.0, 1.0])
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + k + k @ k / (1.0 + c)


def main():
    source, destination = sys.argv[1], sys.argv[2]
    with gsd.hoomd.open(source) as traj:
        frame = traj[-1]
    box = np.asarray(frame.configuration.box[:3], dtype=float)
    position = np.asarray(frame.particles.position, dtype=float)
    groups = droplet_members(frame.particles.N, frame.particles.typeid,
                             list(frame.particles.types), frame.bonds.group,
                             frame.bonds.typeid, list(frame.bonds.types),
                             body=frame.particles.body)

    whole = np.empty_like(position)
    cores = []
    for group in groups:
        core = position[group[0]]
        whole[group] = core + minimum_image(position[group] - core, box)
        cores.append(core)
    shift = minimum_image(cores[1] - cores[0], box) - (cores[1] - cores[0])
    whole[groups[1]] += shift
    first, second = whole[groups[0][0]], whole[groups[1][0]]
    axis = (second - first) / np.linalg.norm(second - first)
    whole = (whole - 0.5 * (first + second)) @ rotation_to_x(axis).T

    frame.particles.position = whole.astype(np.float32)
    frame.particles.image = np.zeros_like(np.asarray(frame.particles.image))
    frame.configuration.box = [float(np.ptp(whole[:, i])) + 10.0 for i in range(3)] + [0, 0, 0]
    with gsd.hoomd.open(destination, "w") as out:
        out.append(frame)
    print(f"{destination}: droplets of {groups[0].size} and {groups[1].size} particles, "
          f"cores {np.linalg.norm(second - first):.2f} apart, now along x")


if __name__ == "__main__":
    main()
