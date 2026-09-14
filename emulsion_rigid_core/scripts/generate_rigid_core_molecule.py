#!/usr/bin/env python3
"""Generate droplet molecules whose binders tether to several beads of a rigid core.

Builds {D}C{P}p{n}cA.json and ...B.json with:
  - one centerC of diameter D at the origin, carrying the droplet's mass and its
    excluded volume;
  - n tether beads, also at the origin, constituents of a rigid body with centerC.
    Being rigid they need no bond to hold them there, which is what lets them sit
    exactly on the centre: a bonded force normalises by the separation, so two
    particles at the same point would give 0/0. They interact with nothing;
  - P anchors on a Fibonacci sphere at the colloid surface, each held by a harmonic
    bond to one tether bead, long enough to span the droplet radius, so an anchor keeps
    its distance from the centre but slides freely over the surface;
  - P binders one ligand length further out, each bonded to its anchor, with an angle
    bead-anchor-binder that keeps the binder pointing radially outward.

Splitting the tethers across n beads is a performance measure, not a physical one.
HOOMD stores bonds in a per-particle table and gives each particle one thread, which
loops over that particle's bonds; tether every anchor to a single particle and one
thread does all P iterations while the rest do one, and the bonded forces come to
dominate the step. The beads are coincident, so the geometry is exactly what it would
be with one: every tether has the same length, and every angle the same vertex.

The busiest particle ends up with about max(n, P/n) bonds, fewest at n = sqrt(P). See
README.md for the measured sweep.
"""

import argparse
import json
from pathlib import Path

import numpy as np

# Particle type indices from params/particles.json
TYPE_CENTERC = 0
TYPE_TETHER = 1
TYPE_ANCHOR = 2
TYPE_PATCHA = 3
TYPE_PATCHB = 4

# Bond type indices from params/bonds.json
BOND_TETHER = 0   # tether bead-anchor, spanning the droplet radius
BOND_LIGAND = 2   # anchor-binder

# Angle type index from params/angles.json
ANGLE_RADIAL = 0  # tether bead-anchor-binder, holding the binder radial


def fibonacci_directions(count):
    """Return `count` unit vectors spread evenly over the sphere.

    count: how many directions to generate.
    """
    golden_ratio = (1.0 + np.sqrt(5.0)) / 2.0
    directions = np.zeros((count, 3), dtype=float)
    for k in range(count):
        theta = 2.0 * np.pi * k / golden_ratio
        phi = np.arccos(1.0 - 2.0 * (k + 0.5) / count)
        directions[k] = [
            np.cos(theta) * np.sin(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(phi),
        ]
    return directions


def build_molecule(diameter, num_patches, num_cores, ligand_length, patch_typeid,
                   anchor_diameter=1.0):
    """Return one droplet molecule as a pySNAP molecule dictionary.

    diameter: colloid diameter D.
    num_patches: binders on the surface, P.
    num_cores: tether beads sharing the anchors, n; must divide P.
    ligand_length: how far a binder sits outside its anchor.
    patch_typeid: the particle type for this droplet's binders (A or B).
    anchor_diameter: anchor bead diameter, which sets where the surface is.
    """
    if num_cores < 1:
        raise ValueError(f"num_cores must be at least 1, got {num_cores}")
    if num_patches % num_cores:
        raise ValueError(
            f"num_cores ({num_cores}) must divide num_patches ({num_patches}); "
            "each tether bead carries an equal share of the anchors")

    r_anchor = (diameter + anchor_diameter) / 2.0   # anchor touching the colloid
    r_binder = r_anchor + ligand_length
    directions = fibonacci_directions(num_patches)

    # Layout: centerC, the tether beads, the anchors, then the binders.
    first_anchor = 1 + num_cores
    first_binder = first_anchor + num_patches
    num_particles = first_binder + num_patches

    positions = np.zeros((num_particles, 3), dtype=float)
    typeid = np.zeros(num_particles, dtype=int)
    typeid[0] = TYPE_CENTERC
    typeid[1:first_anchor] = TYPE_TETHER
    typeid[first_anchor:first_binder] = TYPE_ANCHOR
    typeid[first_binder:] = patch_typeid
    positions[first_anchor:first_binder] = r_anchor * directions
    positions[first_binder:] = r_binder * directions

    per_core = num_patches // num_cores
    bond_groups = []
    bond_typeid = []
    angle_groups = []
    angle_typeid = []
    for patch in range(num_patches):
        bead = 1 + patch // per_core
        anchor = first_anchor + patch
        binder = first_binder + patch
        bond_groups.append([bead, anchor])
        bond_typeid.append(BOND_TETHER)
        bond_groups.append([anchor, binder])
        bond_typeid.append(BOND_LIGAND)
        angle_groups.append([bead, anchor, binder])
        angle_typeid.append(ANGLE_RADIAL)

    _validate(positions, num_cores, num_patches, r_anchor, r_binder, bond_groups)

    return {
        "num_molecules": "!vi_nc",
        # centerC and the tether beads form the rigid core; everything after is free.
        "rigid": num_cores,
        "particle_typeid": typeid.tolist(),
        "particle_positions": positions.tolist(),
        "bond_typeid": bond_typeid,
        "bond_groups": bond_groups,
        "angle_typeid": angle_typeid,
        "angle_groups": angle_groups,
        "thermalize": False,
    }


def _validate(positions, num_cores, num_patches, r_anchor, r_binder, bond_groups):
    """Check the geometry the rest of the parameters assume.

    positions: the molecule's particle positions.
    num_cores: tether beads, n.
    num_patches: binders, P.
    r_anchor: the radius anchors sit at.
    r_binder: the radius binders sit at.
    bond_groups: the bonded pairs, as index pairs.
    """
    first_anchor = 1 + num_cores
    first_binder = first_anchor + num_patches
    if np.any(np.linalg.norm(positions[:first_anchor], axis=1) > 0):
        raise AssertionError("centerC and the tether beads must sit at the centre")
    anchors = np.linalg.norm(positions[first_anchor:first_binder], axis=1)
    binders = np.linalg.norm(positions[first_binder:], axis=1)
    if not np.allclose(anchors, r_anchor) or not np.allclose(binders, r_binder):
        raise AssertionError(f"anchors must sit at {r_anchor} and binders at {r_binder}")
    counts = {}
    for a, b in bond_groups:
        counts[a] = counts.get(a, 0) + 1
        counts[b] = counts.get(b, 0) + 1
    busiest = max(counts.values())
    expected = max(num_patches // num_cores, 2)
    if busiest > expected:
        raise AssertionError(
            f"a particle carries {busiest} bonds, more than the {expected} expected")


def molecule_name(diameter, num_patches, num_cores, variant):
    """Return the molecule file stem, e.g. 100C800p40cA.

    diameter: colloid diameter D.
    num_patches: binders, P.
    num_cores: tether beads, n.
    variant: "A" or "B".
    """
    return f"{int(round(diameter))}C{num_patches}p{num_cores}c{variant}"


def write_molecule(molecule, path):
    """Write one molecule dictionary as JSON. path: the file to write."""
    Path(path).write_text(json.dumps(molecule, indent=4) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--diameter", type=float, required=True)
    parser.add_argument("--num-patches", type=int, required=True)
    parser.add_argument("--num-cores", type=int, required=True,
                        help="tether beads sharing the anchors; must divide --num-patches")
    parser.add_argument("--ligand-length", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, default=Path("params/molecules"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for variant, patch_typeid in (("A", TYPE_PATCHA), ("B", TYPE_PATCHB)):
        molecule = build_molecule(args.diameter, args.num_patches, args.num_cores,
                                  args.ligand_length, patch_typeid)
        name = molecule_name(args.diameter, args.num_patches, args.num_cores, variant)
        write_molecule(molecule, args.output_dir / f"{name}.json")
        print(f"{name}.json: {len(molecule['particle_typeid'])} particles, "
              f"{len(molecule['bond_groups'])} bonds, "
              f"{len(molecule['angle_groups'])} angles, rigid core of "
              f"{args.num_cores}, {args.num_patches // args.num_cores} anchors per bead")


if __name__ == "__main__":
    main()
