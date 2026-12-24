#!/usr/bin/env python3
"""Move the two droplets of an equilibrated configuration until they nearly touch.

Left to diffuse, two droplets in a box of a few diameters take a large part of a run
to meet, and the quantity of interest — the ring of binders around their contact — only
begins to form once they do. This places them at contact instead, so a short production
run spends its whole length on the ring.

The droplets are moved along the axis joining their centres, symmetrically about their
midpoint, until the gap between their binder shells equals the bonding distance of the
DyBond reaction; nothing else about the configuration is changed.

Usage, from the experiment directory, after equilibration and before production:

    python scripts/place_droplets.py                 # every production SPoint
    python scripts/place_droplets.py --gap 1.97      # a different contact gap
    python scripts/place_droplets.py --input a.gsd --output b.gsd   # one file
"""

import argparse
import glob
import json
import os

import numpy as np

#: Written into each production SPoint, and named by params/prod/simulation.json.
DEFAULT_OUTPUT_NAME = "init_placed.gsd"
#: The equilibrated trajectory, reached through the link pySNAP puts in each SPoint.
DEFAULT_INPUT_NAME = "equil/trajdump.gsd"
#: Bond types that DyBond creates and breaks; they join droplets, not a droplet's parts.
DYNAMIC_BOND_TYPES = ("RXNAB",)


def droplet_members(num_particles, typeid, types, bond_groups, bond_typeid, bond_types,
                    body=None, dynamic=DYNAMIC_BOND_TYPES):
    """Return each droplet's particle indices, its centerC core first.

    A droplet is everything its core is connected to through static bonds and rigid-body
    membership. The frame's storage order is not used: a rigid system keeps every body's
    constituents after all the free particles, so a droplet need not be contiguous.

    num_particles: number of particles in the frame.
    typeid: per-particle type indices.
    types: the type names.
    bond_groups: (M, 2) bonded particle indices.
    bond_typeid: per-bond type indices.
    bond_types: the bond type names.
    body: per-particle rigid-body tag (-1 for a free particle), or None.
    dynamic: bond type names to ignore, because they link droplets to one another.
    """
    typeid = np.asarray(typeid)
    parent = np.arange(num_particles)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    static = {i for i, name in enumerate(bond_types) if name not in dynamic}
    for (a, b), t in zip(np.asarray(bond_groups).reshape(-1, 2), np.asarray(bond_typeid)):
        if int(t) in static:
            union(int(a), int(b))
    if body is not None:
        for i, tag in enumerate(np.asarray(body)):
            if tag >= 0 and tag != i:
                union(i, int(tag))

    cores = np.flatnonzero(typeid == types.index("centerC"))
    if cores.size != 2:
        raise ValueError(f"expected 2 droplets, found {cores.size} centerC particles")
    roots = np.array([find(i) for i in range(num_particles)])
    if roots[cores[0]] == roots[cores[1]]:
        raise ValueError("the two cores are joined by static bonds")
    groups = []
    for core in cores:
        others = np.flatnonzero((roots == roots[core]) & (np.arange(num_particles) != core))
        groups.append(np.concatenate([[core], others]).astype(int))
    unattached = num_particles - sum(g.size for g in groups)
    if unattached:
        raise ValueError(f"{unattached} particles are attached to neither core")
    return groups


def contact_separation(positions, groups, centers, gap):
    """Return the centre-to-centre distance that leaves `gap` between binder shells.

    positions: (N, 3) particle positions.
    groups: each droplet's particle indices, core first.
    centers: (2, 3) droplet centre positions.
    gap: distance to leave between the outermost shells of the two droplets.
    """
    radii = [np.linalg.norm(positions[group] - center, axis=1).max()
             for group, center in zip(groups, centers)]
    return float(radii[0] + radii[1] + gap)


def place(positions, groups, box, separation):
    """Return positions with the two droplets set `separation` apart, centre to centre.

    Each droplet moves by half the correction along the axis joining the centres, so
    their midpoint does not move. Positions are wrapped back into the box.

    positions: (N, 3) particle positions.
    groups: each droplet's particle indices, core first.
    box: the three box lengths.
    separation: the centre-to-centre distance to impose.
    """
    positions = np.array(positions, dtype=float)
    box = np.asarray(box, dtype=float)[:3]
    centers = np.array([positions[group[0]] for group in groups])

    axis = centers[1] - centers[0]
    axis -= box * np.round(axis / box)  # nearest image of droplet 1 from droplet 0
    distance = np.linalg.norm(axis)
    if distance == 0.0:
        raise ValueError("the two droplet centres coincide")
    direction = axis / distance

    shift = 0.5 * (separation - distance) * direction
    for sign, group in zip((-1.0, 1.0), groups):
        positions[group] += sign * shift

    # Keep each droplet whole: wrap by its centre, not particle by particle.
    for group in groups:
        positions[group] -= box * np.round(positions[group[0]] / box)
    return positions


def wrap_into_box(positions, box):
    """Return positions inside the box, with the image flags that unwrap them.

    A droplet whose centre sits near an edge reaches past it, and HOOMD refuses a
    configuration with a particle outside the box. Wrapping each particle and recording
    how far it was moved keeps the geometry intact: unwrapped = wrapped + image * box.

    positions: (N, 3) particle positions.
    box: the three box lengths.
    """
    positions = np.asarray(positions, dtype=float)
    box = np.asarray(box, dtype=float)[:3]
    images = np.round(positions / box)
    return positions - images * box, images.astype(np.int32)


def closest_binder_pair(positions, groups, binders, box):
    """Return the shortest distance between binders of the two droplets.

    positions: (N, 3) particle positions.
    groups: each droplet's particle indices, core first.
    binders: boolean mask, true for the reactive binder particles.
    box: the three box lengths.
    """
    box = np.asarray(box, dtype=float)[:3]
    sides = [positions[group[binders[group]]] for group in groups]
    separations = sides[0][:, None, :] - sides[1][None, :, :]
    separations -= box * np.round(separations / box)
    return float(np.linalg.norm(separations, axis=-1).min())


def contact_distances(params_dir="params"):
    """Return {sorted (typeA, typeB): distance at which that pair's potential turns on}.

    A pair listed under "rcuts" turns on at that cutoff; any other pair at the class's
    default_r_cut. A pair with zero epsilon carries no potential and is left out.

    params_dir: the experiment's params directory, holding pairs.json.
    """
    with open(os.path.join(params_dir, "pairs.json")) as f:
        pairs = json.load(f)
    contacts = {}
    for info in pairs.values():
        if not isinstance(info, dict) or "params" not in info:
            continue
        default_cut = float(info.get("options", {}).get("default_r_cut", 0.0))
        cuts = {key: float(entry[2]) for key, entry in info.get("rcuts", {}).items()}
        for key, (type_a, type_b, pair) in info["params"].items():
            if float(pair.get("epsilon", 0.0)) == 0.0:
                continue
            contacts[tuple(sorted((type_a, type_b)))] = cuts.get(key, default_cut)
    return contacts


def worst_margin(positions, groups, typeid, types, box, contacts):
    """Return the smallest (closest approach - turn-on distance) over cross-droplet pairs.

    Negative means some particle of one droplet starts inside the repulsive range of a
    particle of the other. Type pairs absent from `contacts`, or with a zero distance,
    carry no potential and are ignored.

    positions: (N, 3) particle positions.
    groups: each droplet's particle indices, core first.
    typeid: per-particle type indices.
    types: the type names.
    box: the three box lengths.
    contacts: {sorted (typeA, typeB): distance at which that pair's potential turns on}.
    """
    positions = np.asarray(positions, dtype=float)
    typeid = np.asarray(typeid)
    box = np.asarray(box, dtype=float)[:3]
    first, second = groups
    worst = np.inf
    for ta in np.unique(typeid[first]):
        left = positions[first[typeid[first] == ta]]
        for tb in np.unique(typeid[second]):
            contact = contacts.get(tuple(sorted((types[ta], types[tb]))), 0.0)
            if contact <= 0.0:
                continue
            right = positions[second[typeid[second] == tb]]
            separations = left[:, None, :] - right[None, :, :]
            separations -= box * np.round(separations / box)
            closest = np.linalg.norm(separations, axis=-1).min()
            worst = min(worst, float(closest - contact))
    return worst


def minimum_safe_separation(positions, groups, typeid, types, box, contacts,
                            tolerance=1e-3):
    """Return the closest the droplet centres may come with no cross pair overlapping.

    Bisects on the centre separation, measuring the placed configuration each time. The
    upper bound assumes every particle lies on the contact axis, which is always safe;
    the bisection tightens it to the actual geometry.

    positions: (N, 3) particle positions.
    groups: each droplet's particle indices, core first.
    typeid: per-particle type indices.
    types: the type names.
    box: the three box lengths.
    contacts: {sorted (typeA, typeB): distance at which that pair's potential turns on}.
    tolerance: accepted error in the returned separation.
    """
    positions = np.asarray(positions, dtype=float)
    typeid = np.asarray(typeid)
    box_lengths = np.asarray(box, dtype=float)[:3]
    radius = {}
    for group in groups:
        # Minimum image: a droplet near an edge arrives split across the box.
        offsets = positions[group] - positions[group[0]]
        offsets -= box_lengths * np.round(offsets / box_lengths)
        distances = np.linalg.norm(offsets, axis=1)
        for t in np.unique(typeid[group]):
            name = types[t]
            radius[name] = max(radius.get(name, 0.0),
                               float(distances[typeid[group] == t].max()))

    high = max([radius[a] + radius[b] + contacts.get(tuple(sorted((a, b))), 0.0)
                for a in radius for b in radius], default=0.0)
    if high >= 0.5 * box_lengths.min():
        raise ValueError(f"the pair needs up to {high:.2f} between centres, beyond half "
                         f"the box ({0.5 * box_lengths.min():.2f}), where each droplet "
                         f"would meet the other's periodic image")
    low = 0.0

    def margin(separation):
        placed = place(positions, groups, box, separation)
        return worst_margin(placed, groups, typeid, types, box, contacts)

    if margin(high) < 0.0:
        raise ValueError(f"no safe separation found below {high:.2f}")
    while high - low > tolerance:
        middle = 0.5 * (low + high)
        if margin(middle) >= 0.0:
            high = middle
        else:
            low = middle
    return high


def place_at_bonding_distance(positions, groups, binders, box, target,
                              minimum_separation=0.0,
                              tolerance=1e-6, max_steps=20):
    """Return positions with the droplets' closest binder pair `target` apart.

    The binders sit on a sphere, so the pair nearest the contact axis is farther apart
    than the gap between the shells: how much farther depends on how densely the
    surface is covered. Rather than predict it, this moves the droplets and measures,
    correcting until the closest pair is at the bonding distance.

    positions: (N, 3) particle positions.
    groups: each droplet's particle indices, core first.
    binders: boolean mask, true for the reactive binder particles.
    box: the three box lengths.
    target: the distance the closest binder pair should end up at.
    minimum_separation: the closest the centres may come.
    tolerance: accepted error in that distance.
    max_steps: give up after this many corrections.
    """
    box_lengths = np.asarray(box, dtype=float)[:3]
    centers = np.array([positions[group[0]] for group in groups])
    axis = centers[1] - centers[0]
    axis -= box_lengths * np.round(axis / box_lengths)
    separation = float(np.linalg.norm(axis))

    placed = positions
    for _ in range(max_steps):
        placed = place(positions, groups, box, separation)
        closest = closest_binder_pair(placed, groups, binders, box)
        if abs(closest - target) <= tolerance:
            return placed, separation, closest
        # Moving the centres together closes the gap by the same amount, to first order.
        wanted = separation - (closest - target)
        if wanted <= minimum_separation:
            # Sparse coverage: the nearest pair cannot reach the target without the
            # cores overlapping. Stop at contact; the binders are mobile and will find
            # each other from there.
            placed = place(positions, groups, box, minimum_separation)
            closest = closest_binder_pair(placed, groups, binders, box)
            return placed, minimum_separation, closest
        separation = wanted
    return placed, separation, closest


def place_file(input_path, output_path, gap, contacts, verbose=True):
    """Write a one-frame GSD with the droplets of `input_path`'s last frame at contact.

    input_path: a GSD trajectory to take the final frame from.
    output_path: the GSD file to write.
    gap: the distance to put the closest binder pair at.
    contacts: {sorted (typeA, typeB): turn-on distance}, from contact_distances; no
        cross-droplet pair is placed inside its own.
    verbose: print what was done.
    """
    import gsd.hoomd

    with gsd.hoomd.open(input_path) as traj:
        if len(traj) == 0:
            raise ValueError(f"{input_path} holds no frames")
        frame = traj[-1]

    types = list(frame.particles.types)
    typeid = np.asarray(frame.particles.typeid)
    groups = droplet_members(frame.particles.N, typeid, types, frame.bonds.group,
                             frame.bonds.typeid, list(frame.bonds.types),
                             body=frame.particles.body)
    box = frame.configuration.box
    binders = np.isin(typeid, [types.index(name) for name in types
                               if name.startswith("patch")])
    centers = np.array([frame.particles.position[group[0]] for group in groups])
    before = centers[1] - centers[0]
    before -= np.asarray(box[:3]) * np.round(before / np.asarray(box[:3]))

    original = np.asarray(frame.particles.position, dtype=float)
    minimum = minimum_safe_separation(original, groups, typeid, types, box, contacts)
    positions, separation, closest = place_at_bonding_distance(
        original, groups, binders, box, gap, minimum_separation=minimum)
    margin = worst_margin(positions, groups, typeid, types, box, contacts)
    if margin < -1e-6:
        raise RuntimeError(f"{input_path}: placement overlaps by {-margin:.3f}")
    wrapped, images = wrap_into_box(positions, box)
    frame.particles.position = wrapped
    frame.particles.image = images

    with gsd.hoomd.open(output_path, "w") as out:
        out.append(frame)

    if verbose:
        limited = " (held at excluded-volume contact)" if separation <= minimum else ""
        print(f"{output_path}: droplets of {groups[0].size} and {groups[1].size} particles, "
              f"centre separation {np.linalg.norm(before):.1f} -> {separation:.1f}"
              f"{limited}, closest binder pair {closest:.2f}, worst overlap margin "
              f"{margin:+.3f} (timestep {frame.configuration.step})")
    return separation


def default_gap(params_dir="params"):
    """Return the DyBond bond rest length, the natural distance to leave at contact.

    DyBond takes the rest length from the bond potential it forms, so the value is read
    from bonds.json for the first reaction's bond potential and bond type.

    params_dir: the experiment's params directory, holding prod/dybond.json and bonds.json.
    """
    with open(os.path.join(params_dir, "prod", "dybond.json")) as f:
        reaction = next(iter(json.load(f)["specs"].values()))
    with open(os.path.join(params_dir, "bonds.json")) as f:
        potential = json.load(f)["specs"][reaction["bond"]]
    return float(potential["params"][reaction["bond_typename"]]["r0"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", help="one GSD to read (default: each production SPoint)")
    parser.add_argument("--output", help="the GSD to write, with --input")
    parser.add_argument("--gap", type=float,
                        help="distance between the binder shells (default: the "
                             "DyBond bond rest length from params/prod/dybond.json)")
    parser.add_argument("--params-dir", default="params")
    parser.add_argument("--spoints", default="prod/spoints/*",
                        help="production SPoint directories to place (a glob)")
    args = parser.parse_args()

    gap = args.gap if args.gap is not None else default_gap(args.params_dir)
    contacts = contact_distances(args.params_dir)

    if args.input:
        if not args.output:
            parser.error("--input needs --output")
        place_file(args.input, args.output, gap, contacts)
        return

    spoints = sorted(p for p in glob.glob(args.spoints) if os.path.isdir(p))
    if not spoints:
        parser.error(f"no SPoint directories match {args.spoints}")
    for spoint in spoints:
        place_file(os.path.join(spoint, DEFAULT_INPUT_NAME),
                   os.path.join(spoint, DEFAULT_OUTPUT_NAME), gap, contacts)


if __name__ == "__main__":
    main()
