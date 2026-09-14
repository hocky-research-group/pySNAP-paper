#!/usr/bin/env python3
"""Measure the adhesion patch's outer radius at each droplet diameter and fit c*sqrt(D).

In every frame, the binding sites joined by dynamic bonds between the two droplets are
measured by their distance from the axis through the two droplet centres. The outer
radius is the mean of the five largest of those distances. A diameter's value is the mean
over its final 50 frames, with the standard deviation over the same frames, and the fit
r = c*sqrt(D) is least squares through the origin.

    python analyze/outer_radius_vs_D.py <run dir> [<run dir> ...] --out results/data

Each run directory holds params/particles.json, from which D is read, and
prod/spoints/*/trajdump.gsd. Writes one time series per diameter,
rpatch_outer_prod_topn5_D{D}.dat, and the summary rpatch_outer_topn5_vs_D.dat.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import gsd.hoomd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir,
                                "scripts"))
from place_droplets import droplet_members  # noqa: E402

TOP_COUNT = 5
TAIL_FRAMES = 50
BOND_NAME = "RXNAB"


def minimum_image(delta, box):
    """Return separations wrapped to the nearest periodic image.

    delta: (..., 3) separation vectors.
    box: the three box lengths.
    """
    return delta - box * np.round(delta / box)


def bonded_sites(frame, droplet):
    """Return the indices of binding sites in dynamic bonds between the two droplets.

    frame: a gsd.hoomd.Frame.
    droplet: per-particle droplet index, 0 or 1.
    """
    names = list(frame.bonds.types)
    if BOND_NAME not in names:
        return np.array([], dtype=int), 0
    groups = np.asarray(frame.bonds.group)[np.asarray(frame.bonds.typeid)
                                           == names.index(BOND_NAME)]
    between = groups[droplet[groups[:, 0]] != droplet[groups[:, 1]]]
    return np.unique(between), len(between)


def outer_radius(frame, cores, droplet, top_count=TOP_COUNT):
    """Return (outer radius, bonded sites, inter-droplet bonds) for one frame.

    frame: a gsd.hoomd.Frame.
    cores: the two droplet core indices.
    droplet: per-particle droplet index.
    top_count: how many of the farthest sites to average.
    """
    box = np.asarray(frame.configuration.box[:3], dtype=float)
    position = np.asarray(frame.particles.position, dtype=float)
    sites, n_bonds = bonded_sites(frame, droplet)
    if sites.size == 0:
        return float("nan"), 0, 0
    separation = minimum_image(position[cores[1]] - position[cores[0]], box)
    axis = separation / np.linalg.norm(separation)
    midpoint = position[cores[0]] + 0.5 * separation
    offsets = minimum_image(position[sites] - midpoint, box)
    radial = offsets - np.outer(offsets @ axis, axis)
    distances = np.linalg.norm(radial, axis=1)
    count = min(top_count, distances.size)
    farthest = np.partition(distances, distances.size - count)[-count:]
    return float(farthest.mean()), int(sites.size), int(n_bonds)


def diameter_of(run):
    """Return the droplet diameter from a run's params/particles.json.

    run: the run directory.
    """
    particles = json.load(open(os.path.join(run, "params", "particles.json")))
    return float(particles["diameters"][particles["types"].index("centerC")])


def analyse(run):
    """Return (D, SPoint name, rows) for one run; rows are (step, frame, r, sites, bonds).

    run: the run directory.
    """
    diameter = diameter_of(run)
    trajectory = glob.glob(os.path.join(run, "prod", "spoints", "*", "trajdump.gsd"))
    if len(trajectory) != 1:
        raise ValueError(f"{run}: expected one production trajectory, found {trajectory}")
    rows = []
    with gsd.hoomd.open(trajectory[0]) as traj:
        first = traj[0]
        groups = droplet_members(first.particles.N, first.particles.typeid,
                                 list(first.particles.types), first.bonds.group,
                                 first.bonds.typeid, list(first.bonds.types),
                                 body=first.particles.body)
        droplet = np.empty(first.particles.N, dtype=int)
        for index, group in enumerate(groups):
            droplet[group] = index
        cores = [group[0] for group in groups]
        for index, frame in enumerate(traj):
            r, sites, bonds = outer_radius(frame, cores, droplet)
            if sites and sites != 2 * bonds:
                raise ValueError(f"{run} frame {index}: {sites} sites for {bonds} bonds; "
                                 "a site is in more than one dynamic bond")
            if np.isfinite(r) and r >= diameter / 2 + 1.5:
                raise ValueError(f"{run} frame {index}: outer radius {r:.2f} is beyond "
                                 f"the binding-site shell at R + 1.5 = {diameter / 2 + 1.5}")
            rows.append((int(frame.configuration.step), index, r, sites, bonds))
    return diameter, os.path.basename(os.path.dirname(trajectory[0])), rows


def fit_sqrt(diameters, radii):
    """Return c of the least-squares fit r = c*sqrt(D) through the origin.

    diameters: droplet diameters.
    radii: outer radii.
    """
    x = np.sqrt(np.asarray(diameters, dtype=float))
    y = np.asarray(radii, dtype=float)
    return float(x @ y / (x @ x))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", help="run directories, one per diameter")
    parser.add_argument("--out", default="results/data", help="output directory")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    summary = []
    for run in args.runs:
        diameter, spoint, rows = analyse(run)
        d = int(round(diameter))
        with open(os.path.join(args.out, f"rpatch_outer_prod_topn{TOP_COUNT}_D{d}.dat"),
                  "w") as f:
            f.write(f"# stage=prod D={d} spoint={spoint}\n")
            f.write(f"# run={os.path.abspath(run)}\n")
            f.write(f"# top_count={TOP_COUNT}\n")
            f.write("# timestep frame_index r_outer n_bonded_sites n_bonds_between\n")
            for step, index, r, sites, bonds in rows:
                f.write(f"{step} {index} {r:.6g} {sites} {bonds}\n")
        tail = np.array([r for _, _, r, _, _ in rows[-TAIL_FRAMES:]], dtype=float)
        tail = tail[np.isfinite(tail)]
        mean, std = float(tail.mean()), float(tail.std())
        bonds = np.mean([b for *_, b in rows[-TAIL_FRAMES:]])
        summary.append((d, spoint, mean, std))
        print(f"D={d}: {len(rows)} frames; last {TAIL_FRAMES}: r_outer {mean:.4f} "
              f"± {std:.4f}, {bonds:.1f} bonds between the droplets")

    coefficient = fit_sqrt([row[0] for row in summary], [row[2] for row in summary])
    path = os.path.join(args.out, f"rpatch_outer_topn{TOP_COUNT}_vs_D.dat")
    with open(path, "w") as f:
        f.write(f"# stage=prod n_tail_frames={TAIL_FRAMES} n_tail_used={TAIL_FRAMES} "
                f"top_count={TOP_COUNT}\n")
        f.write(f"# fit r_outer = c * sqrt(D), c = {coefficient:g}\n")
        f.write("# D nc epsilon eta pair_index pair_label r_outer r_outer_std\n")
        for d, spoint, mean, std in sorted(summary):
            fields = dict(part.rsplit("_", 1) for part in
                          ["epsilon_" + spoint.split("epsilon_")[1].split("_eta")[0],
                           "eta_" + spoint.split("eta_")[1].split("_nc")[0],
                           "nc_" + spoint.split("nc_")[1]])
            f.write(f"{d} {fields['nc']} {float(fields['epsilon']):g} "
                    f"{float(fields['eta']):g} 1 mol0(A)-mol1(B) {mean:g} {std:g}\n")
    print(f"fit r_outer = c * sqrt(D): c = {coefficient:.5g}; wrote {path}")


if __name__ == "__main__":
    main()
