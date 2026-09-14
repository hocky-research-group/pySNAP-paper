#!/usr/bin/env python3
"""Reconfigure the D-dependent params for a colloid geometry (D, N).

The molecule *coordinates* are written by generate_colloid_molecule.py. This script
updates everything else in the params/ tree that depends on the colloid diameter D or
the molecule names {D}C{N}A / {D}C{N}B:

  - particles.json : centerC diameter -> D, and its mass as D^3 at fixed density
  - integrator.json: centerC Langevin gamma in proportion to D, as Stokes drag is
  - pairs.json     : per-pair  delta = (d_i + d_j)/2 - sigma ,  rcut = delta + default_r_cut
                     (reproduces the existing D=100 values; beads keep delta 0 / default rcut)
  - bonds.json     : Cbond delta -> (d_centerC + d_anchor)/2 - sigma, the colloid radius
                     that the centre-to-anchor bond has to span
  - box.json       : vol_frac_mols -> ["{D}C{N}A", "{D}C{N}B"], and box_length -> 4 D,
                     a starting box that holds two colloids before equilibration
                     compresses it to the target packing fraction

Every quantity is an absolute function of D that reproduces the shipped D = 100 values,
so the script may be run again on a params tree it has already configured.
"""
import argparse
import json
from pathlib import Path

#: The shipped D = 100 geometry, which fixes the scalings below: from it the colloid
#: mass follows its volume at fixed density, its drag follows Stokes, and the starting
#: box is four diameters across, which is the 400 the D = 100 example uses.
REF_DIAMETER = 100.0
REF_MASS = 1000.0
REF_GAMMA = 1.0
BOX_LENGTHS_PER_DIAMETER = 4.0


def load(p):
    return json.loads(Path(p).read_text())


def save(p, obj):
    Path(p).write_text(json.dumps(obj, indent=4) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Patch D-dependent params for a colloid geometry.")
    ap.add_argument("--diameter", type=float, required=True)
    ap.add_argument("--num-anchors", type=int, required=True)
    ap.add_argument("--params-dir", type=Path, default=Path("params"))
    args = ap.parse_args()

    D = args.diameter
    N = args.num_anchors
    pdir = args.params_dir
    d_int = int(round(D))
    name_a, name_b = f"{d_int}C{N}A", f"{d_int}C{N}B"

    # --- particles.json: centerC diameter = D, mass as its volume at fixed density ---
    particles = load(pdir / "particles.json")
    types = particles["types"]
    diams = list(particles["diameters"])
    diams[types.index("centerC")] = int(D) if float(D).is_integer() else D
    particles["diameters"] = diams
    masses = list(particles["mass"])
    mass = REF_MASS * (D / REF_DIAMETER) ** 3
    masses[types.index("centerC")] = round(mass, 6)
    particles["mass"] = masses
    save(pdir / "particles.json", particles)
    dmap = {t: diams[i] for i, t in enumerate(types)}

    # --- pairs.json: recompute delta + rcut from diameters ---
    pairs = load(pdir / "pairs.json")
    for _cls, info in pairs.items():
        if not isinstance(info, dict) or "params" not in info:
            continue
        default_rcut = info.get("options", {}).get("default_r_cut", 0.0)
        rcuts = {}
        for key, val in info["params"].items():
            type_a, type_b, pdict = val[0], val[1], val[2]
            sigma = pdict.get("sigma", 1.0)
            delta = (dmap[type_a] + dmap[type_b]) / 2.0 - sigma
            if delta < 0:
                delta = 0.0
            pdict["delta"] = delta
            if delta > 0:
                rcuts[key] = [type_a, type_b, delta + default_rcut]
        info["rcuts"] = rcuts
    save(pdir / "pairs.json", pairs)

    # --- integrator.json: drag on the colloid grows with its size ---
    # Stokes drag is proportional to the diameter, so a fixed gamma would give
    # droplets of every size the same diffusion coefficient.
    integrator = load(pdir / "integrator.json")
    gamma = REF_GAMMA * (D / REF_DIAMETER)
    integrator["method"]["gamma"]["centerC"] = round(gamma, 6)
    save(pdir / "integrator.json", integrator)

    # --- bonds.json: the centre-to-anchor bond spans the colloid radius ---
    # Anchors sit on the colloid surface, so the Cbond rest length grows with D the
    # same way a pair separation does. Left at the D = 100 value the bond is wrong by
    # tens of sigma, and minimization ejects particles from the box.
    bonds = load(pdir / "bonds.json")
    cbond_rest = None
    for _cls, info in bonds.get("specs", {}).items():
        params = info.get("params", {})
        if "Cbond" not in params:
            continue
        # Harmonic: the anchor sits on the colloid surface, and the pair WCA holds it
        # just outside. A FENE bond would diverge a few tenths of a sigma further out,
        # which hundreds of anchors eventually find.
        cbond_rest = (dmap["centerC"] + dmap["anchor"]) / 2.0
        params["Cbond"]["r0"] = cbond_rest
        params["Cbond"].pop("delta", None)
    save(pdir / "bonds.json", bonds)

    # --- box.json: molecule names, and a starting box that holds two colloids ---
    # Equilibration compresses this box to the target packing fraction, so it only has
    # to be dilute enough for the initial lattice placement to fit the molecules.
    box = load(pdir / "box.json")
    box["vol_frac_mols"] = [name_a, name_b]
    box["box_length"] = BOX_LENGTHS_PER_DIAMETER * D
    save(pdir / "box.json", box)

    print(f"Configured geometry D={D} N={N} -> molecules {name_a} / {name_b}")
    print(f"  centerC diameter -> {dmap['centerC']}, mass -> {masses[types.index('centerC')]}")
    print("  pair delta/rcut recomputed: delta=(d_i+d_j)/2 - sigma, rcut=delta+default_r_cut")
    print(f"  Cbond rest length -> {cbond_rest}")
    print(f"  centerC Langevin gamma -> {gamma}")
    print(f"  starting box_length -> {box['box_length']} (compressed to eta during equilibration)")


if __name__ == "__main__":
    main()
