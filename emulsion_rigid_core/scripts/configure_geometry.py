#!/usr/bin/env python3
"""Reconfigure the D-dependent params for a droplet geometry (D, P, n).

The molecule *coordinates* are written by generate_rigid_core_molecule.py. This script
updates everything else in the params/ tree that depends on the colloid diameter D, the
binder count P, or the number of core beads n:

  - particles.json : centerC diameter -> D, and its mass as D^3 at fixed density
  - pairs.json     : per-pair  delta = (d_i + d_j)/2 - sigma ,  rcut = delta + default_r_cut
  - bonds.json     : Tether and Ligand rest lengths, so no bond is born stretched
  - integrator.json: centerC Langevin gamma in proportion to D, as Stokes drag is
  - box.json       : vol_frac_mols -> the molecule names, and box_length -> 4 D

Every quantity is an absolute function of the geometry, so the script may be run again
on a params tree it has already configured.
"""

import argparse
import json
from pathlib import Path

#: Particle types that carry bonds but no pair interaction. The tether beads sit on top
#: of one another at the droplet centre, where even a zero-strength pair evaluates as
#: 0 x inf = NaN, so their pairs are given a cutoff of zero, which drops them from the
#: neighbour list rather than evaluating them. HOOMD refuses a negative cutoff:
#:     For types [('centerC', 'tether')]: Expected a nonnegative real number.
INERT_TYPES = ("tether",)

#: The reference geometry, which fixes the scalings: mass follows the colloid volume at
#: fixed density, drag follows Stokes, and the starting box is four diameters across.
REF_DIAMETER = 100.0
REF_MASS = 1000.0
REF_GAMMA = 1.0
BOX_LENGTHS_PER_DIAMETER = 4.0


def load(path):
    """Return a JSON file as a dict. path: the file to read."""
    return json.loads(Path(path).read_text())


def save(path, obj):
    """Write a dict as JSON. path: the file to write. obj: what to write."""
    Path(path).write_text(json.dumps(obj, indent=4) + "\n")


def bond_spec(bonds, bond_name):
    """Return the bond class parameters defining `bond_name`, from bonds.json."""
    for info in bonds["specs"].values():
        if bond_name in info.get("params", {}):
            return info
    raise KeyError(f"no bond class defines {bond_name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--diameter", type=float, required=True)
    ap.add_argument("--num-patches", type=int, required=True)
    ap.add_argument("--num-cores", type=int, required=True)
    ap.add_argument("--ligand-length", type=float, default=1.0)
    ap.add_argument("--params-dir", type=Path, default=Path("params"))
    args = ap.parse_args()

    D, P, n = args.diameter, args.num_patches, args.num_cores
    pdir = args.params_dir
    d_int = int(round(D))
    name_a, name_b = f"{d_int}C{P}p{n}cA", f"{d_int}C{P}p{n}cB"

    # --- particles.json: centerC diameter = D, mass as its volume at fixed density ---
    particles = load(pdir / "particles.json")
    types = particles["types"]
    center = types.index("centerC")
    diameters = list(particles["diameters"])
    diameters[center] = int(D) if float(D).is_integer() else D
    particles["diameters"] = diameters
    masses = list(particles["mass"])
    masses[center] = round(REF_MASS * (D / REF_DIAMETER) ** 3, 6)
    particles["mass"] = masses
    save(pdir / "particles.json", particles)
    dmap = {t: diameters[i] for i, t in enumerate(types)}

    # --- pairs.json: recompute delta + rcut from the diameters ---
    pairs = load(pdir / "pairs.json")
    for _cls, info in pairs.items():
        if not isinstance(info, dict) or "params" not in info:
            continue
        default_rcut = info.get("options", {}).get("default_r_cut", 0.0)
        rcuts = {}
        for key, val in info["params"].items():
            type_a, type_b, pdict = val[0], val[1], val[2]
            sigma = pdict.get("sigma", 1.0)
            delta = max(0.0, (dmap[type_a] + dmap[type_b]) / 2.0 - sigma)
            pdict["delta"] = delta
            if delta > 0:
                rcuts[key] = [type_a, type_b, delta + default_rcut]
        for i, type_a in enumerate(types):
            for type_b in types[i:]:
                if type_a in INERT_TYPES or type_b in INERT_TYPES:
                    rcuts[f"inert_{type_a}_{type_b}"] = [type_a, type_b, 0.0]
        info["rcuts"] = rcuts
    save(pdir / "pairs.json", pairs)

    # --- bonds.json: rest lengths matching where the generator puts things ---
    # Harmonic throughout, as in Mitra et al.: nothing diverges, and what matters is
    # that no bond is born stretched.
    bonds = load(pdir / "bonds.json")
    spec = bond_spec(bonds, "Tether")
    tether = spec["params"]["Tether"]
    # The anchor rests where it touches the colloid; the binder a ligand further out.
    r_anchor = (dmap["centerC"] + dmap["anchor"]) / 2.0
    tether["r0"] = r_anchor
    spec["params"]["Ligand"]["r0"] = args.ligand_length
    save(pdir / "bonds.json", bonds)

    # --- integrator.json: drag on the colloid grows with its size ---
    integrator = load(pdir / "integrator.json")
    gamma = round(REF_GAMMA * (D / REF_DIAMETER), 6)
    integrator["method"]["gamma"]["centerC"] = gamma
    save(pdir / "integrator.json", integrator)

    # --- box.json: molecule names and a starting box that holds two droplets ---
    box = load(pdir / "box.json")
    box["vol_frac_mols"] = [name_a, name_b]
    box["box_length"] = BOX_LENGTHS_PER_DIAMETER * D
    save(pdir / "box.json", box)

    print(f"Configured D={D} P={P} n={n} -> molecules {name_a} / {name_b}")
    print(f"  centerC diameter -> {dmap['centerC']}, mass -> {masses[center]}, "
          f"gamma -> {gamma}")
    print(f"  Tether rest length -> {tether['r0']} "
          f"(binder at {r_anchor + args.ligand_length})")
    print(f"  starting box_length -> {box['box_length']}")
    print(f"  pairs disabled for {', '.join(INERT_TYPES)}")
    print(f"  anchors per tether bead -> {P // n}")


if __name__ == "__main__":
    main()
