#!/usr/bin/env python3
"""Generate colloid molecule JSON files for HOOMD simulations.

Builds {D}C{N}A.json and {D}C{N}B.json with:
  - centerC colloid (diameter D) at the origin
  - N anchors on a Fibonacci sphere at the colloid surface
  - N patches extending radially outward by ligand_length
  - Cbond (centerC-anchor), Ligand (anchor-patch), Cangle (centerC-anchor-patch)
"""

import argparse
import json
from pathlib import Path

import numpy as np

# Particle type indices from params/particles.json
TYPE_CENTERC = 0
TYPE_ANCHOR = 1
TYPE_PATCHA = 2
TYPE_PATCHB = 3

# Bond type indices from params/bonds.json
BOND_CBOND = 0
BOND_LIGAND = 2

# Angle type index from params/angles.json
ANGLE_CANGLE = 0


def fibonacci_directions(num_anchors: int) -> np.ndarray:
    """Return unit direction vectors for a spherical Fibonacci lattice."""
    golden_ratio = (1.0 + np.sqrt(5.0)) / 2.0
    directions = np.zeros((num_anchors, 3), dtype=float)
    for k in range(num_anchors):
        theta = 2.0 * np.pi * k / golden_ratio
        phi = np.arccos(1.0 - 2.0 * (k + 0.5) / num_anchors)
        directions[k] = [
            np.cos(theta) * np.sin(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(phi),
        ]
    return directions


def build_colloid_molecule(
    diameter: float,
    num_anchors: int,
    patch_typeid: int,
    d_anchor: float = 1.0,
    ligand_length: float = 1.0,
) -> dict:
    """Build a molecule dict matching the nyut_simulate molecule schema."""
    r_anchor = diameter / 2.0 + d_anchor / 2.0
    r_patch = r_anchor + ligand_length

    directions = fibonacci_directions(num_anchors)
    num_particles = 2 * num_anchors + 1

    particle_positions = np.zeros((num_particles, 3), dtype=float)
    particle_typeid = np.zeros(num_particles, dtype=int)
    particle_typeid[0] = TYPE_CENTERC

    for i in range(num_anchors):
        anchor_idx = i + 1
        patch_idx = num_anchors + i + 1
        direction = directions[i]

        particle_typeid[anchor_idx] = TYPE_ANCHOR
        particle_typeid[patch_idx] = patch_typeid
        particle_positions[anchor_idx] = r_anchor * direction
        particle_positions[patch_idx] = r_patch * direction

    bond_groups = []
    bond_typeid = []
    for i in range(1, num_anchors + 1):
        bond_groups.append([0, i])
        bond_typeid.append(BOND_CBOND)
    for i in range(1, num_anchors + 1):
        bond_groups.append([i, num_anchors + i])
        bond_typeid.append(BOND_LIGAND)

    angle_groups = [[0, i, num_anchors + i] for i in range(1, num_anchors + 1)]
    angle_typeid = [ANGLE_CANGLE] * num_anchors

    _validate_molecule(
        particle_positions,
        num_anchors,
        r_anchor,
        r_patch,
        ligand_length,
    )

    return {
        "num_molecules": "!vi_nc",
        "particle_typeid": particle_typeid.tolist(),
        "particle_positions": particle_positions.tolist(),
        "bond_typeid": bond_typeid,
        "bond_groups": bond_groups,
        "angle_typeid": angle_typeid,
        "angle_groups": angle_groups,
        "thermalize": False,
    }


def _validate_molecule(
    positions: np.ndarray,
    num_anchors: int,
    r_anchor: float,
    r_patch: float,
    ligand_length: float,
    tol: float = 1e-9,
) -> None:
    """Sanity-check geometry before writing JSON."""
    center = positions[0]
    if np.linalg.norm(center) > tol:
        raise ValueError("centerC must be at the origin")

    for i in range(1, num_anchors + 1):
        anchor = positions[i]
        patch = positions[num_anchors + i]
        anchor_dist = np.linalg.norm(anchor)
        patch_dist = np.linalg.norm(patch)
        ligand_dist = np.linalg.norm(patch - anchor)

        if not np.isclose(anchor_dist, r_anchor, rtol=0, atol=tol):
            raise ValueError(
                f"Anchor {i} distance {anchor_dist} != expected {r_anchor}"
            )
        if not np.isclose(patch_dist, r_patch, rtol=0, atol=tol):
            raise ValueError(
                f"Patch {i} distance {patch_dist} != expected {r_patch}"
            )
        if not np.isclose(ligand_dist, ligand_length, rtol=0, atol=tol):
            raise ValueError(
                f"Ligand {i} length {ligand_dist} != expected {ligand_length}"
            )

        patch_idx = num_anchors + i
        if len({0, i, patch_idx}) != 3:
            raise ValueError("Angle indices must be distinct")


def _format_position(value: float) -> str:
    return f"{value:.5f}"


def write_molecule_json(path: Path, molecule: dict) -> None:
    """Write molecule JSON with NC-style formatting."""
    lines = ["{ "]
    lines.append('    "num_molecules": "!vi_nc",')
    lines.append("")
    lines.append(
        "    \"particle_typeid\": "
        + json.dumps(molecule["particle_typeid"])
        + ","
    )
    lines.append('    "particle_positions": [')
    for idx, pos in enumerate(molecule["particle_positions"]):
        x, y, z = (_format_position(v) for v in pos)
        comma = "," if idx < len(molecule["particle_positions"]) - 1 else ""
        lines.append(f"        [{x:>9}, {y:>9}, {z:>9}]{comma}")
    lines.append("    ],")
    lines.append("")
    lines.append(
        "    \"bond_typeid\": " + json.dumps(molecule["bond_typeid"]) + ","
    )
    lines.append('    "bond_groups": [')
    bond_groups = molecule["bond_groups"]
    for idx in range(0, len(bond_groups), 5):
        chunk = bond_groups[idx : idx + 5]
        chunk_str = ", ".join(f"[{a}, {b}]" for a, b in chunk)
        comma = "," if idx + 5 < len(bond_groups) else ""
        lines.append(f"        {chunk_str}{comma}")
    lines.append("    ],")
    lines.append("")
    lines.append(
        "    \"angle_typeid\": " + json.dumps(molecule["angle_typeid"]) + ","
    )
    lines.append('    "angle_groups": [')
    angle_groups = molecule["angle_groups"]
    for idx in range(0, len(angle_groups), 3):
        chunk = angle_groups[idx : idx + 3]
        chunk_str = ", ".join(f"[{a}, {b}, {c}]" for a, b, c in chunk)
        comma = "," if idx + 3 < len(angle_groups) else ""
        lines.append(f"        {chunk_str}{comma}")
    lines.append("    ],")
    lines.append("")
    lines.append("    \"thermalize\": false")
    lines.append("}")
    path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate colloid molecule JSON files (A and B variants)."
    )
    parser.add_argument(
        "--diameter",
        type=float,
        default=100.0,
        help="Colloid diameter D (default: 100)",
    )
    parser.add_argument(
        "--num-anchors",
        type=int,
        default=200,
        help="Number of surface anchors N (default: 200)",
    )
    parser.add_argument(
        "--ligand-length",
        type=float,
        default=1.0,
        help="Initial anchor-patch center-to-center distance (default: 1)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("params/molecules"),
        help="Output directory (default: params/molecules)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.diameter <= 0:
        raise ValueError("diameter must be positive")
    if args.num_anchors < 1:
        raise ValueError("num-anchors must be at least 1")
    if args.ligand_length <= 0:
        raise ValueError("ligand-length must be positive")

    d_int = int(round(args.diameter))
    n_int = int(args.num_anchors)
    stem = f"{d_int}C{n_int}"
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    mol_a = build_colloid_molecule(
        args.diameter,
        args.num_anchors,
        TYPE_PATCHA,
        ligand_length=args.ligand_length,
    )
    mol_b = build_colloid_molecule(
        args.diameter,
        args.num_anchors,
        TYPE_PATCHB,
        ligand_length=args.ligand_length,
    )

    path_a = output_dir / f"{stem}A.json"
    path_b = output_dir / f"{stem}B.json"
    write_molecule_json(path_a, mol_a)
    write_molecule_json(path_b, mol_b)

    num_particles = 2 * args.num_anchors + 1
    r_anchor = args.diameter / 2.0 + 0.5
    r_patch = r_anchor + args.ligand_length
    print(f"Wrote {path_a}")
    print(f"Wrote {path_b}")
    print(f"Particles per molecule: {num_particles}")
    print(f"Bonds: {2 * args.num_anchors} (Cbond={args.num_anchors}, Ligand={args.num_anchors})")
    print(f"Angles: {args.num_anchors}")
    print(f"Anchor radius: {r_anchor:.5f}")
    print(f"Patch radius: {r_patch:.5f}")
    print(f"Ligand length: {args.ligand_length:.5f}")


if __name__ == "__main__":
    main()
