# DNA-coated emulsion droplets, with the tethers spread over a rigid core

The same physics as [`emulsion/`](../emulsion/) — two droplets whose complementary
binders bond through the DyBond `RXNAB` reaction and gather into a ring around the
contact — built so that the bonded forces do not dominate the step.

Each droplet is:

- one `centerC` of diameter D, carrying the mass and the excluded volume;
- **n tether beads at the droplet centre**, constituents of a rigid body with
  `centerC`. Being rigid they need no bond to hold them there, which is what lets them
  sit exactly on the centre; they interact with nothing;
- P anchors on a Fibonacci sphere at the colloid surface, each held by a harmonic bond
  to one tether bead, so an anchor keeps its distance from the centre but slides freely
  over the surface;
- P binders one ligand length further out, each bonded to its anchor, with an angle
  bead-anchor-binder that keeps the binder radial. The vertex is a bead at the centre,
  so the angle measures exactly what it did in [`emulsion/`](../emulsion/), where the
  vertex was the colloid centre itself.

All bonds are harmonic, as in Mitra et al.

> **Requires pySNAP with partial rigid bodies** (`main` since `2c79072`, PR #3).
> Rigidity was previously all or nothing, which would have frozen the binders along with
> the core; a molecule may now declare a rigid body of its first n constituents and
> leave the rest free.

## Why several tether beads

HOOMD stores bonds in a per-particle table and gives each particle one thread, which
loops over that particle's own bonds. Tether every binder to a single particle and one
thread does all P iterations while every other does one; the kernel takes as long as
that thread, and the bonded forces come to dominate. Measured on the
[`emulsion/`](../emulsion/) example, removing the bonds more than doubled its
throughput, while removing every pair interaction changed it by 6%.

Splitting the tethers across n beads divides that work. The beads are coincident, so
the geometry is exactly what it would be with one: every tether has the same length and
every angle the same vertex.

**The cost is set by the bonds on the busiest particle**, which here is a tether bead
carrying its share of the anchors, P/n of them. The beads are constituents of the rigid
core and carry no bond to `centerC`, so nothing accumulates at the centre to push back:
the cost falls with n until the extra particles outweigh it. Measured at D = 100 with
P = 800 binders on one GPU, 2000 steps each:

| tether beads n | anchors per bead | throughput |
| --- | --- | --- |
| 1 | 800 | 336 TPS |
| 2 | 400 | 624 TPS |
| 4 | 200 | 1088 TPS |
| 8 | 100 | 1740 TPS |
| 20 | 40 | 2722 TPS |
| 40 | 20 | 3338 TPS |
| 80 | 10 | 3753 TPS |
| **200** | **4** | **3994 TPS** |
| 800 | 1 | 3849 TPS |

Nearly twelvefold between one bead and two hundred, and flat from there: at n = 800 the
extra particles have started to cost more than the shorter bond lists save.
`scripts/setup_molecules.sh` defaults to `NUM_CORES=200` for 800 binders. For a
different P, take P/n of a few and measure.

For scale, the [`emulsion/`](../emulsion/) example runs D = 100 with 200 binders at
777 TPS; this is D = 100 with 800 binders at 3994.

## Minimal setup

```
emulsion_rigid_core/
├── params/                     # all simulation config (JSON)
│   ├── *.json                  # box, bonds, pairs, particles, integrator, nlist, ...
│   ├── molecules/              # {D}C{P}p{n}c{A,B}.json (written by setup_molecules.sh)
│   ├── equil/                  # equilibration-stage overrides
│   └── prod/                   # production-stage overrides, including dybond.json
├── scripts/
│   ├── setup_molecules.sh              # geometry in one command (D, P, n)
│   ├── generate_rigid_core_molecule.py
│   ├── configure_geometry.py
│   ├── place_droplets.py               # brings the droplets to contact between stages
│   ├── setup_workflow.py               # defines the workflow, installs the drivers
│   ├── equil/{job.py, env.json}
│   └── prod/{job.py, env.json}
```

## Use it

```bash
# 1. geometry (D, P, n at the top of the script), then the workflow
bash scripts/setup_molecules.sh
python scripts/setup_workflow.py
# condition: nc = 1 | eta = 0.08 | epsilon = 15

# 2. equilibrate, bring the droplets together, then run production
workflow spoint submit -s equil -w main
workflow status print
python scripts/place_droplets.py          # writes init_placed.gsd per prod SPoint
workflow spoint submit -s prod -w main
```

As in [`emulsion/`](../emulsion/), equilibration compresses the box to the target
packing fraction and leaves the droplets about half a box apart, so
`scripts/place_droplets.py` moves them to contact before production rather than
spending the run on diffusion.

## Reproducing Fig. 11

The figure's four geometries are D = 50, 100, 150, and 200 with P = 100, 200, 400,
and 800 binders and n = P/4 tether beads; set `DIAMETER`, `NUM_PATCHES`, and
`NUM_CORES` at the top of `scripts/setup_molecules.sh` for each. Equilibration is
2×10⁵ steps. `params/prod/` holds the figure's production: 4×10⁷ steps
(2×10⁴ τ at `dt = 0.0005`) with a GSD frame every 5×10⁴ steps, 800 frames, of which
`analyze/outer_radius_vs_D.py` averages the last 50. A production job that reaches its
wall time is marked `incomplete` and continues from its own trajectory when submitted
again. The check of this model against [`emulsion/`](../emulsion/) (Sec. S5 of the paper's
Supplemental Material) used 5×10⁵ production steps with a frame every 5000.

## Two things the parameters depend on

**Coincident particles cannot be bonded.** A bonded force normalises by the separation,
so at exactly zero distance the direction is 0/0 and the run fills with NaN whatever the
potential. This is why the tether beads are held by a rigid body rather than a bond.

**"No interaction" means a cutoff of zero, not zero strength.** An expanded LJ with
ε = 0 is still evaluated, and at zero separation gives 0 × ∞. Every pair involving a
tether bead is given a cutoff of zero, which drops it from the neighbour list;
`configure_geometry.py` writes those. A negative cutoff is refused — HOOMD wants a
nonnegative number — and the tether beads share a body with `centerC`, so the
neighbour list's `body` exclusion covers those pairs too.
