# DNA-coated emulsion droplets

Sec. IV C and Fig. 11 of the paper and Sec. S4 of its Supplemental Material, reproducing the droplets with
mobile binders of Mitra et al., Soft Matter 19, 4223 (2023). Each droplet is a
Fibonacci-sphere particle: a `centerC` core of diameter D, N surface anchors,
and N binders one ligand length further out, in complementary A and B variants
(`100C200A` / `100C200B` for D = 100, N = 200). A and B binders bond through
the DyBond `RXNAB` reaction, so a pair of droplets links and its binders gather
into a ring around the contact axis. The paper's condition is one droplet of
each type (`nc = 1`) at η = 0.08 and a bond free energy of ε = 15 k<sub>B</sub>T,
with k<sub>on</sub> = 10; the production driver derives
k<sub>off</sub> = k<sub>on</sub> exp(−ε). The geometry (D, N) is fixed per
experiment folder, and the paper uses four: (50, 100), (100, 200), (150, 400),
and (200, 800).

## Minimal setup

```
emulsion/
├── params/                     # all simulation config (JSON)
│   ├── *.json                  # box, bonds, pairs, angles, particles, integrator, etc.
│   ├── molecules/              # {D}C{N}A.json, {D}C{N}B.json (written by setup_molecules.sh)
│   ├── equil/                  # equilibration-stage overrides
│   └── prod/                   # production-stage overrides, including dybond.json
├── scripts/
│   ├── setup_molecules.sh          # one-command geometry configuration (D, N)
│   ├── generate_colloid_molecule.py
│   ├── configure_geometry.py
│   ├── setup_workflow.py           # defines the workflow and installs the drivers
│   ├── equil/{job.py, env.json}    # equilibration driver + execution environment
│   └── prod/{job.py, env.json}     # production driver + execution environment
├── analyze/                    # post-processing (see Analysis and results)
└── make_ring_schematic.py      # standalone ring-geometry schematic
```

## Use it

Each geometry runs in its own experiment folder, named `colloid_D{D}_N{N}` so
the analysis can find it. From this directory:

```bash
# 1. one experiment folder per geometry: write its molecules and D-dependent
#    params, then define the workflow (variables, stages, and the paper's
#    condition) and install each stage's driver and env.json. setup_molecules.sh
#    needs python3 with numpy; setup_workflow.py needs a Python with snap_workflow.
for g in "50 100" "100 200" "150 400" "200 800"; do
    set -- $g
    mkdir colloid_D$1_N$2 && cp -r params scripts colloid_D$1_N$2/
    (cd colloid_D$1_N$2 &&
     sed -i -e "s/^DIAMETER=.*/DIAMETER=$1/" -e "s/^NUM_ANCHORS=.*/NUM_ANCHORS=$2/" \
         scripts/setup_molecules.sh &&
     bash scripts/setup_molecules.sh &&
     python scripts/setup_workflow.py)
done
# condition: nc = 1 | eta = 0.08 | epsilon = 15

# 2. in each colloid_D*_N* folder: equilibrate, bring the droplets together,
#    then run production
workflow spoint submit -s equil -w main
workflow status print
python scripts/place_droplets.py          # writes init_placed.gsd per prod SPoint
workflow spoint submit -s prod -w main
```

By default the jobs run `python` from their `PATH`, so submit from an
environment that has HOOMD-blue, DyBond-v2, and pySNAP, or pass
`--python-path` (for example, a wrapper that runs Python inside a container).
Add `--account` on clusters that require a Slurm account. The other resource
requests live in `scripts/*/env.json`.

Each driver overlays its stage's directory of `params/` onto the base
parameters (production also applies the equilibration overrides first), so the
production stage runs with `params/prod/dybond.json`, `run_details.json`, and
`simulation.json`.

### Why the droplets are placed between the stages

Equilibration compresses the box to the target packing fraction, which leaves the
two droplets about half a box apart. Finding each other by diffusion takes a large
part of a long run — at D = 200, some 10^7 steps — and the quantity of interest, the
ring of binders around the contact, only begins to form once they meet.
`scripts/place_droplets.py` moves them along the axis joining their centres,
symmetrically about their midpoint, until their closest binder pair sits at the
DyBond bond rest length, inside the reaction's `rmin`..`rmax` window. Because the
binders sit on a curved surface, the nearest pair is farther apart than the gap
between the shells by an amount that depends on the coverage, so the script measures
the closest pair and corrects rather than predicting it. It writes `init_placed.gsd`
into each production SPoint, which `params/prod/simulation.json` names as the
production `init_file`. Its geometry is covered by
`scripts/test_place_droplets.py` (`python -m unittest discover scripts`).

Equilibration is 2×10⁵ steps at `dt = 0.0005`: the 10⁵-step box-resize ramp, then
as long again for the compressed system to settle. Production starts
from the placed configuration and is 5×10⁵ steps with a GSD frame every 5000
steps, i.e. 100 frames over 250 τ: the droplets begin in contact, so the whole
run goes into forming and relaxing the ring.

## Analysis and results

Requires `gsd`, `numpy`, `matplotlib`. Run from the experiment root. Trajectories
are read from `colloid_D{D}_N{N}/{stage}/{job}/trajdump.gsd`. The shipped figures were made from stage `prod`.

```bash
## ring_axial.pdf — patch ring of the most-bonded colloid pair, viewed along the pair axis

python analyze/rpatch_code/plot_ring_projection.py \
    --D 150 --stage prod \
    --job-dir colloid_D150_N400/prod/spoints/epsilon_15.0_eta_0.08_nc_1 --format pdf

## rpatch_outer_topn5_vs_D.pdf — outer ring radius vs colloid diameter
# 1. per-D outer-radius time series, using the 5 patches furthest from the axis
python analyze/rpatch_code/calculate_rpatch_outer_batch.py --stage prod --top-count 5
# -> results/rpatch/outer/rpatch_outer_prod_topn5_D{50,100,150,200}.dat

# 2. tail-average each D and plot against it, with a c*sqrt(D) least-squares fit
python analyze/rpatch_code/plot_rpatch_outer_vs_D.py --stage prod --top-count 5 --format pdf
# -> results/rpatch/rpatch_outer_topn5_vs_D.pdf  

## ring_radius_schematic.pdf — geometric construction behind the ring radius (no data needed)
python make_ring_schematic.py
```

`analyze/` holds only what these two figures need: `rpatch_code` (ring geometry,
outer-radius extraction and the plotting entry points), plus the `npatch_code`
and `dbondt_code` modules they import for the colloid layout and bond counting.
