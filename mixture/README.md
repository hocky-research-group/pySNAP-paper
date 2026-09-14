# TetraPEG and nanocrystal mixture

Sec. IV B and Fig. 10 of the paper. Four-arm tetraPEG stars, each a central
bead with four six-bead arms ending in a reactive `patchA` site, mixed with the
six-patch colloids of the `NC/` example. Every site can bond to any other
through the DyBond `RXNAB` reaction, including a site on the same molecule
(`self_avoid_chain: false`). The total number of sites is fixed at 12 000:
`params/molecules/tpeg.json` sets the number of stars to 3000 − 1.5 `nc` for
`nc` colloids. The colloid count is swept at η = 0.05 and a bond free energy of
ε = 10 k<sub>B</sub>T, with k<sub>on</sub> = 10; the production driver derives
k<sub>off</sub> = k<sub>on</sub> exp(−ε).

## Minimal setup

```
mixture/
├── params/                     # all simulation config (JSON)
│   ├── *.json                  # box, bonds, pairs, angles, particles, computes,
│   │                           # filters, nlist, integrator, triggers, writers,
│   │                           # loggers, simulation, run_details, box_resize, variables
│   ├── molecules/              # NC.json, tpeg.json (static molecule definitions)
│   ├── equil/                  # equilibration-stage overrides
│   └── prod/                   # production-stage overrides, including dybond.json
├── scripts/
│   ├── setup_workflow.py       # defines the workflow and installs the drivers
│   ├── equil/{job.py, env.json}    # equilibration driver + execution environment
│   └── prod/{job.py, env.json}     # production driver + execution environment
└── analyze/                    # post-processing (see Analysis and results)
```

## Use it

```bash
# 1. define the workflow (variables, stages, and the paper's sweep) and install
#    each stage's driver and env.json; run with a Python that has snap_workflow
python scripts/setup_workflow.py
# sweep: nc = 400 800 1200 1600 1800 2000 | eta = 0.05 | epsilon = 10

# 2. run equilibration, then production once equilibration has completed
workflow spoint submit -s equil -w main
workflow status print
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
`simulation.json`, starting from the equilibrated trajectory. Only the colloids
carry angle potentials, so at `nc = 0` the system has no angle types and the
drivers drop the angle force; the paper's sweep does not include `nc = 0`. At
`nc = 2000` the system has no stars.

Production is 8×10⁷ steps at `dt = 0.001` with a GSD frame every 50 000 steps,
i.e. 50 τ per frame.

## Analysis and results

Run from this directory once production has finished. The scripts need `gsd`,
`numpy`, `networkx`, and `matplotlib`. The snapshots need OVITO Pro: they run
under its Python interpreter, `ovitos`, and render with its OSPRay renderer,
and they need `matplotlib` installed into OVITO's Python
(`ovitos -m pip install matplotlib`). The molecule bookkeeping assumes the colloids come first in the
particle order (`Nc` × 7 beads), followed by the stars (`Nt` × 25 beads).

```bash
## snapshots of the final frame at each composition (Fig. 10B); OVITO Pro
ovitos analyze/plot_last_frame_comparison.py --nc-list 400,800,1200,1600,1800,2000 \
    --out results/last_frame_eps10_eta0.05.pdf

## bond multiplicity: reads each prod/spoints/*/trajdump.gsd, counts molecule
## pairs by the number and type of bonds joining them averaged over the last 100
## frames, and writes
## results/connectivity/multibond/multibond_nc{nc}_eps{eps}_eta{eta}.npz
python analyze/calculate_multibond_batch.py

## plot the bond-multiplicity distributions (Fig. 10C)
python analyze/plot_multibond_batch.py --nc-list 400,1600 --scaled --no-stacked
```
