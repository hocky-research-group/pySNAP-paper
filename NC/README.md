# Colloidal network of six-patch nanocrystals

Sec. IV A and Fig. 9 of the paper. 2000 nanocolloids at η = 0.05, with no
tetraPEG. Each colloid is one `centerNC` core (σ = 5) plus six `patchA` sites at
r = 3.12 σ, held in an octahedral arrangement; sites bond directly to one
another through the DyBond `RXNAB` reaction. The bond free energy is fixed at
ε = 8 k<sub>B</sub>T and the binding rate k<sub>on</sub> is swept over 2, 10,
and 50; the production driver derives k<sub>off</sub> = k<sub>on</sub> exp(−ε).

## Minimal setup

```
NC/
├── params/                     # all simulation config (JSON)
│   ├── *.json                  # box, bonds, pairs, angles, particles, computes,
│   │                           # filters, nlist, integrator, triggers, writers,
│   │                           # loggers, simulation, run_details, box_resize, variables
│   ├── molecules/NC.json       # the only molecule (1 core + 6 sites)
│   ├── equil/                  # equilibration-stage overrides
│   └── prod/                   # production-stage overrides, including dybond.json
├── scripts/
│   ├── setup_workflow.py           # defines the workflow and installs the drivers
│   ├── equil/{equil.py, env.json}  # equilibration driver + execution environment
│   └── prod/{prod.py, env.json}    # production driver + execution environment
└── analyze/                    # post-processing (see Analysis and results)
```

## Use it

```bash
# 1. define the workflow (variables, stages, and the paper's sweep) and install
#    each stage's driver and env.json; run with a Python that has snap_workflow
python scripts/setup_workflow.py
# sweep: rep = 0 | epsilon = 8 | kon = 2 10 50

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

`nc` and `eta` are hard-coded in `params/`, so `rep` (pinned to `0`) exists only
to give each stage a variable, which gives the equilibration SPoint a named
directory.

Each driver overlays its stage's directory of `params/` onto the base
parameters (production also applies the equilibration overrides first), so the
production stage runs with `params/prod/dybond.json`, `run_details.json`, and
`simulation.json`, starting from the equilibrated trajectory.

Production is 8×10⁷ steps at `dt = 0.001` with a GSD frame every 50 000 steps,
i.e. 1 τ = 1000 steps, 50 τ per frame, and 1600 frames over 8×10⁴ τ.

Each production frame also stores, as `log/dybond/RXNAB/events`, every
formation and break of an `RXNAB` bond since the previous frame, at the sweep
resolution (every 10 steps). The frames alone cannot resolve this: a bond that
breaks and re-forms between two frames looks unbroken there.
`scripts/prod/bond_events.py` defines the layout, records it, reads it back
(checking that the events replay to every frame's bonds), and computes the
continuous and intermittent bond correlation functions from it. Its tests: `python -m pytest scripts/prod/test_bond_events.py`.

## Analysis and results

Requires `gsd`, `numpy`, `scipy`, `matplotlib`. All scripts take `--epsilon`,
`--kon`, `--format {png,pdf,svg}` and `--no-legend`; figures and caches go to
`results/` (override with `NC_RESULTS_DIR`, and `NC_CACHE_DIR` to share one
sweep's cache between figure sets).

```bash
## extract — the only step that reads the 1.7 GB trajdump.gsd files
# one pass per prod/spoints/*/trajdump.gsd, writing dynamic-bond counts and
# image-flag-unwrapped centerNC positions to results/cache/*.npz
python analyze/extract_traj.py

## dynamic bonds vs time, one curve per kon
python analyze/plot_dbondt_kon.py   --kon 2,10,50 --logx --format pdf

## static structure factor of the NC centers (exact reciprocal-lattice sum)
# also writes results/sk_kon.npz, which fixes k* for the Fs figure below
python analyze/plot_sk_kon.py       --kon 2,10,50 --no-legend --format pdf --n-frames 60

## self-intermediate scattering function at the measured S(k) primary peak
# --kstar auto (default) reads sk_kon.npz, so run plot_sk_kon.py FIRST
python analyze/plot_fskt_kon.py     --kon 2,10,50 --show-fit --format pdf

## bond correlation function C(t)
python analyze/plot_bondcorr_kon.py --kon 2,10,50 --format pdf
```

Every figure is measured over the same steady-state window (frames 1200–1599,
t = 6×10⁴–8×10⁴ τ) with multi-origin averaging and a shared log-spaced lag grid.
