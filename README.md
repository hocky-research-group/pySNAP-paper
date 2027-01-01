# pySNAP paper examples

Input files, analysis scripts, and processed results for the three usage
examples in

> **Simulation and Network Assembly Pipelines for Dynamically Bonded Soft Materials**
>
> Tanner A. Wilcoxson, Tianhao Li, Tyla R. Holoman, Gaurav Mitra,
> Thomas M. Truskett, and Glen M. Hocky
>
> [arXiv:2609.21204](https://arxiv.org/abs/2609.21204) (2026).
> <!-- Add the journal reference and DOI on publication. -->

The paper presents two pieces of software. **DyBond-v2** is a plugin for the
[HOOMD-blue](https://glotzerlab.engin.umich.edu/hoomd-blue/) molecular dynamics
engine that forms and breaks bonds during a run, with rates set independently
of the bond free energy, several chemically distinct reactions competing for
shared reactive sites, and a GPU implementation. **pySNAP** builds a HOOMD-blue
simulation from a directory of parameter files and manages the multi-stage
parameter sweeps run with it. Each directory in this repository holds one of
the examples of Sec. IV of the paper, complete from input parameters to the
figure.

## Authors

- **Tanner A. Wilcoxson** — McKetta Department of Chemical Engineering,
  University of Texas at Austin
- **Tianhao Li** — Department of Chemistry and Simons Center for Computational
  Physical Chemistry, New York University
- **Tyla R. Holoman** — McKetta Department of Chemical Engineering,
  University of Texas at Austin
- **Gaurav Mitra** — Department of Chemistry, New York University; now at the
  Department of Biomedical Engineering and Center for Biomolecular Condensates,
  Washington University in St. Louis
- **Thomas M. Truskett** — Department of Chemical Engineering and Biointerfaces
  Institute, University of Michigan; McKetta Department of Chemical Engineering,
  University of Texas at Austin
- **Glen M. Hocky** — Department of Chemistry and Simons Center for
  Computational Physical Chemistry, New York University

Corresponding authors: Thomas M. Truskett (<truskett@umich.edu>) and
Glen M. Hocky (<hockyg@nyu.edu>).

## The examples

| Directory | Paper | System | Fixed | Swept |
| --- | --- | --- | --- | --- |
| [`NC/`](NC/) | Sec. IV A, Fig. 9 | 2000 colloids, each a core with six reactive patches held in an octahedral arrangement | packing fraction η = 0.05, bond free energy ε = 8 k<sub>B</sub>T | binding rate k<sub>on</sub> = 2, 10, 50 |
| [`mixture/`](mixture/) | Sec. IV B, Fig. 10 | four-arm tetraPEG stars with reactive arm ends, mixed with the six-patch colloids of `NC/`; total number of patches fixed at 12 000 | η = 0.05, ε = 10 k<sub>B</sub>T, k<sub>on</sub> = 10 | number of colloids, 400 to 2000 |
| [`emulsion/`](emulsion/) | Sec. IV C | a pair of emulsion droplets of diameter D, each carrying N anchored binders complementary to those of the other | η = 0.08, ε = 15 k<sub>B</sub>T, k<sub>on</sub> = 10 | D = 50, 100, 150, 200 with N = 100, 200, 400, 800 |
| [`emulsion_rigid_core/`](emulsion_rigid_core/) | Sec. IV C, Fig. 11, App. B, C | the droplets of `emulsion/`, with each droplet's anchors tethered to a rigid core of n coincident beads | as for `emulsion/` | D = 50, 100, 150, 200 with N = 100, 200, 400, 800 and n = N/4 |

In every example the dynamic bonds form between reactive sites of the building
blocks, and intramolecular bonding is permitted (`selfAvoidFlag: false`).
The off-rate is not set directly: each production driver derives it from the
swept bond free energy as k<sub>off</sub> = k<sub>on</sub> exp(−ε).
The bonding period n, `trigger` in `params/prod/dybond.json`, is set so that the
per-sweep formation probability k<sub>on</sub> n Δt is at most 0.5 in every run:
n = 10 in `NC/` (Δt = 0.001, k<sub>on</sub> up to 50), 50 in `mixture/`
(Δt = 0.001), and 100 in `emulsion/` and `emulsion_rigid_core/` (Δt = 0.0005).
DyBond-v2 refuses a rate whose per-sweep probability exceeds one.
`"use_set_temperature": true` in the same file evaluates the Metropolis factor
at the Langevin thermostat's set kT rather than the instantaneous kinetic
temperature; each production driver applies it to the updater after the build.

## Layout

At the top level, what the three examples share:

```
INSTALL.md        # building HOOMD-blue, DyBond-v2, and pySNAP
check_install.py  # imports, versions, and an optional short GPU run
cluster/          # the Slurm scripts this study ran with, to adapt
NC/ mixture/ emulsion/ emulsion_rigid_core/    # the examples themselves
figures/          # paper_figures.ipynb, which builds Figs. 9-11 and Fig. S2
runs_v2/          # provenance of the production runs: versions, seeds, logs
```

The example drivers, analysis scripts, and figure notebook use paths relative to
this repository. The Slurm scripts in `cluster/` and `benchmarks/` are kept as they
ran, with the absolute paths of our cluster (`/projects/...`, `/scratch/...`);
change those paths before running them elsewhere. The absolute paths recorded in
the headers of the processed data and in the logs under `runs_v2/` show where
each input came from and are not read by any script.

Each example directory has the same four parts:

```
<example>/
├── README.md     # the system, the exact workflow commands, and the analysis steps
├── params/       # parameter files that define the simulation (JSON)
│   ├── molecules/    # one file per building block
│   ├── equil/        # overrides for the equilibration stage
│   └── prod/         # overrides for the production stage, including dybond.json
├── scripts/      # one driver and one execution environment (env.json) per stage
├── analyze/      # scripts that turn trajectories into the quantities plotted
└── results/      # the figure panels, and results/data/ with the processed data
```

The paper's figures show parameter files in YAML; pySNAP reads JSON, YAML, and
`.yml` files alike, and these examples use JSON.

## Getting started

1. **Install the stack** — HOOMD-blue with GPU support, DyBond-v2 compiled
   against it, and pySNAP: [INSTALL.md](INSTALL.md).
2. **Check it** — `python check_install.py` imports everything and reports
   versions; `python check_install.py --gpu`, run inside a job, also runs a short
   dynamic-bonding simulation.
3. **Adapt the queue settings to your cluster** — the scripts that built and ran
   all of this on ours are in [`cluster/`](cluster/), with notes on what each
   site has to change: [cluster/README.md](cluster/README.md).
4. **Run an example** — below, and in each example's own README.

## Running an example

Each example is a two-stage pySNAP workflow: an **equilibration** stage that
places the building blocks and compresses the box to the target packing
fraction with dynamic bonding off, followed by a **production** stage that
restarts from the equilibrated configuration with dynamic bonding on and runs
8×10⁷ steps. In outline, from an example directory:

1. `python scripts/setup_workflow.py` defines the sweep variables, the two
   stages, and the paper's sweep, and installs each stage's driver and
   `env.json` in the stage directory pySNAP creates. The jobs run `python` from
   their `PATH`, which must have HOOMD-blue, DyBond-v2, and pySNAP;
   `--python-path` points them at another interpreter and `--account` sets a
   Slurm account. The other Slurm requests are in `scripts/*/env.json`.
2. `workflow spoint submit -s equil -w main`, then, once equilibration has
   completed, `workflow spoint submit -s prod -w main`.
3. Run the analysis scripts from the example directory.

The README in each example gives the exact commands and sweep values. Each
stage driver overlays that stage's directory of `params/` (and, for
production, the equilibration overrides before it) onto the base parameters,
which is how `params/prod/dybond.json` switches dynamic bonding on.

## Software

| Package | Source | Version of the paper's runs |
| --- | --- | --- |
| DyBond-v2 | <https://github.com/hocky-research-group/DyBond-v2> | `b66ab47` |
| pySNAP (`snap_workflow`, `snap_analyze`, `snap_simulate`) | <https://github.com/hocky-research-group/pySNAP> | `11f2128` |
| HOOMD-blue | <https://github.com/glotzerlab/hoomd-blue> | 5.3.1, conda-forge CUDA 12.8 build |

The runs used these inputs at commit `8bde8b1` of this repository, in an Apptainer
container (`cuda12.8.1-cudnn9.8.0-ubuntu24.04.2`) on NVIDIA A100 GPUs.
`runs_v2/SOFTWARE_VERSIONS.txt` records the versions, and
`runs_v2/pysnap_v2.conda_explicit.txt` the exact conda environment, which
`conda create --file` reproduces.

### Container

The software of the production runs is also available as one Apptainer image,
`pysnap_v2.sif`, from the [pySNAP paper Box folder](https://nyu.box.com/s/t1u1811lq9oycr6mvm28eibatl754v5e),
with its checksum in `SHA256SUMS`. It is the base image above with the conda
environment of the runs installed under `/ext3`: HOOMD-blue 5.3.1 (CUDA 12.8),
DyBond-v2 `b66ab47`, and pySNAP `11f2128`, with Python 3.13.15. The script
`pysnap_container.sh` beside it (also in [`cluster/`](cluster/pysnap_container.sh))
runs commands in the image with the environment activated, using the GPU when
`nvidia-smi` finds one:

```
./pysnap_container.sh --check            # verify the checksum, print versions and GPU
./pysnap_container.sh python run.py      # run a command
./pysnap_container.sh                    # open a shell
```

`./pysnap_container.sh --help` covers binding directories and use in Slurm jobs.
With Apptainer directly, `apptainer run --nv pysnap_v2.sif python run.py` does the
same; `--nv` exposes the host's NVIDIA driver. Production
runs of four SPoints from the image are bit-identical on CPU to runs in the
original environment. [`cluster/build_container.sbatch`](cluster/build_container.sbatch)
built the image and ran that check, and
[`cluster/check_container_gpu.sbatch`](cluster/check_container_gpu.sbatch) checks
that it runs on a GPU.

The `params/prod/dybond.json` files use the dynamic-bond key names of pySNAP
`111d58a` and later (`trigger`, `metropolisFlag`, `selfAvoidFlag`, and no `r0`,
which DyBond-v2 `af24ffc` and later read from the bond potential).

The processed data in `results/` were computed in the same environment: Python
3.13.15, gsd 5.0.1, numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.1, and networkx
3.6.1 (`cluster/analyze_paper_figures.sbatch`, log in `runs_v2/cluster/logs/`). See
[INSTALL.md](INSTALL.md) for building the stack.

The analysis scripts need `gsd`, `numpy`, `scipy`, and `matplotlib`, and the
mixture's also need `networkx`. The snapshot panels of Fig. 10B need
[OVITO Pro](https://www.ovito.org/): the script runs under OVITO Pro's Python
interpreter, `ovitos`, and renders with its OSPRay renderer, which the free
`ovito` Python package does not include. It also needs `matplotlib` installed
into OVITO's Python (`ovitos -m pip install matplotlib`).

## Data

The trajectories are not in this repository, because those of `NC/` alone are about
1.7 GB each; they are archived on Box, as described at the end of this section.
`results/` in each example holds the rendered figure panels, and
`results/data/` the processed quantities behind the plotted panels: the bond
correlation, structure factor, and self-intermediate scattering function of
Fig. 9, with `NC/results/bondcorr_events/` holding the continuous bond correlation
computed from the recorded bond formation and breaking events (Fig. 9B, dashed); the bond-multiplicity counts of Fig. 10C; and the patch outer radius
against droplet diameter of Fig. 11C. `NC/results/cache/` holds the analysis cache
written by `NC/analyze/extract_traj.py`, including the dynamic-bond counts behind
Fig. 9A, and `figures/frames/` single frames extracted by `figures/prepare_frames.py`:
the last frames of the rigid-core runs at D = 50, 100, and 200 that Fig. 11B projects,
and the frames `figures/render_snapshots.py` renders into the OVITO snapshots. `figures/paper_figures.ipynb` builds every results
figure from these, with the rendered figures embedded; `figures/snapshots/` holds the
OVITO renders it places, and `figures/output/` the figures it writes.
Each run drew its own random seed and stored it in `seed.txt` in its SPoint
directory. The equilibration parameters set `random_seed: true`, and every
production driver merges them in, so the `seed` of 42 in `params/simulation.json`
is not used. `runs_v2/seeds.tsv` lists the seed and starting time step of all 32
SPoints, and `runs_v2/` keeps each SPoint's `seed.txt`, `stage_start_timestep.txt`,
and `spoint.log`, with the Slurm logs of the production (`packed_*.log`) and
analysis (`figdata_*.log`) jobs.

The raw data are in the
[pySNAP paper Box folder](https://nyu.box.com/s/t1u1811lq9oycr6mvm28eibatl754v5e).
Its `raw_data/` holds the production run tree as it ran on our cluster, one
uncompressed tar per example (`NC.tar`, `mixture.tar`, `emulsion.tar`,
`emulsion_rigid_core.tar`; 26 GB in all), each unpacking to
`pysnap-paper_v2/<example>/` with the parameters, the equilibration and production
trajectories (`trajdump.gsd`), the workflow state, and the analysis output of every
SPoint. `misc.tar` holds the figure, benchmark, and cluster directories of that tree.
`MANIFEST.txt` lists every file with its size, and `SHA256SUMS` holds the checksums
of the tars (`sha256sum -c SHA256SUMS`). The folder also holds the container
described above and a copy of this repository at release v1.0.1.

## Citation

If you use these inputs, please cite the paper:

T. A. Wilcoxson, T. Li, T. R. Holoman, G. Mitra, T. M. Truskett, and G. M. Hocky,
"Simulation and Network Assembly Pipelines for Dynamically Bonded Soft Materials,"
[arXiv:2609.21204](https://arxiv.org/abs/2609.21204) (2026).

## License

MIT, as for DyBond-v2. Full text in [LICENSE](LICENSE).

> Copyright (c) 2026 Tanner A. Wilcoxson, Tianhao Li, Tyla R. Holoman,
> Gaurav Mitra, Thomas M. Truskett, and Glen M. Hocky
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
