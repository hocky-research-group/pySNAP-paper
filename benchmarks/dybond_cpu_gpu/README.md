# DyBond-v2 sweep cost, CPU and GPU

`benchmark_dybond.py` times molecular dynamics with and without a
`DyBondUpdater` (and with the NC production bond-event logger) for a lattice of
alternating A and B spheres at density 0.5, over system size N and sweep period
n. Each site has six opposite-type neighbours inside the bonding window, so the
candidate count is 3N; the script counts it and records it. The DyBond cost per
sweep is (t_dybond − t_md) · n / steps.

On Torch, from this directory in the v2 project tree:

```bash
sbatch --export=ALL,DEVICE=cpu run_benchmark.sbatch
sbatch --export=ALL,DEVICE=gpu --gres=gpu:1 run_benchmark.sbatch
```

Results: `dybond_cost_<device>_<job>.dat`, one line per run, with the software
and seed in its header. `results/` holds the runs behind the sweep cost quoted in
the paper's Supplemental Material, with their Slurm logs: job 26364514 on an Intel
Xeon Platinum 8592+ (one rank) and job 26364516 on an NVIDIA A100, both with
pySNAP `11f2128` and DyBond-v2 `b66ab47`.
