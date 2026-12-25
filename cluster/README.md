# Running the examples on a Slurm cluster

These scripts are the ones used to run the examples on NYU's Torch cluster
(Slurm, Apptainer, shared A100 nodes). They are a worked example rather than a
portable tool: every path, account, and image name in them is site-specific, and
the point is the shape of the thing, which carries over.

| Script | What it does | Adapt |
| --- | --- | --- |
| [`build_stack.sbatch`](build_stack.sbatch) | Builds HOOMD-blue, DyBond-v2, and pySNAP into a container overlay, once, for every job to share | `SW`, `IMG`, the account, and the source checkouts it expects in `$SW/src` |
| [`update_stack.sbatch`](update_stack.sbatch) | Copies an existing overlay and reinstalls pySNAP and DyBond-v2 into the copy, so the runs made with the original keep their software; runs the DyBond-v2 tests against the result | `SW`, `IMG`, the account, the two overlay names, and the checkouts in `$SRC`, each with a `COMMIT` file |
| [`pysnap_python.sh`](pysnap_python.sh) | The interpreter the jobs run: Python inside that container, overlay read-only | `IMG`, `OVERLAY` |
| [`setup_workflows.sh`](setup_workflows.sh) | Defines every example's workflow in one pass, including the four rigid-core geometries of Fig. 11, plus short copies for a smoke test; checks the bonding probability of every production run | `PROJ`, `SW`, `PYTHON_PATH`, `ACCOUNT` |
| [`smoke_test.sbatch`](smoke_test.sbatch) | Runs each example briefly on a GPU before the real sweeps are submitted | the paths, and which cases to run |

On a cluster where a plain conda environment is enough, only the last two are
relevant: install by [INSTALL.md](../INSTALL.md) and use `--python-path python`.

## The shape of it

1. **Install once, share everywhere.** One installation that every job mounts
   read-only. In a container that is an overlay file; with conda it is a shared
   environment directory. Either way the jobs do not each resolve packages, and
   the software a run used is a single recorded artifact.
2. **Point the jobs at that interpreter.** `setup_workflow.py --python-path`
   writes it into each stage's `env.json`, so it is what the dispatcher runs.
   With a container this is a wrapper script; otherwise the path to a Python.
3. **Set the queue's requirements in `env.json`.** One per stage, under
   `scripts/<stage>/`:

   ```json
   {
       "python_path": "python",
       "setup_cmds": ["module purge", "export OMP_NUM_THREADS=8"],
       "resources": {"cpus": 8, "gpus": 1, "mem": "20G"},
       "slurm_flags": {
           "gres": "gpu:1", "nodes": 1, "ntasks-per-node": 1,
           "cpus-per-task": 8, "mem": "20G", "time": "4:00:00"
       }
   }
   ```

   `slurm_flags` are passed through as `#SBATCH` lines, so anything the site
   needs goes here — `partition`, `qos`, `constraint`, `exclude`. The account is
   better set with `setup_workflow.py --account`, which writes it into every
   stage at once. `setup_cmds` run before the driver, for `module load` lines and
   thread counts.
4. **Measure before committing the queue.** The production runs here are 8×10⁷
   steps each. `smoke_test.sbatch` runs short copies of every example first:
   the stack imports, the drivers run start to finish, and the measured rate
   says what walltime the real runs need on that GPU.

## What tends to break

- **GPUs in `Exclusive_Process` mode.** A card held by a running job cannot be
  shared, so an interactive test on such a node fails even when the install is
  fine. Test through the queue.
- **Heterogeneous nodes.** DyBond-v2 compiles with `-march=native`. Build where
  you run, or use a portable target ([INSTALL.md](../INSTALL.md)).
- **Group quotas.** Where a whole group shares a GPU allocation, a GPU request
  can sit pending behind colleagues' jobs while a CPU-only build starts at once.
  Nothing in the build needs a GPU.
- **A compute node's python is not the login node's.** `setup_molecules.sh` and the
  other setup scripts run plain `python3` and need numpy; that is usually there when you
  run them by hand, and usually absent inside a job. Put the environment that has it on
  `PATH` before calling them from a batch script. A missing molecule file surfaces far
  downstream, as `OverflowError: cannot convert float infinity to integer` from the
  lattice placement. The same holds for a virtual environment holding the `workflow`
  command: the unversioned `python3` can be a different release on compute nodes than on
  the login node, and an environment built against one cannot import its packages under
  the other (`ModuleNotFoundError: No module named 'snap_workflow'`). Build it against a
  versioned interpreter present on both, such as `python3.12`, so that a batch job can
  submit the next stage.
- **`workflow spoint submit` re-pickles every SPoint of the stage.** Before
  dispatching, it rewrites `params.pkl` for all of the stage's SPoints — finished
  ones included — from the live `params/` tree. An edit made to one SPoint's
  `params.pkl` is therefore lost at the next submit, and a finished SPoint's
  pickle describes the tree as it stood at the last submit, not necessarily its
  own run. A running job reads its pickle once, at start. To give one SPoint
  different parameters, the `params/` tree has to hold them at the moment of
  submission.

## The archived container

These scripts made and checked the single image of the production software that
the top-level README links to.

| Script | What it does |
| --- | --- |
| [`build_container.sbatch`](build_container.sbatch) | Builds `pysnap_v2.sif` from the base image and the production overlay's `/ext3`, records its checksum, and checks on CPU that four production SPoints run bit-identically in the overlay and the image; `--verify-only` repeats the check on an image built before |
| [`check_container_gpu.sbatch`](check_container_gpu.sbatch) | Runs the NC production setup on a GPU from the image |
| [`pysnap_container.sh`](pysnap_container.sh) | Runs commands in the image with its environment activated; distributed with it |
| [`compare_dybond_builds.sbatch`](compare_dybond_builds.sbatch), [`compare_pysnap_release.sbatch`](compare_pysnap_release.sbatch) | Check that later DyBond-v2 builds and the pySNAP and DyBond-v2 releases give CPU trajectories bit-identical to the production versions |
