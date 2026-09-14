# Installing the software stack

The examples need three pieces: **HOOMD-blue** with GPU support, the
**DyBond-v2** plugin compiled against it, and **pySNAP**. This page builds all
three into one conda environment, which is the arrangement the jobs expect.

Requirements: Linux, an NVIDIA GPU whose driver supports CUDA 12.8 or newer, and
conda or mamba. The runs below use one GPU each.

## The environment

```bash
mamba create -n pysnap -c conda-forge python=3.13 \
    "hoomd=5.3.1=*gpu*" "cuda-version=12.8" cuda-toolkit \
    "cmake>=3.9" eigen pybind11 numpy scipy matplotlib gsd networkx pytest pyyaml git
mamba activate pysnap
```

Two constraints are worth knowing before the solver reports them. The CUDA 12.8
builds of HOOMD-blue 5.3.1 go up to **Python 3.13**; the Python 3.14 build
requires CUDA 12.9 or newer. And conda decides which build it may install from
the CUDA version the *driver* reports, so on a machine with no GPU — a login
node, or a CPU-only build node — the GPU build is "not installable" until the
version is declared explicitly:

```bash
export CONDA_OVERRIDE_CUDA=12.8   # only where no NVIDIA driver is present
```

## DyBond-v2

```bash
git clone https://github.com/hocky-research-group/DyBond-v2.git
cd DyBond-v2 && bash install.sh
```

`install.sh` finds HOOMD-blue through the active Python, compiles the plugin,
and installs it into HOOMD's package directory as `hoomd.dybond`.

It compiles with `-march=native`, which tunes the binary for the CPU of the
machine that built it. On a cluster whose GPU nodes differ from its build nodes,
a plugin built on the wrong machine can fail at runtime with an illegal
instruction. Either compile on the same CPU generation as the compute nodes, or
run its three steps yourself with a portable target:

```bash
cmake -B build/dybond -S . -DCMAKE_CXX_FLAGS=-march=x86-64-v3 \
      -DCMAKE_C_FLAGS=-march=x86-64-v3 \
      -DHOOMD_DIR="$CONDA_PREFIX/lib/cmake/hoomd"
cmake --build build/dybond --parallel 8
cmake --install build/dybond
```

## pySNAP

```bash
git clone https://github.com/hocky-research-group/pySNAP.git
cd pySNAP
pip install ./packages/snap_workflow ./packages/snap_analyze ./packages/snap_simulate
pip install --no-deps .
```

The two commands are deliberate. The root project pins its own three packages by
path, so naming all four in a single `pip install` ends in
`ResolutionImpossible` and installs nothing.

## Check it

From this repository, with the environment active:

```bash
python check_install.py        # imports and versions, no GPU needed
python check_install.py --gpu  # also runs a short dynamic-bonding simulation
```

Run the `--gpu` check inside a job. Clusters commonly set GPUs to
`Exclusive_Process`, where a card already held by a running job cannot be shared,
and an interactive session on such a node fails with "CUDA-capable device(s)
is/are busy or unavailable" even though the installation is sound.

## Containers

Where the cluster provides CUDA through a container image, the same recipe runs
inside it, with conda in a writable overlay: install Miniforge into the overlay,
create the environment above, then build DyBond-v2 and pySNAP into it. The build
job that did exactly this for the paper's runs is
[`cluster/build_stack.sbatch`](cluster/build_stack.sbatch), to adapt rather than
to run as is.

Two details matter. Give the jobs a wrapper as their interpreter, and point the
workflow at it with `--python-path /path/to/pysnap_python.sh`:

```bash
#!/bin/bash
exec singularity exec --nv --overlay "$OVERLAY:ro" "$IMAGE" \
    /bin/bash -c 'source /ext3/env.sh; exec python "$@"' _ "$@"
```

And have the environment script turn off `set -u` before it activates conda:
conda's `cuda-nvcc` activation hook reads unset variables and aborts a strict
shell.
