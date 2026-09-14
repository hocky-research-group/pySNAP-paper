"""Define the pySNAP workflow for this example and install its stage drivers.

Run once, from the example directory, with a Python that has snap_workflow
installed:

    python scripts/setup_workflow.py [--python-path PYTHON] [--account ACCOUNT]

This initializes the workflow, declares the sweep variables, the equilibration
and production stages, and the sweep that the paper used, and writes each
stage's driver and env.json into the stage directory pySNAP created. PYTHON is
the interpreter the jobs run and must have HOOMD-blue, DyBond-v2, and pySNAP;
it defaults to "python" found on each job's PATH. ACCOUNT is the Slurm account,
for clusters that require one.
"""

import argparse
import json
import os
import shutil
import sys

from snap_workflow.core.domain import stages as stage_tools
from snap_workflow.core.domain import sweeps as sweep_tools
from snap_workflow.core.domain import variables as var_tools
from snap_workflow.core.workflow import initialize

# The paper's condition (Sec. IV C, Fig. 11): one droplet of each binder type
# (nc = 1 gives one A and one B), packing fraction 0.08, bond free energy 15 kT.
# The droplet geometry (D, N) is set beforehand by scripts/setup_molecules.sh.
VARIABLES = [("nc", "int"), ("eta", "float"), ("epsilon", "float")]
STAGES = [("equil", ["nc", "eta"], []),
          ("prod", ["nc", "eta", "epsilon"], ["equil"])]
SWEEP = {"nc": [1], "eta": [0.08], "epsilon": [15.0]}
DRIVERS = {"equil": "scripts/equil/job.py", "prod": "scripts/prod/job.py"}


def install_stage(stage, driver, python_path, account):
    """Copy a stage's driver and environment into the stage directory.

    Args:
        stage (str): Stage name, which is also the stage directory.
        driver (str): Driver path relative to the example directory.
        python_path (str): Interpreter pySNAP runs the driver with.
        account (str or None): Slurm account the stage's jobs are charged to,
            or None to leave it unset.
    """
    shutil.copy(driver, os.path.join(stage, f"{stage}.py"))
    with open(os.path.join("scripts", stage, "env.json")) as f:
        env = json.load(f)
    env["python_path"] = python_path
    if account is not None:
        env["slurm_flags"]["account"] = account
    with open(os.path.join(stage, "env.json"), "w") as f:
        json.dump(env, f, indent=4)
        f.write("\n")


def main():
    """Build the workflow in the current directory."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--python-path", default="python",
                        help="interpreter the jobs run, with HOOMD-blue, DyBond-v2, "
                             "and pySNAP (default: python on the job's PATH)")
    parser.add_argument("--account", default=None,
                        help="Slurm account, for clusters that require one")
    args = parser.parse_args()

    if not os.path.isdir("params") or not os.path.isdir("scripts"):
        sys.exit("run from the example directory (it must contain params/ and scripts/)")
    if os.path.exists(".workflow"):
        sys.exit("a workflow already exists here; start from a fresh copy of the example")

    initialize()
    for name, kind in VARIABLES:
        var_tools.add_variable(name, kind, add_to_stages=[], default_val=None)
    for stage, stage_vars, depends_on in STAGES:
        stage_tools.add_stage(stage, None, stage_vars, depends_on)
    sweep_tools.add_sweep("main", [stage for stage, _, _ in STAGES], SWEEP)
    for stage, driver in DRIVERS.items():
        install_stage(stage, driver, args.python_path, args.account)
    print("workflow ready: submit equil, then prod, with 'workflow spoint submit -s <stage> -w main'")


if __name__ == "__main__":
    main()
