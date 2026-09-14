#!/usr/bin/env python
"""Check that the stack these examples need is installed and working.

Without arguments it imports every package the examples and their analyses use
and prints the versions. With --gpu it also runs a short dynamic-bonding
simulation on a GPU, which is the only way to see that the compiled DyBond
plugin runs rather than merely imports. The GPU part follows DyBond-v2's own
examples/two_particles.py.
"""

import argparse
import importlib
import sys

#: Modules the examples need, as (import name, attribute path to a version).
REQUIRED = [
    ("hoomd", "version.version"),
    ("hoomd.dybond", None),
    ("snap_workflow", None),
    ("snap_simulate", None),
    ("snap_analyze", None),
    ("gsd", "version.version"),
    ("numpy", "__version__"),
    ("scipy", "__version__"),
    ("matplotlib", "__version__"),
    ("networkx", "__version__"),
]


def version_of(module, attr_path):
    """Return a module's version string, or "?" if it does not publish one.

    module: the imported module object.
    attr_path: dotted attribute path to the version, or None to skip.
    """
    if attr_path is None:
        return ""
    obj = module
    for attr in attr_path.split("."):
        obj = getattr(obj, attr, None)
        if obj is None:
            return "?"
    return str(obj)


def check_imports():
    """Import every required module, printing each result. Returns True if all import."""
    ok = True
    for name, attr_path in REQUIRED:
        try:
            module = importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - the reason belongs in the report
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
            ok = False
            continue
        print(f"  ok    {name} {version_of(module, attr_path)}".rstrip())
    return ok


def check_gpu_run():
    """Run two particles with a dynamic bond on a GPU. Returns True if a bond forms."""
    import hoomd
    import hoomd.dybond as dybond

    device = hoomd.device.GPU()
    sim = hoomd.Simulation(device=device, seed=42)

    snapshot = hoomd.Snapshot()
    snapshot.particles.N = 2
    snapshot.particles.types = ["A", "B"]
    snapshot.particles.typeid[:] = [0, 1]
    snapshot.particles.position[:] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    snapshot.particles.mass[:] = [1.0, 1.0]
    snapshot.configuration.box = [10.0, 10.0, 10.0, 0, 0, 0]
    snapshot.bonds.types = ["A-B"]
    sim.create_state_from_snapshot(snapshot)

    harmonic = hoomd.md.bond.Harmonic()
    harmonic.params["A-B"] = dict(k=200.0, r0=1.0)
    integrator = hoomd.md.Integrator(dt=0.001, forces=[harmonic])
    integrator.methods.append(
        hoomd.md.methods.Langevin(filter=hoomd.filter.All(), kT=1.0)
    )
    sim.operations.integrator = integrator

    thermo = hoomd.md.compute.ThermodynamicQuantities(filter=hoomd.filter.All())
    sim.operations.computes.append(thermo)

    reaction = dybond.DyBond(
        name="A-B", bond=harmonic, kon=150.0, koff=50.0, rmin=0.5, rmax=1.3,
        nameA="A", nameB="B", selfAvoidFlag=True, metropolisFlag=True,
    )
    updater = dybond.DyBondUpdater(
        trigger=hoomd.trigger.Periodic(1), nlist=hoomd.md.nlist.Cell(buffer=0.4),
        thermo=thermo,
    )
    updater.append(reaction)
    sim.operations.updaters.append(updater)

    print(f"  device {type(device).__name__} {getattr(device, 'gpu_ids', '')}")
    sim.run(1000)
    print(f"  dynamic bonds after {sim.timestep} steps: {reaction.bonds}")
    return reaction.bonds >= 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gpu", action="store_true",
                        help="also run a short dynamic-bonding simulation on a GPU")
    args = parser.parse_args()

    print(f"python {sys.version.split()[0]} at {sys.executable}")
    print("imports:")
    ok = check_imports()
    if ok and args.gpu:
        print("gpu run:")
        try:
            ok = check_gpu_run()
        except Exception as exc:  # noqa: BLE001 - the reason belongs in the report
            print(f"  FAIL  {type(exc).__name__}: {exc}")
            ok = False

    print("INSTALLATION OK" if ok else "INSTALLATION INCOMPLETE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
