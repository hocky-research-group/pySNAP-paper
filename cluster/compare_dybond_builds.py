"""Run one production SPoint briefly and fingerprint its state, to compare two DyBond builds.

Builds the simulation exactly as the examples' production drivers do (stage parameter
merge, koff from epsilon, use_set_temperature applied after the build), on the device
given, then runs it in chunks and records after each chunk a SHA-256 of the sorted
dynamic bonds and of the particle positions. Two builds that give identical fingerprints
from the same SPoint copy and seed produced bit-identical trajectories.

Usage, from inside a copy of a production SPoint whose trajdump.gsd has been removed
(so the run starts from the stage's initial configuration):
    python compare_dybond_builds.py --device cpu --steps 20000 --chunk 500 \
        --out fingerprints.json [--plugin-dir DIR] [--cast-num-molecules]

--plugin-dir puts DIR first on hoomd's package path, so DIR/dybond is imported as
hoomd.dybond instead of the installed plugin.
"""

import argparse
import hashlib
import json

import numpy as np


def parse_args():
    """Return the command-line arguments.

    Returns:
        argparse.Namespace: device (str), steps (int), chunk (int), out (str),
        plugin_dir (str or None), cast_num_molecules (bool).
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", choices=["cpu", "gpu"], required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plugin-dir", default=None)
    ap.add_argument("--cast-num-molecules", action="store_true",
                    help="cast each molecule's num_molecules to int, as the NC and "
                         "mixture drivers do")
    return ap.parse_args()


def build(device, cast_num_molecules):
    """Build the production simulation the way the examples' drivers do.

    device (str): "cpu" or "gpu", replacing the device in the parameters.
    cast_num_molecules (bool): apply the NC and mixture drivers' int cast.
    Returns:
        tuple: (hoomd.Simulation, dict of HOOMD objects, list of dynamic bond type names).
    """
    import snap_workflow as workflow
    import snap_simulate as simulate

    params = workflow.load_params()
    for stage in ("equil", "prod"):
        overrides = params.params.pop(stage, {})
        for key, value in overrides.items():
            if key in params.params:
                params.params[key].update(value)
            else:
                params.params[key] = value
    params.update()
    if cast_num_molecules:
        for mol in params.params.get("molecules", {}).values():
            if "num_molecules" in mol:
                mol["num_molecules"] = int(mol["num_molecules"])
    for spec in params["dybond"]["specs"].values():
        if spec.get("koff") is None and spec.get("epsilon") is not None:
            spec["koff"] = float(spec["kon"]) / np.exp(float(spec["epsilon"]))
        spec.pop("epsilon", None)
    use_set_temperature = bool(params["dybond"].pop("use_set_temperature", False))
    params["simulation"]["device"] = device.upper()
    sim, objs = simulate.hoomd.build_simulation(params)
    objs["dybond"].use_set_temperature = use_set_temperature
    names = [spec["bond_typename"] for spec in params["dybond"]["specs"].values()]
    return sim, objs, names


def fingerprint(sim, names):
    """Return hashes and counts of the current dynamic bonds and positions.

    sim (hoomd.Simulation): the running simulation.
    names (list of str): dynamic bond type names.
    Returns:
        dict: step, n_bonds, bonds_sha256, positions_sha256.
    """
    snap = sim.state.get_snapshot()
    ids = [snap.bonds.types.index(n) for n in names]
    mask = np.isin(snap.bonds.typeid, ids)
    pairs = np.sort(np.asarray(snap.bonds.group)[mask], axis=1)
    order = np.lexsort((pairs[:, 1], pairs[:, 0])) if len(pairs) else []
    pairs = np.ascontiguousarray(pairs[order], dtype=np.int64)
    pos = np.ascontiguousarray(snap.particles.position, dtype=np.float64)
    return dict(step=int(sim.timestep), n_bonds=int(len(pairs)),
                bonds_sha256=hashlib.sha256(pairs.tobytes()).hexdigest(),
                positions_sha256=hashlib.sha256(pos.tobytes()).hexdigest())


def main():
    """Build, run in chunks, and write the fingerprints and provenance as JSON."""
    args = parse_args()
    import hoomd
    if args.plugin_dir:
        hoomd.__path__.insert(0, args.plugin_dir)
    import hoomd.dybond
    sim, objs, names = build(args.device, args.cast_num_molecules)
    record = dict(plugin=hoomd.dybond.__file__, hoomd=hoomd.version.version,
                  device=args.device, seed=int(sim.seed), start=int(sim.timestep),
                  frames=[fingerprint(sim, names)])
    for _ in range(args.steps // args.chunk):
        sim.run(args.chunk)
        record["frames"].append(fingerprint(sim, names))
    with open(args.out, "w") as f:
        json.dump(record, f, indent=1)
    last = record["frames"][-1]
    print(f"{record['plugin']}: {len(record['frames'])} frames to step {last['step']}, "
          f"{last['n_bonds']} dynamic bonds")


if __name__ == "__main__":
    main()
