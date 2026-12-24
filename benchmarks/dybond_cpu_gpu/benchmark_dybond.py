"""Cost of DyBond-v2 sweeps on CPU and GPU, against system size and sweep period.

System: N spheres on a jittered simple cubic lattice at number density 0.5,
alternately typed A and B, with WCA repulsion and a harmonic A-B bond that
DyBond forms (kon) and breaks (koff) between pairs inside [rmin, rmax].  The
candidate count, the number of A-B pairs inside [rmin, rmax] in the timed
starting configuration, measures how many bonds the updater can consider.

For each N, the same configuration runs in three modes:
    md        molecular dynamics alone
    dybond    plus a DyBondUpdater on Periodic(period)
    dybond+log  plus the NC production bond-event recorder on the same period
                (events are buffered, not written, so this times the recording)
Each run equilibrates the bonds for ``warm`` steps untimed, then times ``steps``
steps.  The DyBond cost per sweep is (t_dybond - t_md) / (steps / period).

    python benchmark_dybond.py --device gpu --out results.dat \
        --sizes 1000 8000 64000 216000 --periods 1 10 100

Output: one line per run appended to ``--out``, with a header naming the
software and the seed when the file is new.
"""

import argparse
import os
import platform
import sys
import time

import numpy as np

DENSITY = 0.5
DT = 0.005
KON, KOFF = 1.0, 0.1          # kon dt n <= 1 for n up to 200
RMIN, RMAX, R0, KBOND = 0.8, 1.5, 1.1, 50.0


def lattice(n_side, seed):
    """Jittered simple cubic positions at number density DENSITY.

    Args:
        n_side (int): Particles per box edge; N = n_side ** 3.
        seed (int): Seed of the jitter.

    Returns:
        tuple: (positions (N, 3) float array, types (N,) int array alternating
        A and B in a checkerboard, box edge length float).
    """
    a = DENSITY ** (-1.0 / 3.0)
    edge = n_side * a
    idx = np.stack(np.meshgrid(*[np.arange(n_side)] * 3, indexing="ij"), -1).reshape(-1, 3)
    rng = np.random.default_rng(seed)
    pos = (idx + 0.5) * a - edge / 2 + rng.uniform(-0.1, 0.1, idx.shape)
    return pos, idx.sum(axis=1) % 2, edge


def count_candidates(pos, typeid, edge):
    """Number of A-B pairs whose distance lies in [RMIN, RMAX], periodic box.

    Args:
        pos (numpy.ndarray): Positions, shape (N, 3), inside [-edge/2, edge/2).
        typeid (numpy.ndarray): 0 for A, 1 for B.
        edge (float): Cubic box edge.

    Returns:
        int: Candidate pair count.
    """
    from scipy.spatial import cKDTree

    tree = cKDTree(np.mod(pos + edge / 2, edge), boxsize=edge)
    pairs = tree.query_pairs(RMAX, output_type="ndarray")
    d = pos[pairs[:, 0]] - pos[pairs[:, 1]]
    d -= edge * np.round(d / edge)
    r = np.linalg.norm(d, axis=1)
    ab = typeid[pairs[:, 0]] != typeid[pairs[:, 1]]
    return int(np.count_nonzero(ab & (r >= RMIN)))


def build(device, pos, typeid, edge, mode, period, seed):
    """A simulation in the given mode.

    Args:
        device (hoomd.device.Device): CPU or GPU device.
        pos (numpy.ndarray): Positions.
        typeid (numpy.ndarray): Particle types, 0 for A, 1 for B.
        edge (float): Box edge.
        mode (str): 'md', 'dybond' or 'dybond+log'.
        period (int): DyBond sweep period in steps.
        seed (int): Simulation seed.

    Returns:
        tuple: (hoomd.Simulation, the bond-event action or None).
    """
    import hoomd
    from hoomd.dybond import DyBondUpdater

    snap = hoomd.Snapshot()
    snap.particles.N = len(pos)
    snap.particles.types = ["A", "B"]
    snap.particles.typeid[:] = typeid
    snap.particles.position[:] = pos
    snap.configuration.box = [edge, edge, edge, 0, 0, 0]
    snap.bonds.types = ["A-B"]
    sim = hoomd.Simulation(device=device, seed=seed)
    sim.create_state_from_snapshot(snap)
    cell = hoomd.md.nlist.Cell(buffer=0.4, exclusions=[])
    wca = hoomd.md.pair.LJ(nlist=cell, mode="shift")
    for pair in [("A", "A"), ("A", "B"), ("B", "B")]:
        wca.params[pair] = dict(epsilon=1.0, sigma=1.0)
        wca.r_cut[pair] = 2 ** (1 / 6)
    harm = hoomd.md.bond.Harmonic()
    harm.params["A-B"] = dict(k=KBOND, r0=R0)
    integ = hoomd.md.Integrator(dt=DT, forces=[wca, harm])
    integ.methods.append(hoomd.md.methods.Langevin(filter=hoomd.filter.All(), kT=1.0))
    sim.operations.integrator = integ
    thermo = hoomd.md.compute.ThermodynamicQuantities(filter=hoomd.filter.All())
    sim.operations.computes.append(thermo)
    logger = None
    if mode != "md":
        upd = DyBondUpdater(hoomd.trigger.Periodic(period), cell, thermo,
                            use_set_temperature=True)
        upd["A", "B"] = dict(bond=harm, bond_typename="A-B", kon=KON, koff=KOFF,
                             rmin=RMIN, rmax=RMAX, selfAvoidFlag=False)
        sim.operations.updaters.append(upd)
    if mode == "dybond+log":
        import bond_events
        logger = bond_events.BondEventAction("A-B")
        sim.operations.updaters.append(
            hoomd.update.CustomUpdater(trigger=upd.trigger, action=logger))
    return sim, logger


def timed(sim, steps):
    """Wall time of ``steps`` steps; run() returns once the device has finished.

    Args:
        sim (hoomd.Simulation): Simulation.
        steps (int): Steps to time.

    Returns:
        float: Seconds.
    """
    sim.run(0)
    t0 = time.perf_counter()
    sim.run(steps)
    return time.perf_counter() - t0


def main():
    """Run the benchmark grid and append the results."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", choices=["cpu", "gpu"], required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 8000, 64000, 216000],
                    help="particle counts; each is rounded to a cube")
    ap.add_argument("--periods", type=int, nargs="+", default=[1, 10, 100])
    ap.add_argument("--steps", type=int, default=2000, help="timed steps per run")
    ap.add_argument("--warm", type=int, default=1000, help="untimed steps per run")
    ap.add_argument("--seed", type=int, default=1211, help="HOOMD seeds are 16-bit")
    ap.add_argument("--event-module-dir", default=None,
                    help="directory holding bond_events.py (NC/scripts/prod)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.event_module_dir:
        sys.path.insert(0, args.event_module_dir)

    import hoomd
    import hoomd.dybond

    device = hoomd.device.GPU() if args.device == "gpu" else hoomd.device.CPU()
    dev_name = os.environ.get("BENCH_DEVICE_NAME", platform.machine())
    new = not os.path.exists(args.out)
    with open(args.out, "a") as out:
        if new:
            out.write(f"# DyBond-v2 sweep cost. HOOMD-blue {hoomd.version.version}, "
                      f"dybond {os.path.dirname(hoomd.dybond.__file__)}\n")
            out.write(f"# density {DENSITY}, dt {DT}, kon {KON}, koff {KOFF}, "
                      f"window [{RMIN}, {RMAX}], seed {args.seed}, "
                      f"warm {args.warm} steps, timed {args.steps} steps\n")
            out.write("# device device_name N candidates period mode steps seconds "
                      "tps bonds_end\n")
        for n_req in args.sizes:
            n_side = int(round(n_req ** (1 / 3)))
            pos, typeid, edge = lattice(n_side, args.seed)
            n_cand = count_candidates(pos, typeid, edge)
            runs = [("md", 0)] + [(m, p) for p in args.periods
                                  for m in ("dybond", "dybond+log")]
            for mode, period in runs:
                sim, _ = build(device, pos, typeid, edge, mode, max(period, 1), args.seed)
                sim.run(args.warm)
                seconds = timed(sim, args.steps)
                n_bonds = sim.state.N_bonds
                line = (f"{args.device} {dev_name.replace(' ', '_')} {len(pos)} {n_cand} "
                        f"{period} {mode} {args.steps} {seconds:.4f} "
                        f"{args.steps / seconds:.1f} {n_bonds}")
                print(line, flush=True)
                out.write(line + "\n")
                out.flush()
                del sim


if __name__ == "__main__":
    main()
