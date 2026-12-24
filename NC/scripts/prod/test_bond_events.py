"""Tests for the dynamic-bond events stored in trajectories, and their correlations.

The numpy and gsd tests run anywhere:
    python -m pytest NC/scripts/prod/test_bond_events.py
The HOOMD tests run where HOOMD-blue and DyBond-v2 are installed, and are
skipped elsewhere.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bond_events as be  # noqa: E402

gsd_hoomd = pytest.importorskip("gsd.hoomd")
CHUNK = "/".join(be.LOG_NAME)


def test_pair_keys_are_order_free_and_unique():
    """A bond is the same bond whichever end is listed first."""
    keys = be.pair_keys(np.array([[3, 1], [1, 3], [0, 2]]), n_particles=5)
    assert keys.tolist() == [0 * 5 + 2, 1 * 5 + 3]


def test_diff_events_reports_formed_and_broken():
    """Formed keys are new in the current set; broken keys are gone from it."""
    formed, broken = be.diff_events(np.array([1, 4, 7]), np.array([4, 7, 9]))
    assert formed.tolist() == [9]
    assert broken.tolist() == [1]


def test_block_round_trip_and_empty_block_is_not_empty():
    """A frame without events still stores a header, so its chunk is never absent."""
    rows = np.array([[11, 0, 1, 1], [12, 2, 3, -1]])
    block = be.pack_block(20, rows)
    assert block.dtype == np.int32 and block.ndim == 1
    assert be.unpack_block(block, 20).tolist() == rows.tolist()
    empty = be.pack_block(30, np.empty((0, 4)))
    assert empty.size == 4
    assert be.unpack_block(empty, 30).shape == (0, 4)
    with pytest.raises(ValueError):
        be.unpack_block(block, 30)


def test_block_refuses_values_beyond_int32():
    """Silent wrap-around would corrupt steps; overflow must fail loudly."""
    with pytest.raises(OverflowError):
        be.pack_block(2 ** 31, np.empty((0, 4)))


def _write_traj(path, frames, n=6, mode="w"):
    """Write frames (step, bonds, event rows) with the event chunk.

    Args:
        path (pathlib.Path): Output file.
        frames (list): (step, list of tag pairs, list of event rows) per frame.
        n (int): Number of particles.
        mode (str): GSD open mode.
    """
    with gsd_hoomd.open(str(path), mode) as f:
        for step, bonds, rows in frames:
            fr = gsd_hoomd.Frame()
            fr.configuration.step = step
            fr.configuration.box = [10, 10, 10, 0, 0, 0]
            fr.particles.N = n
            fr.particles.types = ["A"]
            fr.particles.typeid = np.zeros(n, dtype=np.uint32)
            fr.particles.position = np.zeros((n, 3), dtype=np.float32)
            fr.bonds.types = ["static", "RXNAB"]
            group = [(0, 5)] + list(bonds)          # one static bond, always present
            fr.bonds.N = len(group)
            fr.bonds.group = np.array(group, dtype=np.uint32)
            fr.bonds.typeid = np.array([0] + [1] * len(bonds), dtype=np.uint32)
            fr.log[CHUNK] = be.pack_block(step, np.array(rows).reshape(-1, 4))
            f.append(fr)


def test_trajectory_events_give_lifetimes_finer_than_frames(tmp_path):
    """A bond that breaks and re-forms between frames is two intervals, not one."""
    path = tmp_path / "t.gsd"
    _write_traj(path, [
        (0, [(0, 1)], []),
        (100, [(0, 1), (2, 3)], [[30, 0, 1, -1], [40, 2, 3, 1], [60, 0, 1, 1]]),
        (200, [(2, 3)], [[150, 0, 1, -1]]),
    ])
    rec = be.read_trajectory(path)
    keys, start, stop = be.bond_intervals(rec)
    got = sorted(zip(keys.tolist(), start.tolist(), stop.tolist()))
    # a sweep labelled s changes the state from step s + 1; open bonds last through 200
    assert got == [(1, 0, 31), (1, 61, 151), (2 * 6 + 3, 41, 201)]


def test_events_that_disagree_with_a_frame_are_refused(tmp_path):
    """The stored bonds are the check on the events; a mismatch must not pass."""
    path = tmp_path / "t.gsd"
    _write_traj(path, [(0, [(0, 1)], []), (100, [(0, 1)], [[30, 0, 1, -1]])])
    with pytest.raises(ValueError, match="replay"):
        be.read_trajectory(path)


def test_continuation_frames_append_and_a_repeated_resume_frame_is_skipped(tmp_path):
    """Appending after a restart, even with the resume frame written twice, reads as one run."""
    path = tmp_path / "t.gsd"
    _write_traj(path, [(0, [(0, 1)], []), (100, [(2, 3)], [[10, 0, 1, -1], [20, 2, 3, 1]])])
    _write_traj(path, [(100, [(2, 3)], []), (200, [(2, 3), (0, 1)], [[150, 0, 1, 1]])],
                mode="a")
    rec = be.read_trajectory(path)
    assert rec["frame_steps"].tolist() == [0, 100, 200]
    assert len(rec["events"]) == 3


def _telegraph_intervals(n_bonds, q, p, n_sweeps, seed):
    """Intervals of independent two-state pairs: break with q, re-form with p per sweep.

    Args:
        n_bonds (int): Number of pairs, all bonded at step 0.
        q (float): Break probability per sweep.
        p (float): Formation probability per sweep.
        n_sweeps (int): Sweeps; step s is the state after sweep s.
        seed (int): Generator seed.

    Returns:
        tuple: (keys, start, stop) intervals, open ones closed at n_sweeps + 1.
    """
    rng = np.random.default_rng(seed)
    state = np.ones(n_bonds, dtype=bool)
    since = np.zeros(n_bonds, dtype=np.int64)
    keys, start, stop = [], [], []
    for step in range(1, n_sweeps + 1):
        new = np.where(state, rng.random(n_bonds) >= q, rng.random(n_bonds) < p)
        for i in np.flatnonzero(state & ~new):
            keys.append(i)
            start.append(since[i])
            stop.append(step)
        since[~state & new] = step
        state = new
    for i in np.flatnonzero(state):
        keys.append(i)
        start.append(since[i])
        stop.append(n_sweeps + 1)
    return np.array(keys), np.array(start), np.array(stop)


def test_continuous_correlation_is_the_survival_of_one_bond():
    """With per-sweep break probability q, a bond survives t sweeps with (1-q)^t."""
    q = 0.02
    iv = _telegraph_intervals(400, q, 0.5, 3000, seed=3)
    lags = np.array([0, 10, 50, 100])
    c = be.continuous_correlation(iv, lags, window=(500, 3000))
    assert np.allclose(c, (1 - q) ** lags, rtol=0.05, atol=0.01)


def test_intermittent_correlation_tends_to_the_bound_fraction():
    """Re-formed pairs count, so C_i decays to the equilibrium bound fraction, above C_c."""
    q, p = 0.05, 0.05
    iv = _telegraph_intervals(400, q, p, 4000, seed=5)
    lags = np.array([0, 20, 400])
    ci = be.intermittent_correlation(iv, lags, window=(500, 4000), n_origins=200)
    cc = be.continuous_correlation(iv, lags, window=(500, 4000))
    assert ci[0] == pytest.approx(1.0)
    assert ci[2] == pytest.approx(p / (p + q), abs=0.03)
    assert np.all(ci[1:] > cc[1:])


def test_colloid_level_merges_overlapping_patch_bonds():
    """Two patch bonds between one colloid pair are one colloid bond while either holds."""
    keys = np.array([0 * 14 + 7, 1 * 14 + 8], dtype=np.int64)   # patches of NC 0 and NC 1
    k, a, b = be.merge_to_groups(keys, np.array([0, 5]), np.array([10, 20]),
                                 n_particles=14, beads_per_group=7)
    assert list(zip(k.tolist(), a.tolist(), b.tolist())) == [(0 * 3 + 1, 0, 20)]


try:
    import hoomd
    import hoomd.dybond
except Exception:
    hoomd = None


def _gpu_available():
    """Whether this HOOMD build has a usable GPU."""
    return bool(hoomd.version.gpu_enabled and hoomd.device.GPU.get_available_devices())


def _bonding_sim(device_name, path, mode, seed=7):
    """A bonding A-B lattice with a GSD trajectory carrying the event chunk.

    Args:
        device_name (str): 'cpu' or 'gpu'.
        path (pathlib.Path): Trajectory file; continued from its last frame
            when ``mode`` is 'ab'.
        mode (str): 'wb' for a new run, 'ab' to continue.
        seed (int): Simulation seed.

    Returns:
        tuple: (hoomd.Simulation ready to run, its hoomd.write.GSD writer).
    """
    from hoomd.dybond import DyBondUpdater

    device = hoomd.device.GPU() if device_name == "gpu" else hoomd.device.CPU()
    sim = hoomd.Simulation(device=device, seed=seed)
    if mode == "ab":
        sim.create_state_from_gsd(str(path), frame=-1)
    else:
        n_side = 6
        idx = np.stack(np.meshgrid(*[np.arange(n_side)] * 3, indexing="ij"), -1).reshape(-1, 3)
        snap = hoomd.Snapshot()
        snap.particles.N = len(idx)
        snap.particles.types = ["A", "B"]
        snap.particles.typeid[:] = idx.sum(axis=1) % 2
        snap.particles.position[:] = (idx - (n_side - 1) / 2) * 1.1
        snap.configuration.box = [n_side * 1.1] * 3 + [0, 0, 0]
        snap.bonds.types = ["RXNAB"]
        sim.create_state_from_snapshot(snap)
    cell = hoomd.md.nlist.Cell(buffer=0.4, exclusions=[])
    lj = hoomd.md.pair.LJ(nlist=cell, mode="shift")
    for pair in [("A", "A"), ("A", "B"), ("B", "B")]:
        lj.params[pair] = dict(epsilon=1.0, sigma=1.0)
        lj.r_cut[pair] = 2 ** (1 / 6)
    harm = hoomd.md.bond.Harmonic()
    harm.params["RXNAB"] = dict(k=50.0, r0=1.1)
    integ = hoomd.md.Integrator(dt=0.005, forces=[lj, harm])
    integ.methods.append(hoomd.md.methods.Langevin(filter=hoomd.filter.All(), kT=1.0))
    sim.operations.integrator = integ
    thermo = hoomd.md.compute.ThermodynamicQuantities(filter=hoomd.filter.All())
    sim.operations.computes.append(thermo)
    upd = DyBondUpdater(hoomd.trigger.Periodic(5), cell, thermo)
    upd["A", "B"] = dict(bond=harm, bond_typename="RXNAB", kon=20.0, koff=4.0,
                         rmin=0.8, rmax=1.5, selfAvoidFlag=False)
    sim.operations.updaters.append(upd)
    writer = hoomd.write.GSD(trigger=hoomd.trigger.Periodic(100), filename=str(path),
                             mode=mode, dynamic=["property", "topology"])
    sim.operations.writers.append(writer)
    be.attach_event_log(sim, upd, writer, "RXNAB")
    return sim, writer


@pytest.mark.skipif(hoomd is None, reason="needs HOOMD-blue with DyBond-v2")
@pytest.mark.parametrize("device_name", ["cpu", "gpu"])
def test_logged_events_replay_to_every_frame_across_a_continuation(tmp_path, device_name):
    """Events between frames replay to each frame's bonds, through a restart.

    read_trajectory checks the replay at every frame, so success here means no
    event was lost, duplicated, or misattributed between frames or segments.
    """
    if device_name == "gpu" and not _gpu_available():
        pytest.skip("no GPU")
    path = tmp_path / "traj.gsd"
    for mode in ("wb", "ab"):
        sim, writer = _bonding_sim(device_name, path, mode)
        sim.run(1000)
        writer.flush()   # the writer buffers frames; a job segment ends with them on disk
        del sim, writer
    rec = be.read_trajectory(path)
    assert rec["frame_steps"][-1] == 2000
    assert len(rec["frame_steps"]) >= 20
    broken = int((rec["events"][:, 2] == be.BROKEN).sum())
    assert broken > 20                   # bonds broke during the run, so lifetimes are finite
    keys, start, stop = be.bond_intervals(rec)
    assert np.all(stop > start)
