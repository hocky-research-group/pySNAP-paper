"""Dynamic-bond events stored in the trajectory, and the correlations they yield.

A HOOMD updater placed after the DyBond updater, on the same period, compares
the bonds of one type with those of the previous sweep and buffers every
formation and break.  The trajectory's GSD writer logs the buffer with each
frame and the buffer then empties.  HOOMD writes frame k, of step S_k, before
the updaters of step S_k run, so frame k carries the sweeps labelled
S_{k-1} <= s < S_k, and the change made by the sweep labelled s first shows in
the state at step s + 1.  Bond lifetimes are therefore
resolved to one sweep, which the frames alone cannot do: a bond that breaks and
re-forms between two frames looks unbroken there.

Stored layout: the GSD chunk ``log/<name>`` (``LOG_NAME`` for NC) of each frame
is a flat int32 array read as rows of four,
    row 0       (frame step, number of events M, 0, 0)
    rows 1..M   (sweep step s, tag i, tag j, code)   with i < j
with code +1 for a formation and -1 for a break, in the order they happened.
The header row keeps the chunk non-empty: GSD readers substitute frame 0's
value for a chunk that a frame lacks.  Because events travel with the frames,
a continuation that resumes from the last frame and appends to the trajectory
keeps the record consistent without further bookkeeping.

Correlation functions, over origins t0 in a window [lo, hi):
    continuous   C_c(t) = fraction of bonds present at t0 that stay bonded
                 without a break through t0 + t
    intermittent C_i(t) = fraction of bonds present at t0 that are present at
                 t0 + t, whatever happened between
"""

import numpy as np

try:
    import hoomd
    _ActionBase = hoomd.custom.Action
except ImportError:  # analysis without HOOMD
    hoomd = None
    _ActionBase = object

LOG_NAME = ("dybond", "RXNAB", "events")
FORMED, BROKEN = 1, -1
INT32_MAX = np.iinfo(np.int32).max


def pair_keys(group, n_particles):
    """Sorted unique keys lo * n_particles + hi of bonds given as tag pairs.

    Args:
        group (numpy.ndarray): Integer array of shape (M, 2), the tags of each
            bond's two particles, in either order.
        n_particles (int): Number of particles.

    Returns:
        numpy.ndarray: Sorted unique int64 keys.
    """
    group = np.asarray(group, dtype=np.int64).reshape(-1, 2)
    return np.unique(group.min(axis=1) * n_particles + group.max(axis=1))


def diff_events(previous, current):
    """Bonds formed and broken between two sorted key sets.

    Args:
        previous (numpy.ndarray): Sorted unique keys before the sweep.
        current (numpy.ndarray): Sorted unique keys after the sweep.

    Returns:
        tuple: (formed, broken), the keys only in ``current`` and only in
        ``previous``.
    """
    formed = np.setdiff1d(current, previous, assume_unique=True)
    broken = np.setdiff1d(previous, current, assume_unique=True)
    return formed, broken


def pack_block(frame_step, events):
    """The flat int32 log chunk of one frame.

    Args:
        frame_step (int): Timestep of the frame.
        events (numpy.ndarray): Event rows (step, tag i, tag j, code), shape
            (M, 4).

    Returns:
        numpy.ndarray: Flat int32 array, header row first.

    Raises:
        OverflowError: If a step or tag does not fit in int32.
    """
    events = np.asarray(events, dtype=np.int64).reshape(-1, 4)
    block = np.vstack([[frame_step, len(events), 0, 0], events])
    if block.max(initial=0) > INT32_MAX:
        raise OverflowError("bond event log: a step or tag exceeds int32")
    return block.astype(np.int32).ravel()


def unpack_block(chunk, frame_step=None):
    """Event rows of one frame's log chunk.

    Args:
        chunk (numpy.ndarray): The flat chunk as stored.
        frame_step (int or None): The frame's timestep, checked against the
            header row when given.

    Returns:
        numpy.ndarray: int64 rows (step, tag i, tag j, code), shape (M, 4).

    Raises:
        ValueError: If the chunk is malformed or belongs to another frame.
    """
    rows = np.asarray(chunk, dtype=np.int64).reshape(-1, 4)
    step, count = int(rows[0, 0]), int(rows[0, 1])
    if count != len(rows) - 1:
        raise ValueError(f"event chunk header says {count} events, holds {len(rows) - 1}")
    if frame_step is not None and step != frame_step:
        raise ValueError(f"event chunk of step {step} stored in frame of step {frame_step}")
    return rows[1:]


def read_trajectory(path, bond_type="RXNAB", log_name=LOG_NAME):
    """Bonds of the first frame and all events after it, from a trajectory.

    Every frame's event chunk is checked against the frame's step, steps must
    increase from frame to frame (a repeated frame with no events and the same
    bonds, as a continuation may write where it resumes, is skipped), and replaying the events must reproduce each
    frame's bonds of ``bond_type``.

    Args:
        path (str or os.PathLike): GSD trajectory written with the event log.
        bond_type (str): Bond type the events refer to.
        log_name (tuple): Log name of the chunk, without the ``log/`` prefix.

    Returns:
        dict: ``n_particles``; ``start_step`` and ``start_keys`` (sorted keys
        of the first frame's bonds); ``events``, int64 rows (step, key, code)
        in time order, where step is the first step whose state shows the
        change (the sweep's step plus one); ``frame_steps``.

    Raises:
        ValueError: If any of the checks fails.
    """
    import gsd.hoomd

    chunk_name = "/".join(log_name)
    events, frame_steps = [], []
    with gsd.hoomd.open(str(path), "r") as traj:
        first = traj[0]
        n = int(first.particles.N)
        held = None
        for k, frame in enumerate(traj):
            step = int(frame.configuration.step)
            keys = _frame_keys(frame, bond_type, n)
            if k == 0:
                start_step, start_keys = step, keys
                held = set(keys.tolist())
            else:
                rows = unpack_block(frame.log[chunk_name], step)
                if step == frame_steps[-1] and len(rows) == 0 and held == set(keys.tolist()):
                    continue  # a continuation re-wrote the frame it resumed from
                if step <= frame_steps[-1]:
                    raise ValueError(f"{path}: frame {k} step {step} does not increase")
                key = rows[:, 1] * n + rows[:, 2]
                for kk, c in zip(key.tolist(), rows[:, 3].tolist()):
                    if c == FORMED:
                        held.add(kk)
                    else:
                        held.discard(kk)
                if held != set(keys.tolist()):
                    raise ValueError(f"{path}: events do not replay to the bonds of "
                                     f"frame {k} (step {step})")
                events.append(np.column_stack([rows[:, 0] + 1, key, rows[:, 3]]))
            frame_steps.append(step)
    events = np.vstack(events) if events else np.empty((0, 3), dtype=np.int64)
    return {"n_particles": n, "start_step": start_step, "start_keys": start_keys,
            "events": events, "frame_steps": np.array(frame_steps)}


def _frame_keys(frame, bond_type, n_particles):
    """Sorted keys of a frame's bonds of one type.

    Args:
        frame (gsd.hoomd.Frame): Trajectory frame.
        bond_type (str): Bond type name.
        n_particles (int): Number of particles.

    Returns:
        numpy.ndarray: Sorted unique keys.
    """
    types = list(frame.bonds.types)
    if bond_type not in types or frame.bonds.N == 0:
        return np.empty(0, dtype=np.int64)
    group = np.asarray(frame.bonds.group)[np.asarray(frame.bonds.typeid) == types.index(bond_type)]
    return pair_keys(group, n_particles)


def bond_intervals(record, end_step=None):
    """Lifetime intervals of every bond in a trajectory record.

    A bond formed at step a and broken at step b is present for steps in
    [a, b).  Bonds present in the first frame start there (their true start is
    earlier, so their intervals are left-censored); bonds present in the last
    frame stop at ``end_step``, by default one step after that frame, so they
    count as present through it (right-censored).

    Args:
        record (dict): Output of ``read_trajectory``.
        end_step (int or None): Closing step; defaults to the last frame's
            step plus one.

    Returns:
        tuple: (keys, start, stop), int64 arrays of equal length.
    """
    if end_step is None:
        end_step = int(record["frame_steps"][-1]) + 1
    open_at = {k: record["start_step"] for k in record["start_keys"].tolist()}
    keys, start, stop = [], [], []
    ev = record["events"]
    for step, key, code in zip(ev[:, 0].tolist(), ev[:, 1].tolist(), ev[:, 2].tolist()):
        if code == FORMED:
            open_at.setdefault(key, step)
        elif key in open_at:
            keys.append(key)
            start.append(open_at.pop(key))
            stop.append(step)
    for key, a in open_at.items():
        keys.append(key)
        start.append(a)
        stop.append(end_step)
    return (np.array(keys, dtype=np.int64), np.array(start, dtype=np.int64),
            np.array(stop, dtype=np.int64))


def merge_to_groups(keys, start, stop, n_particles, beads_per_group):
    """Map particle bonds to bonds between groups of consecutive particles.

    Group g holds particles [g * beads_per_group, (g + 1) * beads_per_group).
    Bonds inside one group are dropped.  Intervals of one group pair that
    overlap or touch merge, so the group pair counts as bonded while any of its
    particle bonds holds.

    Args:
        keys (numpy.ndarray): Particle-pair keys, lo * n_particles + hi.
        start (numpy.ndarray): Interval starts.
        stop (numpy.ndarray): Interval stops.
        n_particles (int): Number of particles.
        beads_per_group (int): Particles per group (7 for an NC5 colloid).

    Returns:
        tuple: (keys, start, stop) for group pairs, with group keys
        lo * (n_particles // beads_per_group + 1) + hi.
    """
    a = keys // n_particles // beads_per_group
    b = keys % n_particles // beads_per_group
    keep = a != b
    stride = n_particles // beads_per_group + 1
    gk = np.minimum(a, b)[keep] * stride + np.maximum(a, b)[keep]
    s, e = start[keep], stop[keep]
    order = np.lexsort((s, gk))
    gk, s, e = gk[order], s[order], e[order]
    out_k, out_s, out_e = [], [], []
    for k, a0, b0 in zip(gk.tolist(), s.tolist(), e.tolist()):
        if out_k and out_k[-1] == k and a0 <= out_e[-1]:
            out_e[-1] = max(out_e[-1], b0)
        else:
            out_k.append(k)
            out_s.append(a0)
            out_e.append(b0)
    return (np.array(out_k, dtype=np.int64), np.array(out_s, dtype=np.int64),
            np.array(out_e, dtype=np.int64))


def continuous_correlation(intervals, lags, window):
    """Continuous bond correlation C_c(t), averaged over all origins in a window.

    Origins t0 run over [lo, hi - t); a bond counts in the numerator when it is
    present without a break over [t0, t0 + t].  With interval ends and lags on
    the sweep grid this equals counting origins on that grid.

    Args:
        intervals (tuple): (keys, start, stop), as ``bond_intervals`` returns.
        lags (numpy.ndarray): Lags t in steps.
        window (tuple): (lo, hi), the steps bounding the origins and lags.

    Returns:
        numpy.ndarray: C_c at each lag.
    """
    lo, hi = window
    _, start, stop = intervals
    a = np.maximum(start, lo)
    out = np.empty(len(lags))
    for i, t in enumerate(np.asarray(lags)):
        num = np.clip(np.minimum(stop - t, hi - t) - a, 0, None).sum()
        den = np.clip(np.minimum(stop, hi - t) - a, 0, None).sum()
        out[i] = num / den if den else np.nan
    return out


def intermittent_correlation(intervals, lags, window, n_origins=100):
    """Intermittent bond correlation C_i(t) over evenly spaced origins.

    Args:
        intervals (tuple): (keys, start, stop), as ``bond_intervals`` returns.
        lags (numpy.ndarray): Lags t in steps.
        window (tuple): (lo, hi), the steps bounding origins and lags.
        n_origins (int): Number of origins spread over [lo, hi - t).

    Returns:
        numpy.ndarray: C_i at each lag.
    """
    lo, hi = window
    keys, start, stop = intervals

    def present(t):
        """Keys present at step t."""
        return np.unique(keys[(start <= t) & (t < stop)])

    out = np.empty(len(lags))
    for i, t in enumerate(np.asarray(lags)):
        num = den = 0
        for t0 in np.linspace(lo, hi - t - 1, n_origins).astype(np.int64):
            p0 = present(t0)
            num += np.intersect1d(p0, present(t0 + t), assume_unique=True).size
            den += p0.size
        out[i] = num / den if den else np.nan
    return out


class BondEventAction(_ActionBase):
    """HOOMD custom action that buffers one bond type's events after each sweep.

    ``events`` returns the buffered events as a log chunk and empties the
    buffer, so exactly one writer may log it.

    Args:
        bond_typename (str): Bond type to record.
    """

    def __init__(self, bond_typename):
        super().__init__()
        self.bond_typename = bond_typename
        self._previous = None
        self._buffer = []

    def attach(self, simulation):
        """Bind to a simulation and take its current bonds as the baseline.

        Args:
            simulation (hoomd.Simulation): The simulation.
        """
        super().attach(simulation)
        self._sim = simulation
        self._typeid = list(simulation.state.bond_types).index(self.bond_typename)
        self._n = simulation.state.N_particles
        self._previous = self._current()

    def _current(self):
        """Sorted keys of the logged bond type in the current state.

        Returns:
            numpy.ndarray: Sorted unique keys.
        """
        with self._state.cpu_local_snapshot as snap:
            typeid = np.array(snap.bonds.typeid, copy=True)
            group = np.array(snap.bonds.group, copy=True)
        return pair_keys(group[typeid == self._typeid], self._n)

    def act(self, timestep):
        """Buffer the bonds formed and broken since the last call.

        Args:
            timestep (int): Current timestep.
        """
        current = self._current()
        formed, broken = diff_events(self._previous, current)
        for keys, code in ((broken, BROKEN), (formed, FORMED)):
            if keys.size:
                self._buffer.append(np.column_stack([
                    np.full(keys.size, timestep), keys // self._n, keys % self._n,
                    np.full(keys.size, code)]))
        self._previous = current

    def events(self):
        """The buffered events as a frame's log chunk; empties the buffer.

        Returns:
            numpy.ndarray: Flat int32 chunk, see the module docstring.
        """
        rows = np.vstack(self._buffer) if self._buffer else np.empty((0, 4))
        self._buffer = []
        return pack_block(self._sim.timestep, rows)


def attach_event_log(sim, dybond_updater, trajectory_writer, bond_typename,
                     log_name=LOG_NAME):
    """Record ``bond_typename`` events into ``trajectory_writer``'s frames.

    Adds a CustomUpdater on the DyBond updater's trigger after it, and a
    logger quantity ``log/<log_name>`` to the GSD writer.  Call before the
    first ``sim.run``.

    Args:
        sim (hoomd.Simulation): The simulation, with the DyBond updater added.
        dybond_updater (hoomd.dybond.DyBondUpdater): The bonding updater.
        trajectory_writer (hoomd.write.GSD): The trajectory writer.
        bond_typename (str): Bond type the DyBond updater creates.
        log_name (tuple): Name under ``log/`` in the GSD file.

    Returns:
        BondEventAction: The action, for inspection.

    Raises:
        ValueError: If the writer already logs through a logger that cannot
            take the quantity.
    """
    action = BondEventAction(bond_typename)
    sim.operations.updaters.append(
        hoomd.update.CustomUpdater(trigger=dybond_updater.trigger, action=action))
    logger = trajectory_writer.logger
    if logger is None:
        logger = hoomd.logging.Logger(categories=["sequence"])
    logger[log_name] = (action, "events", "sequence")
    trajectory_writer.logger = logger
    return action
