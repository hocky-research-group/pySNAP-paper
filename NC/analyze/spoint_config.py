"""
Shared configuration + SPoint discovery for the NC5 (epsilon, kon) sweep.

NC5 is pure nanocolloid: 2000 NC molecules, each 1 `centerNC` core + 6 `patchA`
arms, so particle indices run 0,7,14,... for the cores.  The only dynamic bond
type is `RXNAB` (patchA-patchA), formed by DyBond.
"""

import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

BASE_DIR = REPO_ROOT / "prod" / "spoints"

# Where caches and figures live.  Override with NC_RESULTS_DIR so each sweep
# gets its own directory:
#
#     NC_RESULTS_DIR=results/eps10 python analyze/extract_traj.py
#
# This matters: SPoint names repeat between sweeps (epsilon_8_kon_10_rep_0
# exists in both), and extract_traj.py skips a SPoint whose cache already
# exists, so a shared cache directory silently serves the PREVIOUS sweep's
# trajectory under the new sweep's name.
RESULTS_DIR = Path(os.environ.get("NC_RESULTS_DIR", REPO_ROOT / "results"))
if not RESULTS_DIR.is_absolute():
    RESULTS_DIR = REPO_ROOT / RESULTS_DIR

# The cache belongs to a SWEEP (it is extracted trajectory data); the results
# directory belongs to a FIGURE SET (which runs you chose to draw).  Those are
# different things, so NC_CACHE_DIR can point several figure-set directories
# at one sweep's cache and avoid re-extracting:
#
#     NC_CACHE_DIR=results/cache NC_RESULTS_DIR=results/variant ...
#
# Defaults to <RESULTS_DIR>/cache, which is right when one sweep has one
# figure set.  Point it at a DIFFERENT sweep's cache only deliberately -- that
# is exactly the mix-up NC_RESULTS_DIR exists to prevent.
CACHE_DIR = Path(os.environ.get("NC_CACHE_DIR", RESULTS_DIR / "cache"))
if not CACHE_DIR.is_absolute():
    CACHE_DIR = REPO_ROOT / CACHE_DIR

TRAJ_FILENAME = "trajdump.gsd"

# --- system constants -------------------------------------------------------
N_NC = 2000            # nanocolloids
NC_BEADS = 7           # 1 centerNC + 6 patchA
NC_BOND_SITES = 6      # patchA arms per NC
MAX_DYNAMIC_BONDS = N_NC * NC_BOND_SITES // 2   # 6000, every arm paired

CENTER_TYPE_NAME = "centerNC"
RXNAB_TYPE_NAME = "RXNAB"

# --- time -------------------------------------------------------------------
DT = 0.001             # integrator timestep (params/integrator.json)
TAU = 1000             # steps per tau  (1 tau = 1000 * dt)
EQUIL_STEPS = 500_000  # prod continues equil's step counter; subtract it

# --- SPoint naming ----------------------------------------------------------
# e.g. "epsilon_10_kon_0.1_rep_0"
SPOINT_RE = re.compile(
    r"^epsilon_(?P<epsilon>[-+0-9.eE]+)_kon_(?P<kon>[-+0-9.eE]+)_rep_(?P<rep>[0-9]+)$"
)


def fmt_num(value):
    """10.0 -> '10', 0.1 -> '0.1'."""
    f = float(value)
    return str(int(round(f))) if f == int(f) else ("%g" % f)


def discover_spoints(base_dir=BASE_DIR, traj_filename=TRAJ_FILENAME):
    """Return every SPoint under base_dir, sorted by (epsilon, kon, rep)."""
    base = Path(base_dir)
    found = []
    if not base.is_dir():
        return found
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        m = SPOINT_RE.match(d.name)
        if not m:
            continue
        found.append(
            {
                "epsilon": float(m.group("epsilon")),
                "kon": float(m.group("kon")),
                "rep": int(m.group("rep")),
                "folder": d.name,
                "traj": d / traj_filename,
            }
        )
    found.sort(key=lambda s: (s["epsilon"], s["kon"], s["rep"]))
    return found


# Curve colours, assigned by RANK in the sorted kon list rather than by value,
# so any sweep gets a consistent low->high blue/green/red ordering.  The old
# fixed {0.1, 1.0, 10.0} dict returned None for an unlisted kon, and matplotlib
# resolves color=None from the property cycle whose first entry is #1f77b4 --
# byte-identical to the kon=0.1 blue, so a new value silently drew in an
# existing curve's colour instead of erroring.
# Figure typography, shared by every plot script so the set stays consistent.
FS_TICK = 18     # tick labels
FS_LABEL = 20    # axis labels
FS_LEGEND = 17   # legend entries
FS_ANNOT = 14    # in-axes annotations (1/e, slope guides, reference lines)

KON_PALETTE = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e",
               "#8c564b", "#17becf", "#e377c2"]


def kon_color(kon, kon_list):
    order = sorted(set(float(k) for k in kon_list))
    try:
        i = order.index(float(kon))
    except ValueError:
        i = 0
    return KON_PALETTE[i % len(KON_PALETTE)]


def parse_value_list(text):
    """'2,10,50' or '2 10 50' -> [2.0, 10.0, 50.0]; empty/None -> None."""
    if not text:
        return None
    return [float(x) for x in str(text).replace(",", " ").split()]


def filter_spoints(spoints, epsilon=None, kon=None, tol=1e-9):
    """Restrict a discover_spoints() list to the requested epsilon / kon values."""
    out = spoints
    if epsilon is not None:
        out = [s for s in out if abs(s["epsilon"] - float(epsilon)) < tol]
    if kon is not None:
        want = [float(k) for k in kon]
        out = [s for s in out
               if any(abs(s["kon"] - k) < tol for k in want)]
    return out


def cache_path(sp, cache_dir=None):
    """Per-SPoint .npz cache produced by extract_traj.py."""
    cache_dir = CACHE_DIR if cache_dir is None else cache_dir
    return Path(cache_dir) / (
        f"traj_eps{fmt_num(sp['epsilon'])}_kon{fmt_num(sp['kon'])}"
        f"_rep{sp['rep']}.npz"
    )


def koff(epsilon, kon):
    """koff = kon / exp(epsilon) -- the relation prod/prod.py uses."""
    import math
    return kon / math.exp(epsilon)
