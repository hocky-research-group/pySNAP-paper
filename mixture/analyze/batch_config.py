"""
Configuration for tPNC5 GSD analysis batch scripts.
"""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Production trajectories now live under the pySNAP workflow layout:
#   <repo>/prod/spoints/epsilon_{epsilon}_eta_{eta}_nc_{nc}/trajdump.gsd
BASE_DIR = REPO_ROOT / "prod" / "spoints"
OUTPUT_DBONDT = REPO_ROOT / "results" / "dbondt"
OUTPUT_CONNECTIVITY = REPO_ROOT / "results" / "connectivity"
OUTPUT_SK = REPO_ROOT / "results" / "sk"

EPSILON_LIST = [10]
ETA_LIST = [0.05]
NC_LIST = [0, 400, 800, 1200, 1600, 1800, 2000]

FOLDER_PATTERN = "epsilon_{epsilon}_eta_{eta}_nc_{nc}"
TRAJ_FILENAME = "trajdump.gsd"

OUTPUT_PATTERN_DBONDT = "dbondt_nc{nc}_eps{epsilon}_eta{eta}.dat"
# Intermolecular-only type counts (self-bonds excluded) for per-molecule plots.
OUTPUT_PATTERN_DBONDT_INTER = "dbondt_inter_nc{nc}_eps{epsilon}_eta{eta}.dat"
# Intramolecular-only type counts (tPEG self-bonds) for the intramolecular plots.
OUTPUT_PATTERN_DBONDT_INTRA = "dbondt_intra_nc{nc}_eps{epsilon}_eta{eta}.dat"
OUTPUT_PATTERN_DEGREE = "degree_nc{nc}_eps{epsilon}_eta{eta}.npz"
OUTPUT_PATTERN_MULTIBOND = "multibond_nc{nc}_eps{epsilon}_eta{eta}.npz"
OUTPUT_PATTERN_SK = "sk_nc{nc}_eps{epsilon}_eta{eta}.pkl"

TAU = 1000

NC_BEADS = 7
TPEG_BEADS = 25
TPEG_BOND_SITES = 4
NC_BOND_SITES = 6

DEGREE_SUBDIR = "degree"
MULTIBOND_SUBDIR = "multibond"

N_FRAMES_AVG = 100


# ---------------------------------------------------------------------------
# SPoint discovery (workflow output under prod/spoints/)
# ---------------------------------------------------------------------------
# Matches workflow SPoint directory names, e.g. "epsilon_10_eta_0.05_nc_1200"
# (also tolerates float-formatted values like "epsilon_10.0").
SPOINT_RE = re.compile(
    r"epsilon_(?P<epsilon>[-+0-9.eE]+)_eta_(?P<eta>[-+0-9.eE]+)_nc_(?P<nc>[0-9]+)"
)


def fmt_num(value):
    """Format a numeric value for output filenames: int if whole, else compact float.

    10.0 -> "10", 0.05 -> "0.05", 1200 -> "1200"  (reproduces the old naming).
    """
    f = float(value)
    return str(int(round(f))) if f == int(f) else ("%g" % f)


def discover_spoints(base_dir, traj_filename=TRAJ_FILENAME):
    """Scan a workflow spoints directory and return the runs found.

    Returns a list of dicts sorted by (epsilon, eta, nc):
        {"epsilon": float, "eta": float, "nc": int, "folder": str, "traj": Path}
    Independent of predefined parameter lists, so it works for any sweep values.
    """
    base = Path(base_dir)
    found = []
    if not base.is_dir():
        return found
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        m = SPOINT_RE.search(d.name)
        if not m:
            continue
        found.append(
            {
                "epsilon": float(m.group("epsilon")),
                "eta": float(m.group("eta")),
                "nc": int(m.group("nc")),
                "folder": d.name,
                "traj": d / traj_filename,
            }
        )
    found.sort(key=lambda s: (s["epsilon"], s["eta"], s["nc"]))
    return found


def find_spoint(base_dir, nc, epsilon=None, eta=None, traj_filename=TRAJ_FILENAME):
    """Return the SPoint dict for a given nc (and optional epsilon/eta), or None."""
    for sp in discover_spoints(base_dir, traj_filename):
        if sp["nc"] != int(nc):
            continue
        if epsilon is not None and abs(sp["epsilon"] - float(epsilon)) > 1e-9:
            continue
        if eta is not None and abs(sp["eta"] - float(eta)) > 1e-9:
            continue
        return sp
    return None
