"""
Configuration for OVITO Pro last-frame snapshot rendering.
"""

import sys
from pathlib import Path

SNAPSHOT_DIR = Path(__file__).resolve().parent
ANALYZE_DIR = SNAPSHOT_DIR.parent
if str(ANALYZE_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYZE_DIR))

from batch_config import (  # noqa: E402
    BASE_DIR,
    EPSILON_LIST,
    ETA_LIST,
    FOLDER_PATTERN,
    REPO_ROOT,
    TRAJ_FILENAME,
)

OUTPUT_DIR = REPO_ROOT / "results" / "snapshots"
OUTPUT_FILENAME = "last_frame_eps10_eta0.05.png"

NC_PANEL_LIST = [0, 400, 800, 1200, 1600, 2000]
NROWS = 2
NCOLS = 3

IMAGE_SIZE = (900, 900)
FIG_DPI = 220
PANEL_FIGSIZE_SCALE = 3.6

# OVITO Radius property (centerNC diameter 5 -> radius 2.5; others diameter 1 -> 0.5)
RADIUS_BY_TYPE = {"centerNC": 2.5}
DEFAULT_RADIUS = 0.5

CAMERA_DIR = (-1.0, -1.0, -0.8)
CAMERA_FOV_DEG = 35.0
BACKGROUND = (1.0, 1.0, 1.0)

DEFAULT_EPSILON = EPSILON_LIST[0]
DEFAULT_ETA = ETA_LIST[0]
