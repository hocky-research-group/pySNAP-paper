"""
Single pass over each NC5 prod trajectory -> compact .npz cache.

For every frame we store
    step        : simulation timestep
    n_dynamic   : number of RXNAB bonds
    pos_center  : UNWRAPPED centerNC positions (2000, 3), float32

Unwrapping uses the GSD image flags (the prod writer has
`dynamic: [property, momentum, topology]`, and `momentum` covers `image`), so
displacements are valid at arbitrarily long lag times -- the minimum-image
convention used in ../fskt/fskt_analysis.py silently caps displacements at L/2
and would flatten Fs(k,t) at long times.

Usage:  python extract_traj.py [--overwrite] [folder ...]
"""

import sys
import time
from pathlib import Path

import gsd.hoomd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spoint_config import (
    CACHE_DIR,
    CENTER_TYPE_NAME,
    RXNAB_TYPE_NAME,
    cache_path,
    discover_spoints,
)


def extract(traj_file, out_file):
    with gsd.hoomd.open(str(traj_file), "r") as traj:
        nframes = len(traj)
        if nframes == 0:
            raise ValueError("empty trajectory")

        s0 = traj[0]
        ptypes = list(s0.particles.types)
        btypes = list(s0.bonds.types)
        if CENTER_TYPE_NAME not in ptypes:
            raise ValueError(f"no {CENTER_TYPE_NAME} in particle types {ptypes}")
        if RXNAB_TYPE_NAME not in btypes:
            raise ValueError(f"no {RXNAB_TYPE_NAME} in bond types {btypes}")
        center_id = ptypes.index(CENTER_TYPE_NAME)
        rxnab_id = btypes.index(RXNAB_TYPE_NAME)

        center_idx = np.where(s0.particles.typeid == center_id)[0]
        n_center = len(center_idx)
        box = np.asarray(s0.configuration.box[:3], dtype=np.float64)

        steps = np.zeros(nframes, dtype=np.int64)
        ndyn = np.zeros(nframes, dtype=np.int32)
        pos = np.zeros((nframes, n_center, 3), dtype=np.float32)
        boxes = np.zeros((nframes, 3), dtype=np.float32)

        t_start = time.time()
        for i in range(nframes):
            snap = traj[i]
            steps[i] = snap.configuration.step
            boxes[i] = snap.configuration.box[:3]
            ndyn[i] = int(np.sum(snap.bonds.typeid == rxnab_id))
            L = np.asarray(snap.configuration.box[:3], dtype=np.float64)
            p = np.asarray(snap.particles.position[center_idx], dtype=np.float64)
            img = np.asarray(snap.particles.image[center_idx], dtype=np.float64)
            pos[i] = (p + img * L).astype(np.float32)   # unwrapped
            if (i + 1) % 200 == 0 or i + 1 == nframes:
                el = time.time() - t_start
                print(f"    frame {i+1}/{nframes}  ({el:.0f}s)", flush=True)

    if not np.allclose(boxes, boxes[0]):
        print("    WARNING: box is not constant across frames", flush=True)

    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_file,
        steps=steps,
        n_dynamic=ndyn,
        pos_center=pos,
        box=box.astype(np.float32),
        center_idx=center_idx.astype(np.int32),
    )
    return nframes, n_center


def main():
    argv = sys.argv[1:]
    overwrite = "--overwrite" in argv
    wanted = [a for a in argv if not a.startswith("--")]

    spoints = discover_spoints()
    if wanted:
        spoints = [sp for sp in spoints if sp["folder"] in wanted]

    print("=" * 70)
    print("NC5 trajectory extraction (dynamic bonds + unwrapped centerNC)")
    print("=" * 70)
    print(f"SPoints: {len(spoints)}   cache: {CACHE_DIR}")

    for i, sp in enumerate(spoints, 1):
        out = cache_path(sp)
        print(f"\n[{i}/{len(spoints)}] {sp['folder']}")
        if out.exists() and not overwrite:
            print(f"    cache exists, skipping ({out.name})")
            continue
        if not sp["traj"].exists():
            print(f"    ERROR: missing {sp['traj']}")
            continue
        try:
            nframes, ncen = extract(sp["traj"], out)
            print(f"    OK  frames={nframes} centers={ncen} -> {out.name}")
        except Exception as e:
            print(f"    ERROR: {e}")


if __name__ == "__main__":
    main()
