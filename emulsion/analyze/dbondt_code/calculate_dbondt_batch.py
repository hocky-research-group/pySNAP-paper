#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import re
import sys
import warnings
from dataclasses import dataclass
from typing import Iterable, Literal, Optional

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_NPATCH_DIR = os.path.join(_SCRIPT_DIR, "..", "npatch_code")
if _NPATCH_DIR not in sys.path:
    sys.path.insert(0, _NPATCH_DIR)

from dbondt_naming import (  # noqa: E402
    DEFAULT_STAGE,
    VALID_D,
    dbondt_output_filename,
    expected_particles_per_molecule,
    format_float_for_name,
    jobs_dir_for_d,
    output_dir_for_d,
)


@dataclass(frozen=True)
class JobParams:
    epsilon: float
    eta: float
    nc: int


@dataclass(frozen=True)
class SystemLayout:
    """Particle index layout: 100C200A block, then 100C200B block."""

    nc: int
    particles_per_molecule: int = 401

    @property
    def n_particles_a(self) -> int:
        return self.nc * self.particles_per_molecule

    @property
    def idx_b_start(self) -> int:
        return self.n_particles_a

    @property
    def n_particles_total(self) -> int:
        return 2 * self.n_particles_a

    @property
    def patches_per_molecule(self) -> int:
        return (self.particles_per_molecule - 1) // 2

    def species_block(self, particle_index: int) -> Literal["colloidA", "colloidB"]:
        if particle_index < 0:
            raise ValueError(f"invalid particle index {particle_index}")
        if particle_index < self.n_particles_a:
            return "colloidA"
        if particle_index < self.n_particles_total:
            return "colloidB"
        raise ValueError(
            f"particle index {particle_index} >= N={self.n_particles_total}"
        )


JOB_DIR_RE = re.compile(
    r"^epsilon_(?P<epsilon>[-+]?\d+(?:\.\d+)?)_eta_(?P<eta>[-+]?\d+(?:\.\d+)?)_nc_(?P<nc>\d+)$"
)

# New "colloid" layout produced by the shared_gpu_4 / pySNAP runs:
#   colloid_D{D}_N{N}/{stage}/trajdump.gsd
COLLOID_DIR_RE = re.compile(r"^colloid_D(?P<D>\d+)_N(?P<N>\d+)$")


def parse_job_dirname(dirname: str) -> Optional[JobParams]:
    m = JOB_DIR_RE.match(dirname)
    if not m:
        return None
    return JobParams(
        epsilon=float(m.group("epsilon")),
        eta=float(m.group("eta")),
        nc=int(m.group("nc")),
    )


def parse_colloid_dir(path: str) -> Optional[tuple[int, int]]:
    """Return (D, N) if any component of `path` is a colloid_D{D}_N{N} dir."""
    for part in reversed(os.path.normpath(path).split(os.sep)):
        m = COLLOID_DIR_RE.match(part)
        if m is not None:
            return int(m.group("D")), int(m.group("N"))
    return None


def derive_layout_from_gsd(gsd_path: str) -> tuple[int, int]:
    """Infer (nc, particles_per_molecule) from GSD frame 0.

    Each colloid (A or B) has exactly one centerC, so total centerC = 2*nc and
    particles_per_molecule = N_total / (2*nc). Layout-name/params.pkl not needed.
    """
    import gsd.hoomd  # type: ignore

    with gsd.hoomd.open(gsd_path, "r") as traj:
        if len(traj) == 0:
            raise ValueError(f"empty trajectory: {gsd_path}")
        frame = traj[0]
        names = _particle_type_names(frame)
        n_center = int(np.sum(names == "centerC"))
        n_total = int(frame.particles.N)
    if n_center == 0 or n_center % 2 != 0:
        raise ValueError(
            f"cannot derive nc: found {n_center} centerC particles in {gsd_path}"
        )
    nc = n_center // 2
    if n_total % (2 * nc) != 0:
        raise ValueError(
            f"N_total={n_total} not divisible by 2*nc={2 * nc} in {gsd_path}"
        )
    ppm = n_total // (2 * nc)
    return nc, ppm


def iter_job_dirs(
    jobs_dir: str,
    pattern: str,
    stage: str = DEFAULT_STAGE,
    gsd_name: str = "trajdump.gsd",
) -> Iterable[str]:
    # (1) jobs_dir itself is a single job (contains the trajectory)
    if os.path.isfile(os.path.join(jobs_dir, gsd_name)):
        yield jobs_dir
        return

    if not os.path.isdir(jobs_dir):
        return

    # (2) jobs_dir is a colloid_D*_N* dir -> its stage subdir is the job
    base = os.path.basename(os.path.normpath(jobs_dir))
    if COLLOID_DIR_RE.match(base):
        cand = os.path.join(jobs_dir, stage)
        if os.path.isfile(os.path.join(cand, gsd_name)):
            yield cand
        return

    entries = sorted(os.listdir(jobs_dir))

    # (3) jobs_dir contains colloid_D*_N* subdirs (new layout parent)
    colloid_subs = [
        n
        for n in entries
        if COLLOID_DIR_RE.match(n) and os.path.isdir(os.path.join(jobs_dir, n))
    ]
    if colloid_subs:
        for n in colloid_subs:
            cand = os.path.join(jobs_dir, n, stage)
            if os.path.isfile(os.path.join(cand, gsd_name)):
                yield cand
        return

    # (4) old layout: subdirs matching epsilon_*_eta_*_nc_*
    pat = "^" + re.escape(pattern).replace(r"\*", ".*") + "$"
    name_re = re.compile(pat)
    for name in entries:
        if not name_re.match(name):
            continue
        full = os.path.join(jobs_dir, name)
        if os.path.isdir(full):
            yield full


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _particle_type_names(frame) -> np.ndarray:
    types = list(getattr(frame.particles, "types", []) or [])
    tid = np.asarray(frame.particles.typeid, dtype=np.int64)
    return np.array([types[i] for i in tid], dtype=object)


def verify_frame0_layout(frame, layout: SystemLayout) -> None:
    """Raise ValueError if frame 0 does not match colloidA → colloidB index bands."""
    n = int(frame.particles.N)
    if n != layout.n_particles_total:
        raise ValueError(
            f"particle count mismatch: frame has N={n}, layout expects "
            f"{layout.n_particles_total} (nc={layout.nc}, …)"
        )

    names = _particle_type_names(frame)
    lo_a, hi_a = 0, layout.n_particles_a
    lo_b, hi_b = layout.idx_b_start, layout.n_particles_total
    n_patch = layout.patches_per_molecule

    band_a = names[lo_a:hi_a]
    n_center_a = int(np.sum(band_a == "centerC"))
    if n_center_a != layout.nc:
        raise ValueError(
            f"colloidA band: expected {layout.nc} centerC, found {n_center_a}"
        )
    if int(np.sum(band_a == "patchA")) != layout.nc * n_patch:
        raise ValueError(
            f"colloidA band: expected {layout.nc * n_patch} patchA, "
            f"found {int(np.sum(band_a == 'patchA'))}"
        )
    if int(np.sum(band_a == "patchB")) != 0:
        raise ValueError("colloidA band: patchB should not appear")

    band_b = names[lo_b:hi_b]
    n_center_b = int(np.sum(band_b == "centerC"))
    if n_center_b != layout.nc:
        raise ValueError(
            f"colloidB band: expected {layout.nc} centerC, found {n_center_b}"
        )
    if int(np.sum(band_b == "patchB")) != layout.nc * n_patch:
        raise ValueError(
            f"colloidB band: expected {layout.nc * n_patch} patchB, "
            f"found {int(np.sum(band_b == 'patchB'))}"
        )
    if int(np.sum(band_b == "patchA")) != 0:
        raise ValueError("colloidB band: patchA should not appear")


def _bond_type_id(frame, bond_name: str) -> Optional[int]:
    if not hasattr(frame, "bonds") or frame.bonds is None:
        return None
    names = list(getattr(frame.bonds, "types", []) or [])
    try:
        return names.index(bond_name)
    except ValueError:
        return None


def _count_rxnab_one_frame(frame, layout: SystemLayout) -> int:
    """Count RXNAB bonds (patchA on colloidA, patchB on colloidB)."""
    rxnab_id = _bond_type_id(frame, "RXNAB")
    if rxnab_id is None:
        return 0

    types = list(getattr(frame.particles, "types", []) or [])
    try:
        patch_a_id = types.index("patchA")
        patch_b_id = types.index("patchB")
    except ValueError as e:
        raise RuntimeError("frame must define patchA and patchB particle types") from e

    if not hasattr(frame, "bonds") or frame.bonds is None:
        return 0
    groups = np.asarray(frame.bonds.group, dtype=np.int64)
    btypeid = np.asarray(frame.bonds.typeid, dtype=np.int64)
    ptype = np.asarray(frame.particles.typeid, dtype=np.int64)
    if groups.size == 0:
        return 0

    n_total = 0
    for bi in np.where(btypeid == rxnab_id)[0]:
        i, j = int(groups[bi, 0]), int(groups[bi, 1])
        ti, tj = int(ptype[i]), int(ptype[j])
        if ti == patch_a_id and tj == patch_b_id:
            p_patch_a, p_patch_b = i, j
        elif tj == patch_a_id and ti == patch_b_id:
            p_patch_a, p_patch_b = j, i
        else:
            raise RuntimeError(
                f"RXNAB bond {bi} endpoints are not patchA–patchB (types {ti}, {tj})"
            )
        blk_a = layout.species_block(p_patch_a)
        blk_b = layout.species_block(p_patch_b)
        if blk_a != "colloidA":
            raise RuntimeError(
                f"RXNAB bond {bi}: patchA particle {p_patch_a} is in block {blk_a!r}, "
                "expected colloidA"
            )
        if blk_b != "colloidB":
            raise RuntimeError(
                f"RXNAB bond {bi}: patchB particle {p_patch_b} is in block {blk_b!r}, "
                "expected colloidB"
            )
        n_total += 1
    return n_total


def analyze_one_gsd(gsd_path: str, layout: SystemLayout) -> list[tuple[int, int]]:
    """Returns rows (timestep, num_RXNAB)."""
    try:
        import gsd.hoomd  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Missing dependency 'gsd'. Install with e.g. `pip install gsd`."
        ) from e

    if not os.path.exists(gsd_path):
        raise FileNotFoundError(gsd_path)

    rows: list[tuple[int, int]] = []
    with gsd.hoomd.open(gsd_path, "r") as traj:
        for fi, frame in enumerate(traj):
            if fi == 0:
                verify_frame0_layout(frame, layout)
            step = int(frame.configuration.step)
            n_rxnab = _count_rxnab_one_frame(frame, layout)
            rows.append((step, n_rxnab))
    return rows


def resolve_paths(
    d: int | None,
    jobs_dir: str | None,
    output_dir: str | None,
    stage: str,
) -> tuple[int | None, str, str]:
    if d is not None:
        if d not in VALID_D:
            raise SystemExit(
                f"Unsupported --D {d}; expected one of {sorted(VALID_D)}"
            )
        resolved_jobs = jobs_dir or jobs_dir_for_d(d, stage)
        resolved_output = output_dir or output_dir_for_d(d, stage)
        return d, os.path.abspath(resolved_jobs), os.path.abspath(resolved_output)

    if jobs_dir is None or output_dir is None:
        raise SystemExit(
            "Provide --D, or both --jobs-dir and --output-dir explicitly."
        )
    return None, os.path.abspath(jobs_dir), os.path.abspath(output_dir)


def write_dat(
    path: str,
    rows: list[tuple[int, int]],
    *,
    d: int | None = None,
    nc: int | None = None,
    epsilon: float | None = None,
    eta: float | None = None,
    particles_per_molecule: int | None = None,
) -> None:
    with open(path, "w") as f:
        if d is not None:
            meta_parts = [f"D={d}"]
            if nc is not None:
                meta_parts.append(f"nc={nc}")
            if epsilon is not None:
                meta_parts.append(f"epsilon={epsilon}")
            if eta is not None:
                meta_parts.append(f"eta={eta}")
            if particles_per_molecule is not None:
                meta_parts.append(f"particles_per_molecule={particles_per_molecule}")
            f.write(f"# {' '.join(meta_parts)}\n")
        f.write("# timestep num_RXNAB\n")
        for step, n_rxnab in rows:
            f.write(f"{step} {n_rxnab}\n")


def parse_eta_list(s: str) -> Optional[set[float]]:
    """Comma-separated eta values to include when walking a jobs parent dir, or 'all'/'*'."""
    s = s.strip().lower()
    if s in {"all", "*"}:
        return None
    out: set[float] = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        out.add(float(part))
    return out


def cmd_verify_layout(gsd_path: str, layout: SystemLayout) -> int:
    """Run verify_frame0_layout on frame 0; exit 0 on success."""
    try:
        import gsd.hoomd  # type: ignore
    except Exception as e:
        print(f"Need gsd: {e}", file=sys.stderr)
        return 1
    if not os.path.isfile(gsd_path):
        print(f"Not a file: {gsd_path}", file=sys.stderr)
        return 1
    with gsd.hoomd.open(gsd_path, "r") as traj:
        if len(traj) < 1:
            print("Empty trajectory", file=sys.stderr)
            return 1
        frame = traj[0]
        verify_frame0_layout(frame, layout)
    print(f"Layout OK for frame 0: {gsd_path}")
    print(
        f"  nc={layout.nc}, particles_per_molecule={layout.particles_per_molecule}, "
        f"N={layout.n_particles_total}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Batch dynamic-bond (RXNAB) counter for colloidmer: patchA–patchB vs time.\n"
            "Run from project root (recommended)."
        )
    )
    parser.add_argument(
        "--verify-layout",
        metavar="PATH",
        type=str,
        default=None,
        help="Only check frame 0 of PATH for colloidA/colloidB index bands, then exit.",
    )
    parser.add_argument(
        "--D",
        type=int,
        default=None,
        choices=sorted(VALID_D),
        help=(
            "Colloid diameter (50, 100, 150, 200). "
            "Sets default jobs-dir=./jobs{D}/{stage} and "
            "output-dir=./results/dbondt/dbondt_{D}/ (or .../dbondt_{D}/{stage}/)."
        ),
    )
    parser.add_argument(
        "--stage",
        type=str,
        default=DEFAULT_STAGE,
        help=(
            "Simulation stage subdirectory under jobs{D}/ "
            f"(default: {DEFAULT_STAGE}). "
            "Non-default stages write to ./results/dbondt/dbondt_{D}/{stage}/."
        ),
    )
    parser.add_argument(
        "--jobs-dir",
        type=str,
        default=None,
        help="Jobs directory (default: ./jobs{D}/{stage} when --D is set)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=(
            "Output directory for .dat files "
            "(default: ./results/dbondt/dbondt_{D}/ or .../dbondt_{D}/{stage}/)"
        ),
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="epsilon_*_eta_*_nc_*",
        help="Job subdirectory name pattern (default: epsilon_*_eta_*_nc_*)",
    )
    parser.add_argument(
        "--eta-list",
        type=str,
        default="all",
        help="Comma-separated eta values to include when jobs-dir is a parent, or 'all' (default: all)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output .dat files",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip trajectories that already have an output .dat file",
    )
    parser.add_argument(
        "--gsd-name",
        type=str,
        default="trajdump.gsd",
        help="Trajectory filename inside each job dir (default: trajdump.gsd)",
    )
    parser.add_argument(
        "--particles-per-molecule",
        type=int,
        default=None,
        help="Particles per colloid molecule (default: from --D, else required without --D)",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=15.0,
        help=(
            "Label only, for the new colloid_D*_N* layout (epsilon is not "
            "recoverable from params.pkl locally). Default: 15.0"
        ),
    )
    parser.add_argument(
        "--eta",
        type=float,
        default=0.08,
        help=(
            "Label only, for the new colloid_D*_N* layout (eta is not "
            "recoverable from params.pkl locally). Default: 0.08"
        ),
    )

    args = parser.parse_args()

    if args.verify_layout:
        parent = os.path.basename(os.path.dirname(os.path.abspath(args.verify_layout)))
        jp = parse_job_dirname(parent)
        if jp is None:
            raise SystemExit(
                f"Cannot parse nc from parent directory name: {parent!r} "
                "(expected epsilon_*_eta_*_nc_*)"
            )
        ppm = args.particles_per_molecule
        if ppm is None:
            if args.D is not None:
                ppm = expected_particles_per_molecule(args.D)
            else:
                raise SystemExit(
                    "Provide --particles-per-molecule or --D for --verify-layout."
                )
        layout = SystemLayout(
            nc=jp.nc,
            particles_per_molecule=ppm,
        )
        try:
            return cmd_verify_layout(args.verify_layout, layout)
        except ValueError as e:
            print(f"Layout check failed: {e}", file=sys.stderr)
            return 1

    if args.overwrite and args.skip_existing:
        raise SystemExit("Choose only one of --overwrite or --skip-existing.")
    if not args.overwrite and not args.skip_existing:
        args.skip_existing = True

    # Resolve jobs_dir (default from --D) and an optional output root.
    if args.D is not None:
        if args.D not in VALID_D:
            raise SystemExit(f"Unsupported --D {args.D}; expected one of {sorted(VALID_D)}")
        d_value = args.D
        jobs_dir = os.path.abspath(args.jobs_dir or jobs_dir_for_d(d_value, args.stage))
    else:
        d_value = None
        if not args.jobs_dir:
            raise SystemExit("Provide --D, or --jobs-dir (optionally with --output-dir).")
        jobs_dir = os.path.abspath(args.jobs_dir)
    output_root = os.path.abspath(args.output_dir) if args.output_dir else None

    eta_filter = parse_eta_list(args.eta_list)

    n_seen = 0
    n_ok = 0
    n_skipped = 0
    n_new_layout = 0
    failures: list[tuple[str, str]] = []

    for job_dir in iter_job_dirs(jobs_dir, args.pattern, args.stage, args.gsd_name):
        n_seen += 1
        gsd_path = os.path.join(job_dir, args.gsd_name)
        base = os.path.basename(os.path.normpath(job_dir))
        old = parse_job_dirname(base)
        dn = parse_colloid_dir(job_dir)

        try:
            if old is not None:
                # legacy layout: epsilon/eta/nc parsed from the job dir name
                nc, epsilon, eta = old.nc, old.epsilon, old.eta
                job_d = d_value
                ppm = args.particles_per_molecule
                if ppm is None:
                    if d_value is None:
                        raise ValueError(
                            "particles_per_molecule unknown; pass --D or --particles-per-molecule"
                        )
                    ppm = expected_particles_per_molecule(d_value)
                if output_root is not None:
                    out_dir = output_root
                elif d_value is not None:
                    out_dir = os.path.abspath(output_dir_for_d(d_value, args.stage))
                else:
                    raise ValueError("output dir unknown; pass --output-dir or --D")
            elif dn is not None:
                # new colloid_D{D}_N{N} layout: nc/ppm from GSD, D/N from dir name
                n_new_layout += 1
                job_d, job_n = dn
                nc, ppm_gsd = derive_layout_from_gsd(gsd_path)
                ppm = args.particles_per_molecule or ppm_gsd
                if ppm != 2 * job_n + 1:
                    warnings.warn(
                        f"{job_dir}: particles_per_molecule={ppm} != 2*N+1={2 * job_n + 1}",
                        stacklevel=1,
                    )
                epsilon, eta = args.epsilon, args.eta
                if output_root is not None:
                    out_dir = os.path.join(output_root, f"dbondt_{job_d}")
                else:
                    out_dir = os.path.abspath(output_dir_for_d(job_d, args.stage))
            else:
                failures.append(
                    (job_dir, "unrecognized layout (need epsilon_*_eta_*_nc_* or colloid_D*_N*)")
                )
                continue

            if eta_filter is not None and eta not in eta_filter:
                n_skipped += 1
                continue

            out_path = os.path.join(out_dir, dbondt_output_filename(nc, epsilon, eta))
            if os.path.exists(out_path) and args.skip_existing and not args.overwrite:
                n_skipped += 1
                continue

            ensure_dir(out_dir)
            layout = SystemLayout(nc=nc, particles_per_molecule=ppm)
            rows = analyze_one_gsd(gsd_path, layout)
            write_dat(
                out_path,
                rows,
                d=job_d,
                nc=nc,
                epsilon=epsilon,
                eta=eta,
                particles_per_molecule=ppm,
            )
            n_ok += 1
        except Exception as e:
            failures.append((job_dir, f"{type(e).__name__}: {e}"))

    print("=" * 70)
    print("Dynamic bond batch analysis (RXNAB: patchA–patchB)")
    print("=" * 70)
    print(f"D            : {d_value if d_value is not None else '(not set)'}")
    print(f"stage        : {args.stage}")
    print(f"jobs_dir     : {jobs_dir}")
    print(f"output       : {output_root if output_root else 'results/dbondt/dbondt_{D}/ (routed by D)'}")
    print(f"pattern      : {args.pattern}")
    print(f"eta_list     : {args.eta_list}")
    print(f"gsd_name     : {args.gsd_name}")
    if n_new_layout:
        print(
            f"new-layout   : {n_new_layout} colloid_D*_N* job(s); nc & ppm derived "
            f"from GSD; eps/eta labels = {args.epsilon}/{args.eta}"
        )
    print()
    print(f"job_dirs_seen: {n_seen}")
    print(f"successful   : {n_ok}")
    print(f"skipped      : {n_skipped}")
    print(f"failed       : {len(failures)}")
    if failures:
        print()
        print("Failures (first 20):")
        for job_dir, msg in failures[:20]:
            print(f"- {job_dir}: {msg}")
    print("=" * 70)

    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
