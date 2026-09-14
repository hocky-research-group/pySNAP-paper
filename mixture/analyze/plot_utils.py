"""Shared helpers for analysis plotting scripts."""

import re
from pathlib import Path


def nc_label(nc: int) -> str:
    """Legend label for an NC count."""
    return f"{nc} NCs"


def parse_nc_list(nc_list_str, available=None):
    """
    Parse comma-separated nc values.

    Parameters
    ----------
    nc_list_str : str or None
        e.g. "0,400,800". If None, returns sorted available or [].
    available : iterable of int, optional
        Valid nc values; unknown entries raise ValueError.

    Returns
    -------
    list of int
    """
    if nc_list_str is None:
        return sorted(available) if available is not None else []

    requested = [int(x.strip()) for x in nc_list_str.split(",") if x.strip()]
    if available is None:
        return requested

    available_set = set(available)
    missing = [n for n in requested if n not in available_set]
    if missing:
        raise ValueError(f"nc values not found in data: {missing}")
    return requested


def parse_degree_filename(path):
    """Parse degree_nc{nc}_eps{epsilon}_eta{eta}.npz."""
    basename = Path(path).name
    m = re.match(r"degree_nc(\d+)_eps([\d.]+)_eta([\d.]+)\.npz", basename)
    if not m:
        return None
    return {"nc": int(m.group(1)), "epsilon": float(m.group(2)), "eta": float(m.group(3))}


def parse_multibond_filename(path):
    """Parse multibond_nc{nc}_eps{epsilon}_eta{eta}.npz."""
    basename = Path(path).name
    m = re.match(r"multibond_nc(\d+)_eps([\d.]+)_eta([\d.]+)\.npz", basename)
    if not m:
        return None
    return {"nc": int(m.group(1)), "epsilon": float(m.group(2)), "eta": float(m.group(3))}
