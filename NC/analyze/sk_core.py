"""
Static structure factor S(k) of a particle subset.

Reference implementation: ../../20NCligand/analyze/sk_code/sk_core.py, which
bins the density onto a voxel grid and FFTs it.  That is the right choice when
there are many particles, but it has two problems for NC5:

  * the grid's Nyquist wavenumber is pi/cell_size (3.14 for the default 1-sigma
    voxel), and the binning form factor suppresses S(k) as k approaches it, so
    the usable range stops well below the NC contact wavevector region;
  * deconvolving that form factor to recover the range amplifies shot noise
    near Nyquist, which manufactures a spurious rising "peak" at k ~ 3.

NC5 has only 2000 NC centers, so the exact sum

    S(k) = |sum_j exp(i k . r_j)|^2 / N

over commensurate reciprocal lattice vectors k = 2*pi*n/L is affordable and has
no binning artifact at all.  That is `sk_frame_direct`, used by default.
Because k . L = 2*pi*n, the sum is invariant under periodic wrapping, so
unwrapped coordinates can be passed straight in.

`sk_frame_fft` keeps the reference pipeline available for comparison, with the
shell average reduced by np.bincount on the integer n^2 (the original loops
`np.mean(s[k == k_val])` over every unique |k|, which is O(n_unique x n_vec)).
"""

from __future__ import annotations

import numpy as np
import scipy.fft as fft


# --------------------------------------------------------------------------
# exact direct sum
# --------------------------------------------------------------------------
def build_k_vectors(L, k_full=0.63, k_max=4.0, n_bins=100, n_per_bin=100, seed=0):
    """
    Reciprocal lattice vectors to evaluate.

    Every vector with |k| <= k_full (so the low-k region, where shells hold few
    vectors and the phase-separation signal lives, is exact and complete), plus
    a random sample of n_per_bin vectors from each of n_bins uniform |k| bins
    between k_full and k_max.

    Returns (kvec, kmag).
    """
    dk = 2.0 * np.pi / float(L)
    n_max = int(np.ceil(k_max / dk))
    rng = np.random.default_rng(seed)

    rng_axis = np.arange(-n_max, n_max + 1)
    n0, n1, n2 = np.meshgrid(rng_axis, rng_axis, rng_axis, indexing="ij")
    n = np.stack([n0.ravel(), n1.ravel(), n2.ravel()], axis=1)
    nsq = np.einsum("ij,ij->i", n, n)
    keep = (nsq > 0) & (nsq <= n_max ** 2)
    n, nsq = n[keep], nsq[keep]
    kmag = dk * np.sqrt(nsq)

    sel = kmag <= k_full
    chosen = [n[sel]]

    edges = np.linspace(k_full, k_max, n_bins + 1)
    which = np.digitize(kmag, edges) - 1
    for b in range(n_bins):
        idx = np.where((which == b) & (kmag > k_full))[0]
        if idx.size == 0:
            continue
        if idx.size > n_per_bin:
            idx = rng.choice(idx, n_per_bin, replace=False)
        chosen.append(n[idx])

    n_sel = np.concatenate(chosen, axis=0)
    kvec = dk * n_sel.astype(np.float64)
    return kvec, np.linalg.norm(kvec, axis=1)


def sk_frame_direct(positions, kvec, chunk=4000):
    """Exact S(k) for one frame at the given k vectors."""
    pos = np.asarray(positions, dtype=np.float64)[:, :3]
    N = pos.shape[0]
    out = np.empty(kvec.shape[0], dtype=np.float64)
    for a in range(0, kvec.shape[0], chunk):
        kr = kvec[a:a + chunk] @ pos.T
        c = np.cos(kr).sum(axis=1)
        s = np.sin(kr).sum(axis=1)
        out[a:a + chunk] = (c * c + s * s) / N
    return out


def shell_average(kmag, s, n_bins=140, k_max=None, log_bins=True, min_count=0):
    """
    Average S over |k| bins.  Returns (k_centre, S, counts, sem).

    `sem` is the standard error of the mean over the k VECTORS in the bin.  It
    is the dominant error at low k: the number of reciprocal lattice vectors in
    a shell grows as k^2, so the lowest shells hold only a handful (6, 12, 8,
    ... for n^2 = 1, 2, 3), and |rho_k|^2 for a disordered system is
    exponentially distributed with a 100% relative fluctuation per vector.  It
    does NOT include the frame-to-frame error, which at low k is also large and
    strongly correlated (the domain structure relaxes on tau_c, far longer than
    the sampling window), so treat it as a lower bound.

    `min_count` merges neighbouring bins upward until each holds at least that
    many vectors -- useful for taming the low-k end at the cost of resolution.
    """
    k_max = float(kmag.max()) if k_max is None else k_max
    m = kmag <= k_max
    km, sm = kmag[m], s[m]
    if log_bins:
        edges = np.geomspace(km.min() * 0.999, k_max * 1.001, n_bins + 1)
    else:
        edges = np.linspace(km.min() * 0.999, k_max * 1.001, n_bins + 1)
    which = np.clip(np.digitize(km, edges) - 1, 0, n_bins - 1)

    if min_count > 1:
        # merge sparse bins upward so no shell is built from a handful of vectors
        cnt0 = np.bincount(which, minlength=n_bins)
        remap = np.arange(n_bins)
        acc, target = 0, 0
        for b in range(n_bins):
            remap[b] = target
            acc += cnt0[b]
            if acc >= min_count:
                acc, target = 0, target + 1
        which = remap[which]
        n_bins = int(remap.max()) + 1

    cnt = np.bincount(which, minlength=n_bins).astype(float)
    ssum = np.bincount(which, weights=sm, minlength=n_bins)
    ssq = np.bincount(which, weights=sm ** 2, minlength=n_bins)
    ksum = np.bincount(which, weights=km, minlength=n_bins)
    ok = cnt > 0
    mean = ssum[ok] / cnt[ok]
    var = np.maximum(ssq[ok] / cnt[ok] - mean ** 2, 0.0)
    sem = np.sqrt(var / np.maximum(cnt[ok], 1))
    return ksum[ok] / cnt[ok], mean, cnt[ok], sem


# --------------------------------------------------------------------------
# reference FFT pipeline (kept for comparison)
# --------------------------------------------------------------------------
def sk_frame_fft(positions, box_length, cell_size=1.0):
    """Binned-density FFT S(k); returns (nsq, s_flat) with k = 2*pi*n/L."""
    box = np.asarray(box_length, dtype=float)[:3]
    num = np.ceil(box / cell_size).astype(int)
    cell = box / num
    pos = np.asarray(positions, dtype=float)[:, :3]
    pos = pos - box * np.floor(pos / box)

    idx = np.clip((pos / cell).astype(int), 0, num - 1)
    count = np.zeros(tuple(num), dtype=float)
    np.add.at(count, (idx[:, 0], idx[:, 1], idx[:, 2]), 1)
    s = np.abs(fft.fftn(count)) ** 2 / pos.shape[0]

    axes = [fft.fftfreq(int(m), d=1.0 / m).astype(np.int64) for m in num]
    n0, n1, n2 = np.meshgrid(*axes, indexing="ij")
    nsq = (n0 ** 2 + n1 ** 2 + n2 ** 2).ravel()
    s = s.ravel()
    keep = nsq > 0
    return nsq[keep], s[keep]


# --------------------------------------------------------------------------
# low-k characterisation
# --------------------------------------------------------------------------
def lorentzian_S0(k, s, n_shells=22):
    """
    Ornstein-Zernike fit S(k) = S(0)/(1 + (k xi)^2) over the n_shells smallest
    |k|, as in Eq. 5 of Kwon et al. (2022), linearised as
    1/S = 1/S(0) + (xi^2/S(0)) k^2.

    Returns (S0, xi), or (None, None) when the fitted intercept is <= 0.  That
    happens when S(k) rises FASTER than Lorentzian towards k = 0, i.e. the
    scattering comes from sharp domain interfaces rather than critical
    fluctuations -- in which case S(0) is not the right descriptor and the
    low-k power law is (see `low_k_slope`).
    """
    order = np.argsort(k)[:n_shells]
    kk, ss = k[order], s[order]
    good = np.isfinite(ss) & (ss > 0)
    if good.sum() < 3:
        return None, None
    a, b = np.polyfit(kk[good] ** 2, 1.0 / ss[good], 1)
    if b <= 0 or a <= 0:
        return None, None
    return float(1.0 / b), float(np.sqrt(a / b))


def low_k_slope(k, s, klo=0.06, khi=0.30):
    """Power-law exponent p of S ~ k^-p over [klo, khi]  (Porod: p = 4)."""
    m = (k >= klo) & (k <= khi) & (s > 0)
    if m.sum() < 3:
        return None
    return float(-np.polyfit(np.log(k[m]), np.log(s[m]), 1)[0])


def first_peak(k, s, kmin=0.6, kmax=2.6, half_width=0.35):
    """
    Position/height of the first S(k) maximum inside [kmin, kmax].

    The peak here is broad and low (S_peak ~ 1.5), so a plain argmax over
    log-spaced shells jitters by several bins -- near k = 1.4 the bin spacing is
    ~0.04, and the raw argmax scattered over 1.28-1.41 across runs, inventing a
    kon dependence that is not there.  A parabola fitted over +-half_width about
    the argmax is stable to ~0.005 and separates the two epsilon cleanly.
    """
    m = (k >= kmin) & (k <= kmax)
    if m.sum() < 3:
        return None, None
    kk, ss = k[m], s[m]
    j = int(np.argmax(ss))
    fit = np.abs(kk - kk[j]) <= half_width
    if fit.sum() >= 4:
        c = np.polyfit(kk[fit], ss[fit], 2)
        if c[0] < 0:
            kp = -c[1] / (2.0 * c[0])
            if kk[fit].min() < kp < kk[fit].max():
                return float(kp), float(np.polyval(c, kp))
    return float(kk[j]), float(ss[j])
