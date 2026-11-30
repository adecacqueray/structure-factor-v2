"""
Structure factor estimation.

The structure factor is estimated from the scattering intensity.
Two modes, selected by ``trust_boundary``
-----------------------------------------
trust_boundary=True (default, reference)
    The boundary of [0, 1)^D is trusted: plain scattering intensity
    S(n) = |sum_j exp(2i pi n.x_j)|^2 / N on the integer wave vectors of [0, 1)^D.
    Exact for point sets that "self compensate" for boundary effects,
    e.g. because they were sampled with a periodic procedure on the unit torus.

trust_boundary=False
    The boundary is not trusted, e.g. because the point set is not periodic
    (which biases the estimate at low k).
    A compensation based on tapering is then applied:

    1. Tapering: weight each point by a separable Kaiser-Bessel taper h on [0, 1]^D
       (it vanishes smoothly at the boundary). See
       https://numpy.org/doc/2.5/reference/generated/numpy.kaiser.html
    2. Debiasing with the taper-weighted intensity rho_h = sum_j h(x_j) / int h:
       S(n) = |sum_j h(x_j) e^{2i pi n.x_j} - rho_h H(n)|^2 / N,
       H the (analytic) Fourier transform of h. rho_h (rather than rho = N) cancels the
       Dirac at k = 0 exactly, so that the estimate holds down to |n| = 1.

Settings (precision, backend, NUFFT tolerance, Kaiser beta, wave vectors...): see `config`.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from .backend import (
    NUFFT_BACKENDS,
    _real,
    direct_sums,
    resolve_backend,
    resolve_precision,
)
from .config import config
from .nufftgen import cube_max_intensity, level_strides, multiscale_cube_sums
from .torus import cube_wave_vectors, orbit_wave_vectors

__all__ = ["structure_factor", "structure_factor_and_average", "certify_no_bragg", "auto_beta", "n_levels"]


# ── Kaiser-Bessel taper on [0, 1] ─────────────────────────────────────────────

def _kaiser_norm(beta: float) -> float:
    """sqrt(int_0^1 I0(beta sqrt(1 - (2x - 1)^2))^2 dx), by Gauss-Legendre quadrature."""
    u, w = np.polynomial.legendre.leggauss(400)          # u in [-1, 1], x = (u + 1) / 2
    return float(np.sqrt(0.5 * np.sum(w * np.i0(beta * np.sqrt(1.0 - u ** 2)) ** 2)))


def _kaiser_weights(pts: np.ndarray, beta: float) -> np.ndarray:
    """Separable taper h(x_j) (normalised: int_[0,1]^D h^2 = 1), shape (N,)."""
    u = 2.0 * np.clip(pts, 0.0, 1.0) - 1.0
    w = np.i0(beta * np.sqrt(1.0 - u ** 2)) / _kaiser_norm(beta)
    return np.prod(w, axis=1)


def _kaiser_ft(kint: np.ndarray, beta: float) -> np.ndarray:
    """H(n) = int_[0,1]^D h(x) exp(2i pi n.x) dx, analytic, shape (M,).

    Uses int_{-1}^{1} I0(beta sqrt(1-u^2)) e^{i w u} du = 2 sinh(sqrt(beta^2 - w^2)) / sqrt(beta^2 - w^2).
    """
    norm = _kaiser_norm(beta)
    H = np.ones(len(kint), dtype=complex)
    for d in range(kint.shape[1]):
        n = kint[:, d].astype(float)
        r = np.sqrt((beta ** 2 - (np.pi * n) ** 2).astype(complex))
        safe = np.abs(r) > 1e-12
        g = np.ones_like(r)                                   # limit sinh(r)/r -> 1
        g[safe] = np.sinh(r[safe]) / r[safe]
        H *= np.real(g) * np.cos(np.pi * n) / norm           # (-1)^n from the shift x -> u
    return H


def _taper_intensity(weights: np.ndarray, beta: float, D: int) -> float:
    """Taper-weighted intensity rho_h = sum_j h(x_j) / int_[0,1]^D h (in float64).

    Makes the debiased sum vanish exactly at n = 0, which removes the leakage of the
    Dirac at k = 0 into the main lobe of the taper (|n| < beta / pi). The plain count
    rho = N is off by the number fluctuation of the window, and an error of a single
    point already gives S ~ H(n)^2 / N there."""
    H0 = _kaiser_ft(np.zeros((1, D), dtype=int), beta)[0].real
    return float(np.sum(weights, dtype=np.float64) / H0)


def auto_beta(n_points: int, D: int) -> float:
    """Kaiser parameter used when config.taper.beta is None.

    The spectral window of the taper spans ~beta/pi modes, while the window only holds
    n_axis = N^(1/D) modes per axis up to the inter-particle scale.
    We take beta = min(config.taper.max_beta = 15, pi * n_axis / 4): leakage ~1e-13 whenever there are enough
    points (typically D <= 3), otherwise the main lobe is capped at a quarter of the
    useful range and the leakage floor rises to ~exp(-2 beta) (curse of dimension:
    certifying a low bulk S(k) in high D requires a huge number of points).
    """
    n_axis = n_points ** (1.0 / D)
    return float(min(config.taper.max_beta, np.pi * n_axis / 4.0))


# ── Wave vectors and backends ─────────────────────────────────────────────────

def n_levels() -> int:
    """Number of cube levels (stride 1, 2, 4, ...) needed to reach config.wave_vectors.k_max
    (in units of N^(1/D))."""
    k_max = config.wave_vectors.k_max
    return 1 + max(0, math.ceil(math.log2(k_max) - 1e-12))


def _gaussian_filter1d(x, sigma, truncate=4.0):
    """Gaussian smoothing of a 1D array using a truncated kernel."""
    radius = int(np.ceil(truncate * sigma))
    if radius == 0:
        return x.copy()
    kernel_x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (kernel_x / sigma) ** 2)
    kernel /= kernel.sum()
    xp = np.pad(x, radius, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(xp, 2 * radius + 1)
    return windows @ kernel


# ── Public API ────────────────────────────────────────────────────────────────

def structure_factor(points: np.ndarray, trust_boundary: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate S(k) via scattering intensity.

    Parameters
    ----------
    points         : (N, D) array of point coordinates in [0, 1)^D.
    trust_boundary : True (default): plain estimate on the whole cube.
                     False: Kaiser taper (see the module docstring). Every wave vector
                     |n| >= 1 is returned.

    Settings
    --------
    config.compute      precision ("auto": float32 iff the points are; sets the dtype of S;
                        float64 resolves S below ~1e-6), backend, device
    config.nufft        tolerance ("auto": 1e-6 in float32, 1e-12 in float64; ignored by the
                        exact direct sums)
    config.taper        beta (trust_boundary=False; None: auto_beta(N, D))
    config.wave_vectors k_max, and the budget n_max for D > max_exhaustive_D = 6

    Returns
    -------
    kint : (M, D) int array of wave vectors of the analysed window (k = 2 pi kint),
           one per pair {n, -n} (S(-n) = S(n)), sorted by norm.
    S    : (M,) float32 or float64 array (the precision).

    Note
    ----
    Points must lie in the unit hypercube [0, 1)^D. This is not checked.
    """
    cc = config.compute
    pts = np.asarray(points)
    precision = resolve_precision(cc.precision, pts)   # "auto": read from the input dtype
    real = _real(precision)
    pts = pts.reshape(-1, pts.shape[-1]).astype(real, copy=False)
    N, D = pts.shape
    if (cc.float64_warning and precision == "float64"
            and ((D >= 4 and N > 10_000) or (D == 3 and N > 100_000))):
        warnings.warn("structure_factor: float64 precision may be slow, consider float32. Silence "
                      "with config.compute.float64_warning = False.",
                      RuntimeWarning, stacklevel=2)
    taper = not trust_boundary
    if taper:
        beta = config.taper.beta
        if beta is None:
            beta = auto_beta(N, D)
        weights = _kaiser_weights(pts, beta).astype(real)
    else:
        weights = np.ones(N, dtype=real)

    kunit = float(N ** (1.0 / D))
    kmax = config.wave_vectors.k_max * kunit

    if D <= config.wave_vectors.max_exhaustive_D:   # cubes: all modes, then stride 2, 4, ...
        K = max(1, int(math.floor(kunit * (1.0 + 1e-12))))
        L = n_levels()
        if resolve_backend(min(D, 3)) in NUFFT_BACKENDS:   # "auto" -> (cu)finufft
            kint, F = multiscale_cube_sums(pts, K, L, weights)
        else:                                      # direct-sum backend asked for: same modes
            kint = np.concatenate([cube_wave_vectors(K, D, s, K_in)
                                   for s, K_in in level_strides(K, L)])
            F = direct_sums(pts, weights, kint)
    else:                                          # same number of vectors per orbit |n| = cst
        resolve_backend(D)                         # checks the backend asked for
        kint = orbit_wave_vectors(int(math.floor(kmax ** 2 * (1.0 + 1e-12))), D)
        F = direct_sums(pts, weights, kint)

    if taper:                                      # O(M) post-processing in float64,
        rho_h = _taper_intensity(weights, beta, D)  # returned in the working precision
        F = F - rho_h * _kaiser_ft(kint, beta)
    S = (np.abs(F.astype(np.complex128)) ** 2 / N).astype(real)

    keep = ~np.all(kint == 0, axis=1)
    kint, S = kint[keep], S[keep]
    order = np.argsort((kint ** 2).sum(axis=1), kind="stable")
    return kint[order], S[order]


def certify_no_bragg(points: np.ndarray) -> tuple[bool, float, np.ndarray, np.ndarray]:
    """
    Certify that S(n) < config.bragg.threshold on every integer wave vector
    0 < |n|_inf <= K, K = floor(N^(1/D)) (plain scattering intensity, as with
    trust_boundary=True).

    Two passes, with fixed settings (they are part of the method, not options):
    1. screening of the whole cube by NUFFTs in float32, tolerance 1e-2;
    2. the modes whose estimate reaches threshold / 2 (the screening error stays far below
       it) are recomputed exactly: direct sums, numpy, float64, original coordinates.
       There are very few of them, no accelerator is needed.

    Returns
    -------
    certified : bool, True if no exact S(n) >= threshold.
    S_max     : float, max of the NUFFT estimate of S over the window.
    kint      : (M, D) int, the recomputed wave vectors.
    S         : (M,) float64, their exact S.
    """
    threshold = float(config.bragg.threshold)
    pts = np.asarray(points)
    pts = pts.reshape(-1, pts.shape[-1])
    N, D = pts.shape
    K = max(1, int(math.floor(N ** (1.0 / D) * (1.0 + 1e-12))))
    S_max, kint = cube_max_intensity(pts.astype(np.float32), K, 0.5 * threshold, tolerance=1e-2)
    if len(kint) == 0:
        return True, S_max, kint, np.zeros(0)
    F = direct_sums(pts.astype(np.float64), np.ones(N), kint, "numpy")
    S = np.abs(F) ** 2 / N
    return not bool((S >= threshold).any()), S_max, kint, S


def structure_factor_and_average(points, trust_boundary: bool = True):
    """
    Structure factor of a point set, raw and radially averaged, ready to plot.
    See `structure_factor`.

    Returns
    -------
    kraw, Sraw     : (M,) normalised |k| (k = 1 <-> |n| = N^(1/D)) and S of every mode.
    kgroup, Sgroup : radial bins and smoothed radial average.
    bigS, braggS   : (M,) bool, S >= threshold * local average / S >= threshold.
    """
    pts = np.asarray(points).reshape(-1, np.asarray(points).shape[-1])
    N, D = pts.shape
    kint, Sraw = structure_factor(pts, trust_boundary=trust_boundary)
    kunit = N ** (1.0 / D)
    k2_ = (kint ** 2).sum(axis=1)

    bins = config.average.radial_bins
    if D in bins:
        groupbin, groupstart = bins[D]
        mask = k2_ >= groupstart
        k2_[mask] = groupbin * (k2_[mask] // groupbin)

    kraw = np.sqrt(k2_) / kunit
    k2group_, inverse = np.unique(k2_, return_inverse=True)
    counts = np.bincount(inverse)
    Sgroup = (np.bincount(inverse, weights=Sraw) / counts)
    kgroup = np.sqrt(k2group_) / kunit
    if len(kgroup) < 2:                            # too few modes to smooth (tapered, few points)
        no_peak = np.zeros(len(Sraw), dtype=bool)
        return kraw, Sraw, kgroup, Sgroup, no_peak, no_peak

    logk = np.log(kgroup)
    logk_u = np.linspace(logk[0], logk[-1], 1000)
    S_u = np.interp(logk_u, logk, Sgroup)
    sigma_pixels = (logk[-1] - logk[0]) * config.average.smoothing / (logk_u[1] - logk_u[0])
    Sgroup = np.interp(logk, logk_u, _gaussian_filter1d(S_u, sigma_pixels, truncate=4.0))

    Sgroup_interp = np.exp(np.interp(np.log(kraw), np.log(kgroup), np.log(Sgroup)))
    threshold = config.bragg.threshold
    bigS = Sraw >= threshold * Sgroup_interp
    braggS = Sraw >= threshold
    return kraw, Sraw, kgroup, Sgroup, bigS, braggS
