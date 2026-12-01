"""
Exhaustive Fourier sums F(n) = sum_j c_j exp(2i pi n.x_j) on cubes of Z^D, in any dimension,
with finufft / cufinufft. One n per pair {n, -n}.

Cube of stride s
    n = s m,  |m|_inf <= K.  Since exp(2i pi s m.x) = exp(2i pi m.(s x mod 1)),
        F(s m) = sum_j c_j exp(2i pi m.(s x_j mod 1)):
    the same NUFFT as for s = 1, on the points s x_j mod 1 (the s^D sub-cubes of side 1/s
    folded onto [0, 1)^D). Exact in floating point when s is a power of 2.

Multiscale (`multiscale_cube_sums`)
    level 0: every mode |n|_inf <= K; level l >= 1: the modes of 2^l Z^D with
    2^(l-1) K < |n|_inf <= 2^l K (stride 2^l, inner cube |m|_inf <= K // 2 dropped: it is
    already covered, at a finer resolution, by the previous levels). Every level costs the
    same as level 0.

D <= 3
    One type-1 NUFFT of the points on the centred cube of modes [-K, K]^D.

D >= 4: 3D slices
    Write m = (a, c), a in Z^3 (first three coordinates), c in Z^(D-3) (the others), and
    x_j = (u_j, v_j) accordingly. Then
        F(a, c) = sum_j [c_j exp(2i pi c.v_j)] exp(2i pi a.u_j),
    so for a fixed c the slice {(a, c) : |a|_inf <= K} is one 3D NUFFT of the 3D points u_j,
    with modulated weights, on the cube [-K, K]^3. Every slice has the same size: one NUFFT
    plan serves batches of slices (n_trans). c runs over one representative per pair
    {c, -c} plus c = 0: (2K + 1)^(D-3) / 2 slices.

    The slice weights are built from per-axis tables (`_CubeSetup`), without exponentials.

The cost is ~ (2K + 1)^(D-3) / 2 NUFFTs of N points per level (one for D <= 3).

Settings: backend `backend.nufft_backend` (config.compute), tolerance config.nufft.tolerance
(given explicitly to `cube_max_intensity`), batches config.nufft. The
precision is that of the points (float32 points -> float32, otherwise float64).
"""
from __future__ import annotations

import numpy as np

from .backend import _complex, _load, _real, nufft_backend, resolve_precision, resolve_tolerance
from .config import get_config
from .torus import half_cube, integer_grid

__all__ = ["cube_sums", "cube_max_intensity", "multiscale_cube_sums", "level_strides"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _grid(b: int, d: int) -> np.ndarray:
    """Wave vectors of a centred cube of b^d modes (b odd), in finufft's (modeord=0) order."""
    return integer_grid(np.arange(-(b // 2), b - (b // 2)), d).astype(np.int64)


def _slices(D: int, K: int) -> np.ndarray:
    """Slice offsets c in Z^(D-3): c = 0 first, then one per pair {c, -c}, |c|_inf <= K."""
    if D <= 3:
        return np.zeros((1, 0), dtype=np.int64)
    return np.concatenate([np.zeros((1, D - 3), dtype=np.int64), half_cube(K, D - 3)])


def _batch_size(N: int, b: int, d: int, n_tasks: int) -> int:
    c = get_config().nufft
    return max(1, min(c.max_batch, c.max_batch_weights // max(N, 1), c.max_batch_modes // b ** d,
                      n_tasks))


def level_strides(K: int, n_levels: int) -> list:
    """[(stride, K_in)] of the levels of `multiscale_cube_sums` (K_in = None: no hole)."""
    return [(1, None)] + [(2 ** l, int(K) // 2) for l in range(1, n_levels)]


class _BatchedNufft:
    """Type-1 NUFFTs of fixed points u (N, d) in [0, 1)^d, for batches of weight vectors.

    __call__(w (B, N) complex xp array, b) -> (B, b^d) numpy array of dtype self.dtype
    (complex64 / complex128), modes of the centred cube of side b in finufft's modeord=0
    order (as `_grid(b, d)`).
    """

    def __init__(self, u, backend, precision, tol):
        self.lib = _load(backend)
        if backend == "cufinufft":
            import cupy
            self.xp, self.to_np = cupy, cupy.asnumpy
        else:
            self.xp, self.to_np = np, np.asarray
        self.N, self.d = u.shape
        self.real, self.dtype, self.tol = _real(precision), _complex(precision), tol
        chunk = get_config().nufft.points_per_call
        self.chunks = [(s, min(s + chunk, self.N)) for s in range(0, self.N, chunk)]
        self.u = [[self.xp.asarray(np.ascontiguousarray(2.0 * np.pi * u[s:e, a], dtype=self.real))
                   for a in range(self.d)] for s, e in self.chunks]
        self.plans = {}

    def _plans(self, b, B):
        if (b, B) not in self.plans:
            plans = []
            for x in self.u:
                plan = self.lib.Plan(1, (b,) * self.d, n_trans=B, eps=self.tol, isign=1,
                                     dtype=self.dtype)
                plan.setpts(*x)
                plans.append(plan)
            self.plans[(b, B)] = plans
        return self.plans[(b, B)]

    def __call__(self, w, b):
        B = w.shape[0]
        out = None
        for plan, (s, e) in zip(self._plans(b, B), self.chunks):
            f = plan.execute(self.xp.ascontiguousarray(w[:, s:e]))
            out = f if out is None else out + f
        return self.to_np(out).reshape(B, -1)


class _CubeSetup:
    """Checks and shared state of `cube_sums` / `cube_max_intensity` (stride s, half-side K).

    The weights of slice c, c_j exp(2i pi c.v_j), are products of rows of per-axis tables
    E_a[m + K, j] = exp(2i pi m v_ja), m in [-K, K]: (D - 3) complex products per point and
    slice, no complex exponential.
    """

    def __init__(self, points, K, weights, stride, tolerance):
        pts = np.asarray(points).reshape(-1, np.asarray(points).shape[-1])
        precision = resolve_precision("auto", pts)
        N, D = pts.shape
        d = min(D, 3)
        if K < 1 or stride < 1:
            raise ValueError(f"K and stride must be positive integers, got K={K}, stride={stride}")
        real, cplx = _real(precision), _complex(precision)
        pts = pts.astype(real, copy=False)
        backend = nufft_backend()
        tol = resolve_tolerance(tolerance, precision)
        if weights is None:
            c = np.ones(N, dtype=real)
        else:
            c = np.asarray(weights).reshape(N)
            if np.iscomplexobj(c) and D > 3:
                raise ValueError("complex weights are only supported for D <= 3")
            c = c.astype(cplx if np.iscomplexobj(c) else real, copy=False)
        if stride > 1:                                   # fold the s^D sub-cubes onto [0, 1)^D
            pts = np.mod(pts * real(stride), real(1))    # exact for a power of 2, in any precision

        self.N, self.D, self.d, self.b = N, D, d, 2 * K + 1
        self.C = _slices(D, K)
        self.grid = _grid(self.b, d)
        self.head = self.grid[np.arange(len(self.grid)), np.argmax(self.grid != 0, axis=1)] > 0
        self.engine = _BatchedNufft(pts[:, :d], backend, precision, tol)
        xp = self.engine.xp
        self.c = xp.asarray(c)
        m = np.arange(-K, K + 1, dtype=np.float64)
        self.tables = []
        for a in range(d, D):
            phase = np.outer(m, pts[:, a].astype(np.float64))
            phase -= np.floor(phase)                     # only needed mod 1
            self.tables.append(xp.asarray(np.exp(2j * np.pi * phase).astype(cplx)))
        self.C_idx = [xp.asarray(self.C[:, a] + K) for a in range(D - d)]
        self.B = _batch_size(N, self.b, d, len(self.C))

    def batches(self):
        """Yield (first slice index s, (n_slices, b^d) numpy array of F) per batch of slices."""
        xp, B, T = self.engine.xp, self.B, len(self.C)
        for s in range(0, T, B):
            e = min(s + B, T)
            w = xp.zeros((B, self.N), dtype=self.engine.dtype)   # padded to B: one plan
            if self.tables:
                acc = self.tables[0][self.C_idx[0][s:e]] * self.c[None, :]
                for E, idx in zip(self.tables[1:], self.C_idx[1:]):
                    acc *= E[idx[s:e]]
                w[:e - s] = acc
            else:
                w[0] = self.c
            yield s, self.engine(w, self.b)[:e - s]


# ── Public API ────────────────────────────────────────────────────────────────

def cube_sums(
    points: np.ndarray,
    K: int,
    weights: np.ndarray | None = None,
    stride: int = 1,
    K_in: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    F(n) = sum_j c_j exp(2i pi n.x_j) on every wave vector n = stride * m, 0 < |m|_inf <= K
    (and |m|_inf > K_in if given), exactly (up to the NUFFT tolerance).

    Parameters
    ----------
    points          : (N, D) array in [0, 1)^D, any D.
    K               : half-side of the cube of m, integer.
    weights         : (N,) real weights c_j, default 1 (complex weights: D <= 3 only).
    stride          : n = stride * m (a power of 2 keeps the folding s x mod 1 exact).
    K_in            : drop the inner cube |m|_inf <= K_in (None: keep everything).

    Returns
    -------
    kint : (M, D) int64, one wave vector per pair {n, -n}, first non-zero coordinate
           positive (unordered; uses F(-n) = conj(F(n)), so complex weights need D <= 3).
    F    : (M,) complex64 (float32) or complex128 (float64).
    """
    K, stride = int(K), int(stride)
    K_in = -1 if K_in is None else int(K_in)
    if 1 <= K <= K_in and stride >= 1:                   # everything is in the hole
        D = np.asarray(points).shape[-1]
        return (np.zeros((0, D), dtype=np.int64),
                np.zeros(0, dtype=_complex(resolve_precision("auto", points))))
    st = _CubeSetup(points, K, weights, stride, get_config().nufft.tolerance)
    D = st.D

    grid_inf = np.abs(st.grid).max(axis=1)
    c_inf = np.abs(st.C).max(axis=1) if D > st.d else np.zeros(len(st.C), dtype=np.int64)
    keep = np.where((c_inf == 0)[:, None], st.head[None, :], True)       # (slices, b^d)
    keep &= np.where((c_inf <= K_in)[:, None], (grid_inf > K_in)[None, :], True)  # hole

    Fs = [Fb[keep[s:s + len(Fb)]] for s, Fb in st.batches()]
    F = np.concatenate(Fs) if Fs else np.zeros(0, dtype=st.engine.dtype)
    ti, gi = np.nonzero(keep)                            # same (slice, mode) order as F
    k = np.concatenate([st.grid[gi], st.C[ti]], axis=1)
    flip = k[np.arange(len(k)), np.argmax(k != 0, axis=1)] < 0   # first non-zero coordinate > 0
    k[flip] *= -1
    F[flip] = np.conj(F[flip])                           # never happens for D <= 3
    return stride * k, F


def cube_max_intensity(
    points: np.ndarray,
    K: int,
    threshold: float,
    tolerance: float,
    weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """
    Streaming version of `cube_sums` (stride 1, no hole) for certification: the modes are
    never stored, only the maximum of |F(n)|^2 / N over 0 < |n|_inf <= K and the wave
    vectors where it reaches `threshold` (NUFFT estimate, up to `tolerance`).

    Returns
    -------
    S_max : float, max over the cube of |F(n)|^2 / N.
    kint  : (M, D) int64, the n (one per pair {n, -n}, first non-zero coordinate positive)
            with |F(n)|^2 / N >= threshold.
    """
    st = _CubeSetup(points, int(K), weights, 1, tolerance)
    s_max, hits = 0.0, []
    for s, Fb in st.batches():
        S = np.abs(Fb) ** 2 / st.N
        if s == 0:
            S[0, ~st.head] = 0.0                         # slice c = 0: one m per {m, -m}, no 0
        s_max = max(s_max, float(S.max()))
        ti, gi = np.nonzero(S >= threshold)
        if len(ti):
            hits.append(np.concatenate([st.grid[gi], st.C[s + ti]], axis=1))
    if not hits:
        return s_max, np.zeros((0, st.D), dtype=np.int64)
    k = np.concatenate(hits)
    flip = k[np.arange(len(k)), np.argmax(k != 0, axis=1)] < 0
    k[flip] *= -1
    return s_max, k


def multiscale_cube_sums(
    points: np.ndarray,
    K: int,
    n_levels: int = 1,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Level 0: every mode 0 < |n|_inf <= K. Level l = 1 .. n_levels - 1: the modes of 2^l Z^D
    with 2^(l-1) K < |n|_inf <= 2^l K. No mode is computed twice. Same parameters and
    returns as `cube_sums`.
    """
    ks, Fs = [], []
    for stride, K_in in level_strides(K, n_levels):
        k, F = cube_sums(points, K, weights, stride, K_in)
        ks.append(k)
        Fs.append(F)
    return np.concatenate(ks), np.concatenate(Fs)
