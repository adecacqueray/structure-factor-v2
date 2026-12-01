"""
Backends of the Fourier sums F(n) = sum_j c_j exp(2i pi n.x_j), for points x (N, D) in
[0, 1)^D, real weights c (N,) and integer wave vectors n (M, D).

    backend       method                                   dimensions  accuracy
    "finufft"     type-1 non-uniform FFT, CPU               D <= 3      config.nufft.tolerance
    "cufinufft"   type-1 non-uniform FFT, GPU (+ cupy)      D <= 3      config.nufft.tolerance
    "keops"       direct sums, pykeops (GPU if available)   any         exact
    "torch"       direct sums, torch (cuda if available)    any         exact
    "numpy"       direct sums, numpy, chunked               any         exact
    "cupy"        direct sums, cupy, chunked                any         exact

The backend is config.compute.backend, "auto" by default: D <= 3 -> cufinufft if it works,
else finufft; D >= 4 -> the first of keops, torch, cupy that works, else numpy.
config.compute.device = "cpu" restricts "auto" to finufft / numpy. See `resolve_backend`, and
`nufft_backend` / `direct_backend` for the backend of each kind of sum.

The (cu)finufft calls here are limited to D <= 3; `nufftgen` extends them to any D
(3D slices), and `structure_factor` uses it for D <= config.wave_vectors.max_exhaustive_D.

Precision: the public functions resolve config.compute.precision ("auto": float32 points ->
float32, otherwise float64, see `resolve_precision`) and cast the points; below, the precision
is read from the dtype of the points. Points, weights and transforms are all computed in that
precision, and the Fourier sums are returned as complex64 / complex128 accordingly.
"""
from __future__ import annotations

import importlib
from functools import lru_cache

import numpy as np

from .config import get_config

BACKENDS = ("finufft", "cufinufft", "keops", "torch", "numpy", "cupy")
NUFFT_BACKENDS = ("finufft", "cufinufft")
NUFFT_MAX_DIM = 3
PRECISIONS = ("float32", "float64")         # plus "auto" (see resolve_precision)

_MODULES = {
    "finufft": ("finufft",),
    "cufinufft": ("cufinufft", "cupy"),
    "keops": ("pykeops.numpy",),
    "torch": ("torch",),
    "numpy": ("numpy",),
    "cupy": ("cupy",),
}
_PIP = {
    "finufft": "pip install finufft",
    "cufinufft": "pip install cufinufft cupy-cuda12x  (or structure-factor-v2[gpu12])",
    "keops": "pip install pykeops",
    "torch": "pip install torch",
    "numpy": "pip install numpy",
    "cupy": "pip install cupy-cuda12x",
}


# ── Loading and selection ─────────────────────────────────────────────────────

@lru_cache(maxsize=None)
def _try_load(backend: str):
    """(module, None) if the backend imports and works (tested once), else (None, error)."""
    try:
        mods = [importlib.import_module(m) for m in _MODULES[backend]]
        if backend in ("cufinufft", "cupy"):
            cp = mods[-1]
            if cp.cuda.runtime.getDeviceCount() < 1:
                raise RuntimeError("no CUDA device found")
        if backend == "keops":                 # pykeops often imports where it cannot compile
            x = np.random.rand(10, 3).astype(np.float32)
            LazyTensor = mods[0].LazyTensor
            ((LazyTensor(x[:, None, :]) - LazyTensor(x[None, :, :])) ** 2).sum(-1).sum_reduction(axis=1)
        return mods[0], None
    except Exception as exc:  # noqa: BLE001 (any failure means "unusable")
        return None, exc


def _load(backend: str):
    mod, err = _try_load(backend)
    if mod is None:
        raise ImportError(f"structure_factor_v2: backend {backend!r} is not available "
                          f"({err}). Install it with `{_PIP[backend]}`.") from None
    return mod


def is_available(backend: str) -> bool:
    return _try_load(backend)[0] is not None


def _gpu() -> bool:
    return get_config().compute.device.lower() in ("auto", "gpu", "cuda")


def _auto_nufft() -> str:
    return "cufinufft" if _gpu() and is_available("cufinufft") else "finufft"


def _auto_direct() -> str:
    if _gpu():
        for backend in ("keops", "torch", "cupy"):
            if is_available(backend):
                return backend
    return "numpy"


def resolve_backend(D: int) -> str:
    """The backend of config.compute.backend used in dimension D: checks a named one, picks
    one for "auto" (D <= 3: (cu)finufft, otherwise a direct-sum backend)."""
    backend = get_config().compute.backend
    if backend == "auto":
        return _auto_nufft() if D <= NUFFT_MAX_DIM else _auto_direct()
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}, expected 'auto' or one of {BACKENDS}")
    if backend in NUFFT_BACKENDS and D > NUFFT_MAX_DIM:
        raise ValueError(f"the {backend} backend only supports D <= {NUFFT_MAX_DIM} (got D={D})")
    _load(backend)
    return backend


def nufft_backend() -> str:
    """Backend of the NUFFTs: config.compute.backend if it is "finufft" or "cufinufft",
    otherwise the automatic one."""
    backend = get_config().compute.backend
    if backend in NUFFT_BACKENDS:
        _load(backend)
        return backend
    return _auto_nufft()


def direct_backend() -> str:
    """Backend of the direct sums: config.compute.backend if it is a direct-sum one,
    otherwise the automatic one."""
    backend = get_config().compute.backend
    if backend in BACKENDS and backend not in NUFFT_BACKENDS:
        _load(backend)
        return backend
    return _auto_direct()


def resolve_precision(precision="auto", points=None) -> str:
    """"float32" or "float64". Idempotent, so it can be called at every level.

    precision : "auto" | "float32" | "float64", or anything np.dtype understands as one of
                them (np.float32, "single", "double", ...).
    points    : array the "auto" precision is read from: float32 (or float16) points ->
                "float32", anything else (float64, ints, lists, None) -> "float64".
    """
    if isinstance(precision, str) and precision == "auto":
        dt = getattr(np.asarray(points), "dtype", None)
        return "float32" if dt in (np.float16, np.float32) else "float64"
    try:
        name = np.dtype(precision).name
    except TypeError:
        name = None
    if name not in PRECISIONS:
        raise ValueError(f"precision must be 'auto' or one of {PRECISIONS}, got {precision!r}")
    return name


def resolve_tolerance(tolerance, precision: str) -> float:
    """A tolerance setting (float or "auto": config.nufft.auto_tolerance) as a float."""
    if isinstance(tolerance, str):
        if tolerance != "auto":
            raise ValueError(f"NUFFT tolerance must be a positive float or 'auto', got {tolerance!r}")
        return float(get_config().nufft.auto_tolerance[precision])
    if not tolerance > 0:
        raise ValueError(f"NUFFT tolerance must be positive, got {tolerance!r}")
    return float(tolerance)


def _real(precision):
    return {"float32": np.float32, "float64": np.float64}[resolve_precision(precision)]


def _complex(precision):
    return {"float32": np.complex64, "float64": np.complex128}[resolve_precision(precision)]


# ── Fourier sums ──────────────────────────────────────────────────────────────

def direct_sums(pts, c, kint, backend: str | None = None) -> np.ndarray:
    """F on the wave vectors kint (M, D) by direct sums ("keops", "torch", "numpy" or "cupy";
    None: `direct_backend`). Computed in the precision of the points; returns (M,) complex64
    (float32) or complex128 (float64)."""
    if backend is None:
        backend = direct_backend()
    elif backend in NUFFT_BACKENDS or backend not in BACKENDS:
        raise ValueError(f"{backend!r} is not a direct-sum backend")
    else:
        _load(backend)
    precision = resolve_precision("auto", pts)
    real, cplx = _real(precision), _complex(precision)
    pts = np.ascontiguousarray(pts, dtype=real)
    c = np.ascontiguousarray(c, dtype=real)
    k2pi = np.ascontiguousarray(2.0 * np.pi * np.asarray(kint), dtype=real)
    if backend == "keops":
        LazyTensor = _load("keops").LazyTensor
        phase = (LazyTensor(pts[:, None, :]) * LazyTensor(k2pi[None, :, :])).sum(-1, keepdim=True)
        w = LazyTensor(c.reshape(-1, 1, 1))
        re = np.asarray((w * phase.cos()).sum(0)).ravel()
        im = np.asarray((w * phase.sin()).sum(0)).ravel()
        return _to_complex(re, im, cplx)

    if backend == "torch":
        torch = _load("torch")
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dt = getattr(torch, np.dtype(real).name)
        asx = lambda a: torch.as_tensor(a, dtype=dt, device=dev)   # noqa: E731
        to_np = lambda a: a.cpu().numpy()                          # noqa: E731
        cos, sin = torch.cos, torch.sin
    else:                                                           # "numpy" or "cupy"
        xp = _load(backend)
        asx = lambda a: xp.asarray(a, dtype=real)                  # noqa: E731
        to_np = xp.asnumpy if backend == "cupy" else np.asarray
        cos, sin = xp.cos, xp.sin

    kt, ct = asx(k2pi), asx(c)
    M = len(k2pi)
    re, im = asx(np.zeros(M)), asx(np.zeros(M))
    chunk = max(1, get_config().direct_sums.chunk_elems // max(M, 1))
    for s in range(0, len(pts), chunk):
        phase = asx(pts[s:s + chunk]) @ kt.T                        # (n, M)
        re += ct[s:s + chunk] @ cos(phase)
        im += ct[s:s + chunk] @ sin(phase)
    return _to_complex(to_np(re), to_np(im), cplx)


def _to_complex(re, im, dtype) -> np.ndarray:
    out = np.empty(len(re), dtype=dtype)
    out.real, out.imag = re, im
    return out
