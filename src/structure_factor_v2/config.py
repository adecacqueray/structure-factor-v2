"""
Every setting of the package, in one place. The public functions only take their essential
arguments; everything else is read from `config` at call time and can be changed globally:

>>> import structure_factor_v2 as sf
>>> sf.config.taper.beta = 5                 # Kaiser parameter (None: automatic)
>>> sf.config.nufft.tolerance = 1e-8         # (cu)finufft tolerance ("auto": from the precision)
>>> sf.config.compute.precision = "float64"  # instead of reading it from the points
>>> sf.config.reset()                        # back to the defaults

Every public function also takes `cfg=None`: a Config used instead of the global one for that
call only (and for everything it calls), without touching `config`:

>>> cfg = sf.config.copy()                   # the current global settings, as a new Config
>>> cfg.nufft.tolerance = 1e-10
>>> kint, S = sf.structure_factor(points, cfg=cfg)

Internally, the settings are always read through `get_config()`, which returns that `cfg`
while such a call runs, and `config` otherwise. The override lives in a context variable:
it does not leak to other threads or asyncio tasks, and is undone even if the call raises.

A misspelled setting raises an AttributeError instead of being silently ignored.

    compute       precision, backend, device of the Fourier sums (every module reads them here)
    nufft         (cu)finufft tolerance and memory chunks
    direct_sums   memory chunks of the direct-sum backends
    wave_vectors  which wave vectors are evaluated
    taper         Kaiser taper (trust_boundary=False)
    bragg         Bragg peak threshold and certification
    average       radial average of S(k)
    plot          plot and plot_structure_factor
    lattice       korobov_lattice, jittered_lattice, curled_lattice
    curl_noise    curled_lattice
"""
from __future__ import annotations

import copy
import functools
import inspect
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields

__all__ = ["config", "Config", "get_config", "using_config"]


class _Section:
    """Dataclass mixin: assigning an unknown setting raises instead of creating it."""

    def __setattr__(self, name, value):
        if name not in {f.name for f in fields(self)}:
            raise AttributeError(f"{type(self).__name__} has no setting {name!r}; "
                                 f"available: {[f.name for f in fields(self)]}")
        object.__setattr__(self, name, value)


@dataclass
class ComputeConfig(_Section):
    precision: str = "auto"         # "auto" (float32 iff the points are) | "float32" | "float64".
                                    # float64 resolves S below ~1e-6 (stealthy patterns), slower.
    backend: str = "auto"           # "auto" | "finufft" | "cufinufft" | "keops" | "torch" | "numpy"
                                    # | "cupy", see `backend`
    device: str = "auto"            # "auto" | "cpu" | "gpu", for backend="auto"
    float64_warning: bool = True    # warn when float64 is likely to be slow


@dataclass
class NufftConfig(_Section):
    tolerance: float | str = "auto"  # relative tolerance of (cu)finufft, or "auto":
    auto_tolerance: dict = field(default_factory=lambda: {"float32": 1e-6, "float64": 1e-12})
    points_per_call: int = 400_000   # points per 3D NUFFT call
    max_batch_modes: int = 2 ** 23   # modes per batch of transforms (a single one may exceed it)
    max_batch_weights: int = 2 ** 24  # entries of the (n_trans, N) weight array of a batch
    max_batch: int = 64              # transforms per batch


@dataclass
class DirectSumConfig(_Section):
    chunk_elems: int = 8_000_000     # (points x wave vectors) per chunk


@dataclass
class WaveVectorConfig(_Section):
    k_max: float = 2.0               # in units of N^(1/D): cubes up to |n|_inf <= 2^ceil(log2 k_max) K
    max_exhaustive_D: int = 6        # D <= this: every mode of the cubes; above: orbits
    n_max: int = 30_000              # D > max_exhaustive_D: budget of wave vectors, shared
                                     # equally between the orbits |n| = cst
    orbit_seed: int = 0              # D > max_exhaustive_D: seed of the sampling of the orbits


@dataclass
class TaperConfig(_Section):
    beta: float | None = None        # Kaiser parameter; larger: less leakage (~exp(-2 beta)),
                                     # coarser resolution (~beta / pi modes). None: automatic,
                                     # min(max_beta, pi N^(1/D) / 4)
    max_beta: float = 15.0           # leakage ~exp(-2 * 15) ~ 1e-13


@dataclass
class BraggConfig(_Section):
    threshold: float = 100.0         # S(n) >= threshold: Bragg peak
    full_warning: bool = True        # warn when detect_peaks="full" is likely to be slow


@dataclass
class AverageConfig(_Section):
    radial_bins: dict = field(default_factory=lambda: {1: (10, 50), 2: (5, 25), 3: (2, 6)})
                                     # D: (width, start) of the bins in |n|^2
    smoothing: float = 0.01          # gaussian smoothing width, fraction of the log-k range


@dataclass
class PlotConfig(_Section):
    max_display: int = 100_000       # plot_structure_factor: max raw S(k) drawn (peaks always drawn)
    k_right: float = 2.0             # plot_structure_factor: right end of the k axis
    figsize: tuple = (8, 8)          # plot: size of a new figure


@dataclass
class LatticeConfig(_Section):
    max_candidates: int | None = 100  # Korobov generators tried (None: all of them)


@dataclass
class CurlNoiseConfig(_Section):
    """curled_lattice (see `lattices` for how the defaults were tuned)."""
    dt_base: float = 0.45            # flow length dt = dt_base + dt_per_dim * D: RMS displacement,
    dt_per_dim: float = 0.15         # in lattice spacings. Smaller keeps Bragg peaks (below
                                     # ~0.4 + 0.15 D), larger brings points closer to each other
    noise_scale: float = 5.0         # wavelength of the field, in spacings N^(-1/D) (larger:
                                     # smoother flow, towards a warped crystal) ...
    min_wave_number: float = 1.25    # ... capped so that k_0 = N^(1/D) / noise_scale >= this
    n_modes: int = 256               # random Fourier modes of the field
    bandwidth: float = 0.3           # relative spread of |k_m| around k_0
    point_chunk: int = 8_192         # points per evaluation of the field (fits in cache)

    def dt(self, D: int) -> float:
        return self.dt_base + self.dt_per_dim * D

    def scale(self, N: int, D: int) -> float:
        return min(self.noise_scale, N ** (1.0 / D) / self.min_wave_number)


@dataclass
class Config(_Section):
    compute: ComputeConfig = field(default_factory=ComputeConfig)
    nufft: NufftConfig = field(default_factory=NufftConfig)
    direct_sums: DirectSumConfig = field(default_factory=DirectSumConfig)
    wave_vectors: WaveVectorConfig = field(default_factory=WaveVectorConfig)
    taper: TaperConfig = field(default_factory=TaperConfig)
    bragg: BraggConfig = field(default_factory=BraggConfig)
    average: AverageConfig = field(default_factory=AverageConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)
    lattice: LatticeConfig = field(default_factory=LatticeConfig)
    curl_noise: CurlNoiseConfig = field(default_factory=CurlNoiseConfig)

    def reset(self) -> None:
        """Restore every default (in place: modules holding `config` see the change)."""
        for f in fields(self):
            object.__setattr__(self, f.name, f.default_factory())

    def copy(self) -> "Config":
        """An independent (deep) copy: changing it leaves this one untouched."""
        return copy.deepcopy(self)


config = Config()

# ── Local overrides (cfg=...) ─────────────────────────────────────────────────

_active: ContextVar[Config | None] = ContextVar("structure_factor_v2_config", default=None)


def get_config() -> Config:
    """The settings in effect: the `cfg` of the public call being run, else the global `config`."""
    cfg = _active.get()
    return config if cfg is None else cfg


@contextmanager
def using_config(cfg: Config | None):
    """Run a block with `cfg` as the settings in effect (None: keep the current ones)."""
    if cfg is None:
        yield get_config()
        return
    if not isinstance(cfg, Config):
        raise TypeError(f"cfg must be a structure_factor_v2 Config (e.g. sf.config.copy()), "
                        f"got {type(cfg).__name__}")
    token = _active.set(cfg)
    try:
        yield cfg
    finally:
        _active.reset(token)


def configurable(func):
    """Decorator of the public functions: their keyword-only argument `cfg` (default None)
    becomes the settings in effect during the call. Nested calls with cfg=None inherit it."""
    sig = inspect.signature(func)
    if "cfg" in sig.parameters:
        raise TypeError(f"{func.__name__} already has a 'cfg' argument")

    @functools.wraps(func)
    def wrapper(*args, cfg: Config | None = None, **kwargs):
        with using_config(cfg):
            return func(*args, **kwargs)

    # show cfg in help() / autocompletion: keyword-only, before a **kwargs if any
    params = list(sig.parameters.values())
    i = next((j for j, p in enumerate(params) if p.kind is p.VAR_KEYWORD), len(params))
    params.insert(i, inspect.Parameter("cfg", inspect.Parameter.KEYWORD_ONLY, default=None,
                                       annotation="Config | None"))
    wrapper.__signature__ = sig.replace(parameters=params)
    return wrapper
