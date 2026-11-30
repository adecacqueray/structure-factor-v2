"""
structure_factor_v2: structure factor S(k) of point sets in the unit cube [0, 1)^D, and plots.

>>> import structure_factor_v2 as sf
>>> points = sf.jittered_lattice(10_000, 2)          # a hyperuniform test pattern
>>> kint, S = sf.structure_factor(points)            # raw scattering intensity
>>> sf.plot_structure_factor(points)                 # log-log plot, radial average
>>> sf.config.compute.device = "gpu"                 # settings: see `config`
"""
from .config import config
from .lattices import curled_lattice, jittered_lattice, korobov_lattice
from .structurefactor import (
    certify_no_bragg,
    structure_factor,
    structure_factor_and_average,
)

from .viz import plot, plot_structure_factor

__all__ = [
    "structure_factor", "structure_factor_and_average", "certify_no_bragg",
    "plot", "plot_structure_factor", "jittered_lattice", "curled_lattice", "korobov_lattice",
    "config",
]

__version__ = "2.2.1"
