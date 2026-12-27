"""`galax.df`: equilibrium models and distribution functions.

The functions here take a potential and a distribution function. Each method of
making a model has its own public module, such as `galax.df.eddington` and
`galax.df.spherical_jeans`, and the anisotropy models are in
`galax.df.anisotropy`.
"""

__all__ = [
    "AbstractDF",
    "AbstractSphericalDF",
    "SphericalDF",
    "density",
    "distribution_function",
    "radial_velocity_dispersion",
    "tangential_velocity_dispersion",
]

from . import anisotropy, eddington, spherical_jeans  # noqa: F401
from ._src.api import (
    density,
    distribution_function,
    radial_velocity_dispersion,
    tangential_velocity_dispersion,
)
from ._src.df import AbstractDF, AbstractSphericalDF, SphericalDF
