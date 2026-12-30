"""`galax.df`: equilibrium models and distribution functions.

A `SphericalTracer` or an `AxisymmetricTracer` describes the stars. The velocity
dispersions take a potential and the tracer, and use the Jeans equations. The
mean velocities take an axisymmetric tracer, which can rotate. To find a
distribution function for a spherical tracer, put it in a `CuddefordProblem` and
call `solve`. The radial and tangential dispersions also take the result. The
anisotropy models are in `galax.df.anisotropy`.
"""

__all__ = [
    "AbstractDF",
    "AbstractSphericalDF",
    "AxisymmetricTracer",
    "CuddefordProblem",
    "Eddington",
    "SphericalDF",
    "SphericalTracer",
    "aperture_velocity_dispersion",
    "check_potential",
    "density",
    "distribution_function",
    "mean_velocity",
    "projected_mean_velocity",
    "projected_velocity_dispersion",
    "radial_velocity_dispersion",
    "solve",
    "tangential_velocity_dispersion",
    "velocity_dispersion_tensor",
]

from . import anisotropy  # noqa: F401
from ._src import axisymmetric_jeans as _axisymmetric_jeans  # noqa: F401
from ._src.api import (
    aperture_velocity_dispersion,
    density,
    distribution_function,
    mean_velocity,
    projected_mean_velocity,
    projected_velocity_dispersion,
    radial_velocity_dispersion,
    tangential_velocity_dispersion,
    velocity_dispersion_tensor,
)
from ._src.df import AbstractDF, AbstractSphericalDF, SphericalDF
from ._src.eddington import CuddefordProblem, Eddington, check_potential, solve
from ._src.tracer import AxisymmetricTracer, SphericalTracer
