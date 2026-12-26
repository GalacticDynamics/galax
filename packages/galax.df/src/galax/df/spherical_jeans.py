r"""The spherical Jeans equation.

Velocity moments of a tracer in a spherical potential, from the Jeans
equation.

**Functions**

- `radial_velocity_dispersion(potential, r, t, /, *, beta, density, order)`: the
  radial velocity dispersion $\sigma_r(r)$
- `line_of_sight_velocity_dispersion(potential, R, t, /, *, beta, density,
  order)`: the line-of-sight velocity dispersion at projected radius $R$
- `aperture_velocity_dispersion(potential, R_ap, t, /, *, beta, density,
  order)`: the line-of-sight velocity dispersion of the tracer inside a circular
  aperture
"""

__all__ = [
    "aperture_velocity_dispersion",
    "line_of_sight_velocity_dispersion",
    "radial_velocity_dispersion",
]

from ._src.spherical_jeans import (
    aperture_velocity_dispersion,
    line_of_sight_velocity_dispersion,
    radial_velocity_dispersion,
)
