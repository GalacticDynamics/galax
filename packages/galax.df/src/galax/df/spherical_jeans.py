r"""The spherical Jeans equation.

Velocity moments of a tracer in a spherical potential, from the Jeans
equation.

**Functions**

- `radial_velocity_dispersion(potential, r, t, /, *, beta, density, order)`: the
  radial velocity dispersion $\sigma_r(r)$ for a constant anisotropy $\beta$
"""

__all__ = ["radial_velocity_dispersion"]

from ._src.spherical_jeans import radial_velocity_dispersion
