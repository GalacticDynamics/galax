r"""Eddington inversion.

The distribution function of a tracer with a given density and anisotropy in a
spherical potential (Eddington 1916; Cuddeford 1991).

**Functions**

- `invert(potential, t, /, *, density, beta, r_min, r_max, n_grid, order)`: the
  distribution function, a `galax.df.SphericalDF`
- `check_potential(potential, df, t, /)`: raise an error if a distribution
  function was made for another potential
"""

__all__ = ["check_potential", "invert"]

from ._src.eddington import check_potential, invert
