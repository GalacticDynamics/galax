"""The stars whose dynamics `galax.df` describes."""

__all__ = ["SphericalTracer"]

from dataclasses import KW_ONLY

from typing import Any

import equinox as eqx

import galax.potential as gp
from .anisotropy import AbstractAnisotropy, Constant


def _as_model(beta: Any) -> AbstractAnisotropy:
    return beta if isinstance(beta, AbstractAnisotropy) else Constant(beta)


class SphericalTracer(eqx.Module):
    r"""A spherical population of stars: its density and velocity anisotropy.

    The velocity dispersions take it after the potential it moves in, and use the
    Jeans equation. To find a distribution function for it, put it in a
    `galax.df.CuddefordProblem` and call `galax.df.solve`. The radial and
    tangential dispersions also take the result.

    The density is evaluated along the positive $x$ axis. Its normalization
    does not change a dispersion, and it scales a distribution function.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    Stars in a halo, on radially biased orbits:

    >>> halo = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20, "kpc"),
    ...                        units="galactic")
    >>> density = gp.HernquistDensity(m_tot=u.Q(5e10, "Msun"), r_s=u.Q(3, "kpc"),
    ...                               units="galactic")
    >>> stars = gdf.SphericalTracer(density, beta=0.3)
    >>> r, t = u.Q(8, "kpc"), u.Q(0, "Gyr")
    >>> gdf.radial_velocity_dispersion(halo, stars, r, t).uconvert("km/s").round(3)
    Q(109.005, 'km / s')

    With no density it is the halo's own particles, here on isotropic orbits:

    >>> own = gdf.SphericalTracer()
    >>> gdf.radial_velocity_dispersion(halo, own, r, t).uconvert("km/s").round(3)
    Q(138.833, 'km / s')

    """

    density: gp.AbstractMassModel | None = None
    r"""The density $\nu$, a potential or a density, in any unit system.

    `None` is the density of the potential that the stars move in. A point mass
    such as `KeplerPotential` has none, so it needs one here.
    """

    _: KW_ONLY

    beta: AbstractAnisotropy = eqx.field(default=0.0, converter=_as_model)
    r"""The velocity anisotropy, a model from `galax.df.anisotropy`.

    A number $\beta \leq 1$ becomes `Constant(beta)`. The model's radii are
    Quantities, or arrays in the units of the potential that the stars move in.
    Its parameters must be scalars: use `jax.vmap` for a batch of models.
    """

    def __check_init__(self) -> None:
        if not isinstance(self.density, gp.AbstractMassModel | None):
            msg = f"density must be a potential or a density, got {self.density!r}"  # type: ignore[unreachable]
            raise TypeError(msg)
