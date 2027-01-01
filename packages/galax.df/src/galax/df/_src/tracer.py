"""The stars whose dynamics `galax.df` describes."""

__all__ = ["AxisymmetricTracer", "SphericalTracer"]

from dataclasses import KW_ONLY

from typing import Any

import equinox as eqx

import galax.potential as gp
from .anisotropy import AbstractAnisotropy, Constant, _check, _number


def _as_model(beta: Any) -> AbstractAnisotropy:
    return beta if isinstance(beta, AbstractAnisotropy) else Constant(beta)


def _check_density(density: Any) -> None:
    if not isinstance(density, gp.AbstractMassModel | None):
        msg = f"density must be a potential or a density, got {density!r}"
        raise TypeError(msg)


class SphericalTracer(eqx.Module):
    r"""A spherical population of stars: its density and velocity anisotropy.

    The velocity dispersions take it after the potential it moves in, and use the
    Jeans equation. To find a distribution function for it, put it in a
    `galax.df.CuddefordProblem` and call `galax.df.solve`. The radial and
    tangential dispersions also take the result.

    The density is evaluated along the positive $x$ axis. Its normalization
    does not change a dispersion, and it scales a distribution function.

    The integrals reach very far out, so the density must be correct there too, or
    the results can be wrong.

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
        _check_density(self.density)


class AxisymmetricTracer(eqx.Module):
    r"""A flattened population of stars, which may rotate: its density and motions.

    `galax.df.mean_velocity` and `galax.df.velocity_dispersion_tensor` take it
    after the potential it moves in, and give its motions at a point.
    `galax.df.projected_mean_velocity` and
    `galax.df.projected_velocity_dispersion` give what an observer sees. All of
    them use the axisymmetric Jeans equations (Cappellari 2008).

    The $z$ axis is the symmetry axis, and the plane $z = 0$ is a plane of
    symmetry. The density and the potential are evaluated in the $x$-$z$ plane,
    and their symmetry is not checked. The normalization of the density does not
    change a result.

    The integrals reach very far out, so the density must be correct there too, and
    not only near the stars that you look at. Where it is negative, has a jump or
    does not fall off, the velocities can be wrong and nothing warns you. Some built-in
    potentials have such a density. The guide "How to predict the kinematics of an
    inclined disc" has a check, which does not see a jump. The same holds for the
    density of the potential, if you leave `density` as `None`.

    Take gradients in float64: in float32 they can be NaN where the result itself
    is accurate, for common densities such as those of Hernquist and Plummer models.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    A disc of stars that rotates in its own gravity and that of a halo:

    >>> disc = gp.MiyamotoNagaiPotential(m_tot=u.Q(5e10, "Msun"), a=u.Q(3, "kpc"),
    ...                                  b=u.Q(0.3, "kpc"), units="galactic")
    >>> halo = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20, "kpc"),
    ...                        units="galactic")
    >>> pot = gp.CompositePotential(disc=disc, halo=halo)
    >>> stars = gdf.AxisymmetricTracer(disc, beta_z=0.2, kappa=1.0)
    >>> q, t = u.Q([8.0, 0, 0], "kpc"), u.Q(0, "Gyr")
    >>> gdf.mean_velocity(pot, stars, q, t)[1].uconvert("km/s").round(3)
    Q(217.311, 'km / s')

    """

    density: gp.AbstractMassModel | None = None
    r"""The density $\nu$, a potential or a density, in any unit system.

    `None` is the density of the potential that the stars move in.
    """

    _: KW_ONLY

    beta_z: Any = eqx.field(default=0.0, converter=_number)
    r"""The vertical anisotropy, a number below 1.

    $\beta_z = 1 - \langle v_z^2 \rangle / \langle v_R^2 \rangle$ is the same
    everywhere. The velocity ellipsoid lines up with $R$ and $z$. Use `jax.vmap`
    for a batch of values.
    """

    kappa: Any = eqx.field(default=0.0, converter=_number)
    r"""The rotation, a number.

    The mean velocity is $\langle v_\phi \rangle = \kappa
    \sqrt{\langle v_\phi^2 \rangle - \langle v_R^2 \rangle}$. With 0 there is no
    rotation. With 1 the spread in $v_\phi$ equals the spread in $v_R$, wherever
    the square root exists. Where it does not, the mean velocity is 0. A positive
    value turns from $+x$ to $+y$. Use `jax.vmap` for a batch of values.

    Gradients of the projected mean velocity, and of the projected dispersion of a
    rotating tracer, can be wrong, as `galax.df.projected_mean_velocity` explains.
    The gradient in `kappa` is not affected.
    """

    def __check_init__(self) -> None:
        _check_density(self.density)
        numbers = self.beta_z.ndim == self.kappa.ndim == 0
        _check(numbers, "AxisymmetricTracer needs numbers for beta_z and kappa")
        _check(self.beta_z < 1, "AxisymmetricTracer needs beta_z < 1")
