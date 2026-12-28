"""The abstract functions of `galax.df`, with their docstrings.

The models and the distribution functions register their methods in their own
modules. The reference pages show the docstrings here.
"""

__all__ = [
    "beta",
    "density",
    "distribution_function",
    "log_jeans_factor",
    "radial_velocity_dispersion",
    "tangential_velocity_dispersion",
]

from typing import TYPE_CHECKING, Any

from plum import Dispatcher, dispatch

if TYPE_CHECKING:
    from .anisotropy import AbstractAnisotropy

# Not plum's shared dispatcher, which merges functions by name: `density` would
# become `galax.potential.density`.
df_dispatch = Dispatcher(warn_redefinition=True)


@dispatch.abstract
def beta(model: "AbstractAnisotropy", r: Any, /) -> Any:
    r"""Return the anisotropy $\beta(r)$ of `model` at radius `r`.

    `r` is a Quantity, or an array in the units of the model's radii. A
    Quantity `r` needs the model's radii as Quantities. The result is a bare
    array.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf

    >>> model = gdf.anisotropy.OsipkovMerritt(u.Q(2.0, "kpc"))
    >>> gdf.anisotropy.beta(model, u.Q([1.0, 2.0, 4.0], "kpc"))
    Array([0.2, 0.5, 0.8], dtype=float64)

    """


@dispatch.abstract
def log_jeans_factor(model: "AbstractAnisotropy", r: Any, /) -> Any:
    r"""Return the log of the Jeans integrating factor of `model` at radius `r`.

    $g(r) = \exp \int 2 \beta(r) / r \, dr$, so that the spherical Jeans
    equation reads $d(g \nu \sigma_r^2)/dr = -g \nu \, d\Phi/dr$. $\ln g$ is
    defined up to an additive constant, which depends on the model (and, for
    `Constant`, on the length unit), so only its differences are meaningful.

    `r` is a Quantity, or an array in the units of the model's radii. A
    Quantity `r` needs the model's radii as Quantities. The result is a bare
    array.

    Examples
    --------
    For `OsipkovMerritt`, $g(r) = r^2 + r_a^2$:

    >>> import jax.numpy as jnp
    >>> import galax.df as gdf

    >>> model = gdf.anisotropy.OsipkovMerritt(2.0)
    >>> lng = gdf.anisotropy.log_jeans_factor(model, jnp.array([1.0, 2.0]))
    >>> jnp.exp(lng[1] - lng[0])
    Array(1.6, dtype=float64)

    """


@df_dispatch.abstract
def distribution_function(*args: Any, **kwargs: Any) -> Any:
    r"""Return the distribution function $f$ at points in phase space.

    Overloads:

    - `distribution_function(potential, df, q, p, t, /, *, order=96)`
    - `distribution_function(potential, df, w, /, *, order=96)`

    `q` and `p` are positions and velocities from the centre: Cartesian
    Quantities or arrays in the units of `potential` of shape `(..., 3)`, or two
    coordinax vectors of the same shape. `t` is the time. The batch shapes
    broadcast. `w` is a phase-space coordinate, which carries its own time.

    The result is in the tracer's mass density per velocity cubed, a Quantity if
    `q` is one. $f = 0$ for unbound stars. A DF with $\beta_0 > 0$ diverges
    as $L \to 0$.

    The energy is measured from $\Phi(\infty)$, which is
    $\Phi(r) + \int_r^\infty (d\Phi/dr') \, dr'$. The integral is a
    Gauss-Legendre rule of fixed `order`, so the gradient of the potential is
    evaluated `order` times for each point. It needs $r > 0$: at the centre itself
    the result is NaN. Below $10^{-3}$ scale radii raise `order`: at the default
    the result can be inaccurate or NaN there, even with an accurate table.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"),
    ...                             units="galactic")
    >>> t = u.Q(0, "Gyr")
    >>> df = gdf.eddington.invert(pot, t, r_min=u.Q(0.01, "kpc"),
    ...                           r_max=u.Q(1e4, "kpc"))

    >>> q = u.Q([8.0, 0, 0], "kpc")
    >>> p = u.Q([[0, 220.0, 0], [0, 900.0, 0]], "km/s")
    >>> f = gdf.distribution_function(pot, df, q, p, t)
    >>> f.uconvert("Msun s3 / (kpc3 km3)").round(4)
    Q([0.1339, 0.    ], 's3 solMass / (km3 kpc3)')

    >>> w = gc.PhaseSpaceCoordinate(q=q, p=p[0], t=t)
    >>> gdf.distribution_function(pot, df, w).uconvert(
    ...     "Msun s3 / (kpc3 km3)").round(4)
    Q(0.1339, 's3 solMass / (km3 kpc3)')

    """


@df_dispatch.abstract
def density(*args: Any, **kwargs: Any) -> Any:
    r"""Return the density $\nu = \int f \, d^3v$ of a distribution function.

    `density(potential, df, q, t, /, *, order=192)`

    `q` is a position from the centre: a coordinax vector, or a Quantity or an
    array in the units of `potential` of shape `(..., 3)`. The result is a mass
    density, a Quantity if `q` has units, and NaN at the centre itself.

    The potential must be the one that `df` was made for. The result is then
    the tracer density that went into `galax.df.eddington.invert`, to the
    accuracy of the table and of the Gauss-Legendre rules of `order` nodes used
    here. Below $10^{-4}$ scale radii raise `order`: at the default the result can
    be inaccurate or NaN there, even with an accurate table.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"),
    ...                             units="galactic")
    >>> t = u.Q(0, "Gyr")
    >>> df = gdf.eddington.invert(pot, t, r_min=u.Q(0.01, "kpc"),
    ...                           r_max=u.Q(1e4, "kpc"))
    >>> q = u.Q([8.0, 0, 0], "kpc")
    >>> gdf.density(pot, df, q, t).round(-1)
    Q(34112430., 'solMass / kpc3')
    >>> gp.density(pot, q, t).round(-1)
    Q(34112430., 'solMass / kpc3')

    """


@df_dispatch.abstract
def radial_velocity_dispersion(*args: Any, **kwargs: Any) -> Any:
    r"""Return $\sigma_r$ of a spherical distribution function.

    `radial_velocity_dispersion(potential, df, r, t, /, *, order=192)`

    `r` is the radius, a Quantity or an array in the units of `potential`, of
    any shape. The result is a Quantity if `r` is one. Raise `order` for small
    radii, as for `density`.

    `galax.df.spherical_jeans.radial_velocity_dispersion` gives the same
    dispersion from the Jeans equation, for the same tracer and anisotropy.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"),
    ...                             units="galactic")
    >>> t = u.Q(0, "Gyr")
    >>> df = gdf.eddington.invert(pot, t, r_min=u.Q(0.01, "kpc"),
    ...                           r_max=u.Q(1e4, "kpc"))
    >>> gdf.radial_velocity_dispersion(pot, df, u.Q(10, "kpc"), t).uconvert(
    ...     "km/s").round(3)
    Q(193.264, 'km / s')

    """


@df_dispatch.abstract
def tangential_velocity_dispersion(*args: Any, **kwargs: Any) -> Any:
    r"""Return $\sigma_\theta = \sigma_\phi$ of a spherical distribution function.

    `tangential_velocity_dispersion(potential, df, r, t, /, *, order=192)`

    This is the dispersion of one tangential component. The arguments are those
    of `radial_velocity_dispersion`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"),
    ...                             units="galactic")
    >>> t = u.Q(0, "Gyr")
    >>> om = gdf.anisotropy.OsipkovMerritt(u.Q(10, "kpc"))
    >>> df = gdf.eddington.invert(pot, t, beta=om, r_min=u.Q(0.01, "kpc"),
    ...                           r_max=u.Q(1e4, "kpc"))
    >>> r = u.Q(10, "kpc")
    >>> gdf.radial_velocity_dispersion(pot, df, r, t).uconvert("km/s").round(3)
    Q(251.946, 'km / s')
    >>> gdf.tangential_velocity_dispersion(pot, df, r, t).uconvert("km/s").round(3)
    Q(178.153, 'km / s')

    """
