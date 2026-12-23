"""Velocity anisotropy models for the Jeans equation."""

__all__ = [
    "AbstractAnisotropy",
    "BaesVanHese",
    "Constant",
    "Cuddeford",
    "OsipkovMerritt",
    "beta",
    "log_jeans_factor",
]

from typing import Any

import equinox as eqx
import jax
from plum import dispatch

import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue


def _number(x: Any) -> Any:
    """Return a dimensionless parameter as a bare array."""
    return jnp.asarray(u.ustrip(AllowValue, "", x))


def _check(ok: Any, msg: str) -> None:
    """Raise `ValueError` if `ok` is concretely false; skip under tracing."""
    try:
        ok = bool(jnp.all(ok))
    except jax.errors.ConcretizationTypeError:
        return
    if not ok:
        raise ValueError(msg)


def _bare(x: Any) -> Any:
    return u.ustrip(AllowValue, u.unit_of(x), x)


def _in_unit_of(r: Any, *radii: Any) -> tuple[Any, ...]:
    """`r` and the model's radii as bare arrays in the unit of `r`.

    A bare `r` leaves the radii as they are, so they must be bare too, in the
    same units.
    """
    unit = u.unit_of(r)
    if unit is None:
        return (r, *radii)
    return tuple(u.ustrip(AllowValue, unit, x) for x in (r, *radii))


class AbstractAnisotropy(eqx.Module):
    r"""Base class of the velocity anisotropy models.

    A model gives the anisotropy
    $\beta(r) = 1 - (\sigma_\theta^2 + \sigma_\phi^2) / (2 \sigma_r^2)$ with
    `galax.df.anisotropy.beta`, and the logarithm of the Jeans integrating
    factor $g(r) = \exp \int 2 \beta(r) / r \, dr$ with
    `galax.df.anisotropy.log_jeans_factor`, both in closed form. A new model
    subclasses this class and registers both functions for itself with
    `beta.dispatch` and `log_jeans_factor.dispatch`.

    Radii are Quantities, or arrays in the units of the potential they are used
    with.
    """


class Constant(AbstractAnisotropy):
    r"""A constant anisotropy, $\beta(r) = \beta$, with $\beta \leq 1$.

    Examples
    --------
    >>> import galax.df as gdf
    >>> model = gdf.anisotropy.Constant(0.5)
    >>> gdf.anisotropy.beta(model, 2.0)
    Array(0.5, dtype=float64, weak_type=True)

    """

    beta: Any = eqx.field(converter=_number)
    """The anisotropy."""

    def __check_init__(self) -> None:
        _check(self.beta <= 1, "Constant needs beta <= 1")


class OsipkovMerritt(AbstractAnisotropy):
    r"""The Osipkov-Merritt anisotropy, $\beta(r) = r^2 / (r^2 + r_a^2)$.

    The orbits are isotropic well inside the anisotropy radius $r_a$ and
    radial well outside it (Osipkov 1979; Merritt 1985).

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> model = gdf.anisotropy.OsipkovMerritt(u.Q(2.0, "kpc"))
    >>> gdf.anisotropy.beta(model, u.Q(2.0, "kpc"))
    Array(0.5, dtype=float64, weak_type=True)

    """

    r_a: Any
    """The anisotropy radius, $r_a > 0$."""

    def __check_init__(self) -> None:
        _check(_bare(self.r_a) > 0, "OsipkovMerritt needs r_a > 0")


class Cuddeford(AbstractAnisotropy):
    r"""The Cuddeford anisotropy.

    $$ \beta(r) = \frac{\beta_0 r_a^2 + r^2}{r_a^2 + r^2} , $$

    which is $\beta_0 \leq 1$ well inside the anisotropy radius $r_a$ and
    radial well outside it (Cuddeford 1991). `OsipkovMerritt` is the case
    $\beta_0 = 0$, and `Constant` the limit $r_a \to \infty$.

    Examples
    --------
    >>> import galax.df as gdf
    >>> model = gdf.anisotropy.Cuddeford(beta_0=-0.5, r_a=1.0)
    >>> gdf.anisotropy.beta(model, 1.0)
    Array(0.25, dtype=float64, weak_type=True)

    """

    beta_0: Any = eqx.field(converter=_number)
    r"""The central anisotropy, $\beta_0 \leq 1$."""

    r_a: Any
    """The anisotropy radius, $r_a > 0$."""

    def __check_init__(self) -> None:
        _check(self.beta_0 <= 1, "Cuddeford needs beta_0 <= 1")
        _check(_bare(self.r_a) > 0, "Cuddeford needs r_a > 0")


class BaesVanHese(AbstractAnisotropy):
    r"""The Baes & Van Hese (2007) anisotropy.

    $$ \beta(r) = \frac{\beta_0 + \beta_\infty x}{1 + x} ,
       \qquad x = (r / r_a)^{2\delta} , $$

    which goes from $\beta_0$ well inside the anisotropy radius $r_a$ to
    $\beta_\infty$ well outside it, with a transition whose sharpness is set by
    $\delta$ (Baes & Van Hese 2007, Eq. 30). `Cuddeford` is the case
    $\beta_\infty = 1$, $\delta = 1$.

    Examples
    --------
    >>> import galax.df as gdf
    >>> model = gdf.anisotropy.BaesVanHese(beta_0=0.0, beta_inf=0.5, r_a=1.0,
    ...                                    delta=1.0)
    >>> gdf.anisotropy.beta(model, 1.0)
    Array(0.25, dtype=float64, weak_type=True)

    """

    beta_0: Any = eqx.field(converter=_number)
    r"""The inner anisotropy, $\beta_0 \leq 1$."""

    beta_inf: Any = eqx.field(converter=_number)
    r"""The outer anisotropy, $\beta_\infty \leq 1$."""

    r_a: Any
    """The anisotropy radius, $r_a > 0$."""

    delta: Any = eqx.field(converter=_number)
    r"""The sharpness of the transition, $\delta > 0$."""

    def __check_init__(self) -> None:
        _check(self.beta_0 <= 1, "BaesVanHese needs beta_0 <= 1")
        _check(self.beta_inf <= 1, "BaesVanHese needs beta_inf <= 1")
        _check(_bare(self.r_a) > 0, "BaesVanHese needs r_a > 0")
        _check(self.delta > 0, "BaesVanHese needs delta > 0")


# ===================================================================
# The anisotropy


@dispatch.abstract
def beta(model: AbstractAnisotropy, r: Any, /) -> Any:
    r"""Return the anisotropy $\beta(r)$ of `model` at radius `r`.

    `r` is a Quantity, or an array in the units of the model's radii. The
    result is a bare array.
    """


@dispatch
def beta(model: Constant, r: Any, /) -> Any:
    return jnp.broadcast_to(model.beta, jnp.shape(r))


@dispatch
def beta(model: OsipkovMerritt, r: Any, /) -> Any:
    r, r_a = _in_unit_of(r, model.r_a)
    return r**2 / (r**2 + r_a**2)


@dispatch
def beta(model: Cuddeford, r: Any, /) -> Any:
    r, r_a = _in_unit_of(r, model.r_a)
    return (model.beta_0 * r_a**2 + r**2) / (r_a**2 + r**2)


@dispatch
def beta(model: BaesVanHese, r: Any, /) -> Any:
    r, r_a = _in_unit_of(r, model.r_a)
    x = (r / r_a) ** (2 * model.delta)
    return (model.beta_0 + model.beta_inf * x) / (1 + x)


# ===================================================================
# The log of the integrating factor


@dispatch.abstract
def log_jeans_factor(model: AbstractAnisotropy, r: Any, /) -> Any:
    r"""Return the log of the Jeans integrating factor of `model` at radius `r`.

    $g(r) = \exp \int 2 \beta(r) / r \, dr$, so that the spherical Jeans
    equation reads $d(g \nu \sigma_r^2)/dr = -g \nu \, d\Phi/dr$. $\ln g$ is
    defined up to an additive constant, which depends on the length unit, so
    only its differences are meaningful.

    `r` is a Quantity, or an array in the units of the model's radii. The
    result is a bare array.
    """


@dispatch
def log_jeans_factor(model: Constant, r: Any, /) -> Any:
    (r,) = _in_unit_of(r)
    return 2 * model.beta * jnp.log(r)


@dispatch
def log_jeans_factor(model: OsipkovMerritt, r: Any, /) -> Any:
    r, r_a = _in_unit_of(r, model.r_a)
    return jnp.log(r**2 + r_a**2)


@dispatch
def log_jeans_factor(model: Cuddeford, r: Any, /) -> Any:
    r, r_a = _in_unit_of(r, model.r_a)
    return 2 * model.beta_0 * jnp.log(r) + (1 - model.beta_0) * jnp.log(r**2 + r_a**2)


@dispatch
def log_jeans_factor(model: BaesVanHese, r: Any, /) -> Any:
    r, r_a = _in_unit_of(r, model.r_a)
    x = (r / r_a) ** (2 * model.delta)
    return 2 * model.beta_0 * jnp.log(r) + (
        (model.beta_inf - model.beta_0) / model.delta
    ) * jnp.log1p(x)
