"""Velocity anisotropy models for the Jeans equation."""

__all__ = [
    "AbstractAnisotropy",
    "BaesVanHese",
    "Constant",
    "Cuddeford",
    "OsipkovMerritt",
]

from typing import Any

import equinox as eqx
import jax
from plum import dispatch

import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

from . import api  # noqa: F401  # the abstract functions, defined first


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


def _in_unit_of(r: Any, r_a: Any) -> tuple[Any, Any]:
    """`r` and `r_a` as bare arrays in the unit of `r`.

    They must be both Quantities or both bare, in the same units.
    """
    unit = u.unit_of(r)
    if unit is None:
        return r, r_a
    if u.unit_of(r_a) is None:
        msg = "a Quantity r needs the model's radii as Quantities too"
        raise ValueError(msg)
    return u.ustrip(unit, r), u.ustrip(unit, r_a)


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
    with; other parameters are numbers. The constructors check the parameter
    ranges when the values are concrete. Under `jax.jit` and `jax.vmap` they
    can't, so a model built there, or a number passed as `beta` to
    `galax.df.spherical_jeans.radial_velocity_dispersion`, is not checked.

    Examples
    --------
    A model with $\beta(r) = \beta_\infty r / (r + r_a)$, for which
    $\ln g = 2 \beta_\infty \ln(r + r_a)$:

    >>> import jax.numpy as jnp
    >>> import galax.df as gdf

    >>> class Ramp(gdf.anisotropy.AbstractAnisotropy):
    ...     beta_inf: float
    ...     r_a: float

    >>> @gdf.anisotropy.beta.dispatch
    ... def _(model: Ramp, r, /):
    ...     return model.beta_inf * r / (r + model.r_a)

    >>> @gdf.anisotropy.log_jeans_factor.dispatch
    ... def _(model: Ramp, r, /):
    ...     return 2 * model.beta_inf * jnp.log(r + model.r_a)

    >>> gdf.anisotropy.beta(Ramp(beta_inf=0.5, r_a=2.0), 2.0)
    0.25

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
        _check(self.r_a > 0, "OsipkovMerritt needs r_a > 0")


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
        _check(self.r_a > 0, "Cuddeford needs r_a > 0")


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
        _check(self.r_a > 0, "BaesVanHese needs r_a > 0")
        _check(self.delta > 0, "BaesVanHese needs delta > 0")


# ===================================================================
# The anisotropy and the log of the integrating factor
#
# OsipkovMerritt and Cuddeford are cases of the Baes & Van Hese form. All three
# work in log space, with t = 2 delta ln(r / r_a), so that x = e^t, and r^2 in
# float32, can't overflow at the last quadrature node. ln g drops the constant
# (beta_inf - beta_0) ln 2 / delta, which would swamp float32 at small delta.


def _t(r: Any, r_a: Any, delta: Any) -> Any:
    return 2 * delta * jnp.log(r / r_a)


def _bvh_beta(beta_0: Any, beta_inf: Any, t: Any) -> Any:
    """(beta_0 + beta_inf x) / (1 + x), as beta_0 + (beta_inf - beta_0) x/(1+x)."""
    return beta_0 + (beta_inf - beta_0) * jax.nn.sigmoid(t)


def _bvh_lng(beta_0: Any, beta_inf: Any, delta: Any, r: Any, t: Any) -> Any:
    """2 beta_0 ln r + ((beta_inf - beta_0) / delta) ln((1 + x) / 2)."""
    # ln((1 + e^t) / 2): log1p(expm1(t) / 2) is accurate at small |t|, and
    # logaddexp is finite, with an exact gradient, at large |t|. The inner where
    # keeps expm1 finite in the branch that is not taken.
    small = jnp.abs(t) < 1
    ln_half_1px = jnp.where(
        small,
        jnp.log1p(jnp.expm1(jnp.where(small, t, 0.0)) / 2),
        jnp.logaddexp(0, t) - jnp.log(2.0),
    )
    return 2 * beta_0 * jnp.log(r) + (beta_inf - beta_0) / delta * ln_half_1px


@dispatch
def beta(model: Constant, r: Any, /) -> Any:
    shape = jnp.broadcast_shapes(jnp.shape(model.beta), jnp.shape(r))
    return jnp.broadcast_to(model.beta, shape)


@dispatch
def beta(model: OsipkovMerritt, r: Any, /) -> Any:
    r, r_a = _in_unit_of(r, model.r_a)
    return _bvh_beta(0.0, 1.0, _t(r, r_a, 1.0))


@dispatch
def beta(model: Cuddeford, r: Any, /) -> Any:
    r, r_a = _in_unit_of(r, model.r_a)
    return _bvh_beta(model.beta_0, 1.0, _t(r, r_a, 1.0))


@dispatch
def beta(model: BaesVanHese, r: Any, /) -> Any:
    r, r_a = _in_unit_of(r, model.r_a)
    return _bvh_beta(model.beta_0, model.beta_inf, _t(r, r_a, model.delta))


@dispatch
def log_jeans_factor(model: Constant, r: Any, /) -> Any:
    return 2 * model.beta * jnp.log(u.ustrip(AllowValue, u.unit_of(r), r))


@dispatch
def log_jeans_factor(model: OsipkovMerritt, r: Any, /) -> Any:
    r, r_a = _in_unit_of(r, model.r_a)
    return _bvh_lng(0.0, 1.0, 1.0, r, _t(r, r_a, 1.0))


@dispatch
def log_jeans_factor(model: Cuddeford, r: Any, /) -> Any:
    r, r_a = _in_unit_of(r, model.r_a)
    return _bvh_lng(model.beta_0, 1.0, 1.0, r, _t(r, r_a, 1.0))


@dispatch
def log_jeans_factor(model: BaesVanHese, r: Any, /) -> Any:
    r, r_a = _in_unit_of(r, model.r_a)
    return _bvh_lng(
        model.beta_0, model.beta_inf, model.delta, r, _t(r, r_a, model.delta)
    )
