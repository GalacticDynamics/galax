"""galax: Galactic Dynamix in Jax."""

__all__: tuple[str, ...] = ()

import functools as ft
import math

from collections.abc import Callable, Iterable
from jaxtyping import Array, Bool, Shaped
from typing import Any, Final, TypeAlias, cast

import equinox as eqx
import jax
import numpy as np
import optype as op
from jax.custom_derivatives import SymbolicZero
from jax.dtypes import canonicalize_dtype
from plum import Dispatcher, NotFoundLookupError, convert

import coordinax as cx
import coordinax.frames as cxf
import coordinax.vecs as cxv
import quaxed.numpy as jnp
import unxt as u
from spexial import incomplete_beta
from unxt.quantity import AllowValue, Quantity

import galax.coordinates as gc
import galax.potential.custom_types as gt
from .mass_model import AbstractMassModel
from .symmetry import SpatialSymmetry, TimeSymmetry

OptUSys: TypeAlias = u.AbstractUnitSystem | None

speed_of_light = u.quantity.Quantity(299_792_458, "m/s")


def parse_dtypes(dtype2: np.dtype, dtype1: Any, /) -> np.dtype | None:
    return (
        dtype2
        if dtype1 is None
        else jnp.promote_types(dtype2, canonicalize_dtype(dtype1))
    )


def asfloat(x: Any, /) -> Any:
    """Convert to an array of an inexact dtype, following the input's precision.

    An inexact input keeps its own dtype, so a float32 input stays float32 also
    with ``jax_enable_x64`` on. Half precision (float16, bfloat16) overflows the
    potentials' constants, so it becomes float32. An integer array becomes the
    default float type. A Python scalar becomes a weakly typed float, so it
    takes the precision of what it is combined with.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from galax.potential.utils import asfloat

    >>> asfloat(jnp.asarray([1, 2], dtype=jnp.float16)).dtype
    dtype('float32')
    >>> asfloat(jnp.asarray([1, 2])).dtype
    dtype('float64')
    >>> asfloat(2).weak_type
    True
    """
    x = jnp.asarray(x)
    if jnp.issubdtype(x.dtype, jnp.inexact):
        return x.astype(jnp.float32) if x.dtype.itemsize < 4 else x
    # A weak int times a Python float is a weak float; `astype` is strong.
    return x * 1.0 if getattr(x, "value", x).weak_type else x.astype(float)


def ustrip_float(unit: Any, x: Any, /) -> Any:
    """Strip ``x`` to ``unit`` and make it a float.

    A plain array is taken to be in ``unit`` already. A float32 input stays
    float32; see `asfloat`.

    Examples
    --------
    >>> import unxt as u
    >>> from galax.potential._src.utils import ustrip_float

    >>> usys = u.unitsystem("galactic")
    >>> float(ustrip_float(usys["length"], u.Q(1000.0, "pc")))
    1.0
    >>> ustrip_float(usys["dimensionless"], 2).dtype
    dtype('float64')
    """
    return asfloat(u.ustrip(AllowValue, unit, x))


def _asarray(x: Any, /, dtype: Any) -> Any:
    """`jnp.asarray`, where ``dtype=jnp.inexact`` means `asfloat`."""
    return asfloat(x) if dtype is jnp.inexact else jnp.asarray(x, dtype=dtype)


def horner(coeffs: Iterable[float], x: Any, /) -> Any:
    """`jnp.polyval` with Python-float coefficients, highest degree first.

    `jnp.polyval` makes its coefficients a strongly typed array, which promotes
    a float32 ``x``, or a weakly typed ``x`` kept at float32 by its partner, to
    float64. Python floats are weakly typed, so the result has the dtype of
    ``x``, and is weakly typed if ``x`` is.
    """
    return ft.reduce(lambda y, c: y * x + float(c), coeffs, 0.0)


# ==============================================================================


@ft.partial(jax.jit, inline=True)
def safe_sqrt(q2: gt.BBtFloatSz0, /) -> gt.BBtFloatSz0:
    """Square root that stays differentiable where its argument vanishes.

    ``sqrt`` has an infinite derivative at 0, so a radius built as
    ``sqrt(x**2 + y**2 + z**2)`` makes `jax.grad` and `jax.hessian` of every
    potential defined in terms of it NaN at the origin. Offsetting by the
    smallest normal float keeps the derivative finite. The offset is ~1e-308
    (float64), so the value is unchanged for any physically meaningful
    position.

    The offset must be applied to the primal, not just the tangent: recovering
    the correct Hessian of a cored profile at the origin needs ``Phi'(r) / r``
    evaluated at a genuinely non-zero ``r``.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> from galax.potential._src.utils import safe_sqrt

    The value matches `jnp.sqrt`:

    >>> safe_sqrt(jnp.asarray(4.0))
    Array(2., dtype=float64)

    but the derivative at zero is finite rather than infinite:

    >>> import jax
    >>> jnp.isfinite(jax.grad(safe_sqrt)(jnp.asarray(0.0)))
    Array(True, dtype=bool, weak_type=True)
    >>> jax.grad(jnp.sqrt)(jnp.asarray(0.0))
    Array(inf, dtype=float64...)

    """
    tiny = jnp.finfo(jnp.promote_types(q2.dtype, float)).tiny
    return jnp.sqrt(q2 + tiny)  # type: ignore[no-any-return]


@ft.partial(jax.jit, inline=True)
def safe_vector_norm(x: gt.BBtSz3, /) -> gt.BBtFloatSz0:
    """`jnp.linalg.vector_norm` over the last axis, differentiable at the origin.

    Values match `jnp.linalg.vector_norm` to within a rounding ulp -- the
    offset is a no-op at any meaningful magnitude, but XLA fuses
    ``sum(square(x))`` differently from `vector_norm`'s scaled algorithm. The
    derivative at the origin is finite rather than NaN. See `safe_sqrt`.

    Unlike `vector_norm`, this overflows for ``|x| > ~1e154`` (float64), which
    no physical position reaches.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> from galax.potential._src.utils import safe_vector_norm

    >>> xyz = jnp.asarray([3.0, 4.0, 0.0])
    >>> safe_vector_norm(xyz)
    Array(5., dtype=float64)

    At the origin the gradient is zero -- the value `jnp.linalg.vector_norm`
    cannot give -- rather than NaN:

    >>> import jax
    >>> jax.grad(safe_vector_norm)(jnp.zeros(3))
    Array([0., 0., 0.], dtype=float64)
    >>> jax.grad(jnp.linalg.vector_norm)(jnp.zeros(3))
    Array([nan, nan, nan], dtype=float64)

    """
    return safe_sqrt(jnp.sum(jnp.square(x), axis=-1))  # type: ignore[no-any-return]


@ft.partial(jax.jit, inline=True, static_argnames=("unit",))
def r_spherical(xyz: gt.BBtQorVSz3, unit: Any) -> gt.BBtFloatSz0:
    """Spherical radius.

    Uses `safe_vector_norm` so that the gradient and hessian of potentials
    written in terms of ``r`` are finite at the origin rather than NaN.
    """
    xyz = u.ustrip(AllowValue, unit, xyz)
    r = safe_vector_norm(xyz)
    return r  # type: ignore[no-any-return]


@ft.partial(jax.jit, inline=True, static_argnames=("unit",))
def r2_spherical(xyz: gt.BBtQorVSz3, unit: Any) -> gt.BBtFloatSz0:
    """Squared spherical radius, for potentials analytic at the origin.

    A function of ``r**2`` has finite derivatives of every order at
    ``r = 0``; through `r_spherical` they are NaN from the third on.

    Potentials that are not analytic at the origin keep `r_spherical`: those
    with a cusp (Kepler, Hernquist, NFW, ...) and those whose density has an
    odd power of ``r`` in its series there (Burkert). Their higher derivatives
    at ``r = 0`` do not exist, so NaN is the right answer for them.
    """
    xyz = u.ustrip(AllowValue, unit, xyz)
    return jnp.sum(jnp.square(xyz), axis=-1)  # type: ignore[no-any-return]


def scaled_r2(xyz: gt.BBtSz3, a: gt.BBtSz0, /) -> gt.BBtFloatSz0:
    """``(|xyz| / a)**2``, scaled before it is squared.

    In float32 SI units ``r**2`` overflows and the derivative ``1 / a**2``
    underflows; dividing ``xyz`` first keeps both in range.
    """
    return jnp.sum(jnp.square(xyz / jnp.expand_dims(a, -1)), axis=-1)  # type: ignore[no-any-return]


# ==============================================================================

RadialFn: TypeAlias = Callable[[gt.Params, gt.BBtSz0], gt.BBtSz0]


def _zero_tangent(x: Any, /) -> Any:
    """Return a zero tangent for ``x``: `float0` for an integer or bool one."""
    x = jnp.asarray(x)
    if jnp.issubdtype(x.dtype, jnp.inexact):
        return jnp.zeros_like(x)
    return np.zeros(x.shape, dtype=jax.dtypes.float0)


def with_r_derivative(
    f: RadialFn,
    df: RadialFn,
    /,
    contract: Callable[[Any, Any], Any] = jnp.multiply,
) -> RadialFn:
    """``f(p, r)`` as a `jax.custom_jvp` whose ``r``-derivative is ``df(p, r)``.

    The tangent is ``contract(df(p, r), r_dot)``: a product for a scalar
    ``r``, a dot product over the last axis when ``r`` is a position and
    ``df`` the gradient. The ``p``-derivative is autodiff of ``f``, skipped
    when ``p`` carries no tangent -- which is every position derivative.
    """
    f_jvp = jax.custom_jvp(f)

    def is_zero(x: Any) -> bool:
        # float0 is the tangent of an integer or bool primal: zero as well.
        return isinstance(x, SymbolicZero) or (
            getattr(x, "dtype", None) == jax.dtypes.float0
        )

    @ft.partial(f_jvp.defjvp, symbolic_zeros=True)
    def _(primals: tuple[Any, Any], tangents: tuple[Any, Any]) -> tuple[Any, Any]:
        (p, r), (p_dot, r_dot) = primals, tangents
        # The wrapped function, not `f`: a higher derivative differentiates
        # this rule, and must again reach `df` rather than autodiff of `f`.
        out = f_jvp(p, r)
        tangent = jnp.zeros_like(out)
        if not all(map(is_zero, jax.tree.leaves(p_dot, is_leaf=is_zero))):
            p_dot = jax.tree.map(
                lambda d, x: _zero_tangent(x) if is_zero(d) else d,
                p_dot,
                p,
                is_leaf=is_zero,
            )
            # Plain autodiff of `f`: an r-derivative taken *after* this p one
            # does not go through `df`. The usual order (r first) does.
            tangent = jax.jvp(lambda q: f(q, r), (p,), (p_dot,))[1]
        if not is_zero(r_dot):
            tangent = tangent + contract(df(p, r), r_dot)
        return out, tangent

    return f_jvp


def shell_d2phi_dr2(mass_enclosed: RadialFn, dmass_dr: RadialFn, /) -> RadialFn:
    r"""$\Phi'' = G M'/r^2 - 2GM/r^3$; no $r_s^3$, $r^3$ (float32 SI overflow)."""

    def d2phi(p: gt.Params, r: gt.BBtSz0) -> gt.BBtSz0:
        G = p["G"]
        return (G * dmass_dr(p, r) / r - 2 * G * mass_enclosed(p, r) / r / r) / r

    return d2phi


def shell_dphi_dr(mass_enclosed: RadialFn, dmass_dr: RadialFn, /) -> RadialFn:
    r"""$\Phi'(r) = G M(r) / r^2$, as a `jax.custom_jvp` with an exact derivative.

    Its ``r``-derivative is $\Phi''(r) = G M'(r)/r^2 - 2 G M(r)/r^3$ rather than
    autodiff of ``mass_enclosed``, so a gradient built on it linearizes to the
    exact Hessian. See `radial_derivatives`, which gives a potential this as
    its own derivative.
    """
    d2phi = shell_d2phi_dr2(mass_enclosed, dmass_dr)
    return with_r_derivative(lambda p, r: p["G"] * mass_enclosed(p, r) / r / r, d2phi)


def radial_derivatives(
    mass_enclosed: RadialFn, dmass_dr: RadialFn, /
) -> Callable[[RadialFn], RadialFn]:
    r"""Give a spherical ``potential(p, r)`` cancellation-free ``r``-derivatives.

    Autodiff differentiates a closed form term by term, and the terms of the
    derivative can cancel where the closed form itself does not: NFW's
    $\ln(1+x)/x$ is accurate, but its autodiff derivative
    $1/(x(1+x)) - \ln(1+x)/x^2$ loses every digit as $x \to 0$. This
    decorator replaces the ``r``-derivatives with the ones Newton's shell
    theorem gives,

    .. math::

        \Phi'(r) = \frac{G M(r)}{r^2}, \qquad
        \Phi''(r) = \frac{G M'(r)}{r^2} - \frac{2 G M(r)}{r^3},

    through two nested `jax.custom_jvp`, so `jax.grad`, `jax.hessian` and
    `jax.linearize` of anything built on ``potential`` are as accurate as
    ``mass_enclosed`` and ``dmass_dr`` (both ``(p, r) -> array``, with
    ``p["G"]`` the gravitational constant). ``dmass_dr`` is $4\pi r^2\rho$,
    taken rather than $\rho$ because it needs no $r_s^3$, which overflows
    float32 in SI units. Each division by $r$ is separate for the same reason.
    Third derivatives are autodiff of $\Phi''$.
    """
    dphi = shell_dphi_dr(mass_enclosed, dmass_dr)

    def decorator(potential: RadialFn) -> RadialFn:
        return ft.wraps(potential)(with_r_derivative(potential, dphi))

    return decorator


_POLE_BAND: Final = 0.5
"""Half-width of the band around ``b + m == 0`` whose one term `_tail_zw` sets
aside; `spexial`'s ``_NEAR``. At most one ``m`` falls in it."""

_EXPRL_COEFFS: Final = tuple(1.0 / math.factorial(k + 1) for k in reversed(range(18)))
"""Taylor coefficients of ``expm1(y) / y``, highest first; the first omitted
term is ``0.5^18 / 19! ~ 3e-23`` at ``|y| < 1/2``. Python floats, so Horner's
rule keeps the argument's dtype."""


def _tail_zw(a: gt.Sz0, b: gt.Sz0, w: gt.BBtSz0, w0: gt.Sz0 | float, /) -> gt.BBtSz0:
    r"""$\int_w^{w_0} u^{b-1}(1-u)^{a-1}\,du$ for $w \leq w_0 \leq 1/2$.

    Expanding $(1-u)^{a-1}$ binomially and integrating term by term,

    .. math::

        \sum_{m \geq 0} \frac{(1-a)_m}{m!} \frac{w_0^{b+m} - w^{b+m}}{b+m},

    whose terms fall off like $((a-1) w_0)^m / m!$. The term with $s = b + m$
    within `_POLE_BAND` of 0 is
    $w^s \Delta \operatorname{expm1}(s\Delta)/(s\Delta)$, $\Delta = \ln(w_0/w)$,
    by its Taylor series where $|s\Delta| < 1/2$: as the plain quotient it loses
    $\epsilon/|s\Delta|$ of itself, and its $b$-derivative $\epsilon/(s\Delta)^2$
    (up to about 1e-8 relative near $\beta = 3$ in Zhao's model).
    """
    # w = 0 (z = 1) only by underflow, at r ~ 1e154 r_s or beyond: the tiny
    # normal float keeps ln(w) finite, and the result ~ -ln(w) (b = 0) or the
    # complete beta function (b > 0) rather than NaN.
    tiny = jnp.finfo(jnp.result_type(w, float)).tiny
    w = jnp.where(w > tiny, w, tiny)
    # Unrolled in Python rather than a `jax.lax.scan`: a scan step is a
    # separate pass over the batch, so it is memory-bound and several times slower than
    # the one fused loop this compiles to.
    up = jnp.zeros_like(w)
    near_c = near_s = jnp.zeros_like(b)  # the set-aside term's c and s
    w_pow, w0_pow, c = w**b, w0**b, jnp.ones_like(a)  # c = (1-a)_m / m!
    for m in range(64):
        s = b + m
        near = jnp.abs(s) < _POLE_BAND
        direct = (w0_pow - w_pow) / jnp.where(near, 1.0, s)
        up = up + c * jnp.where(near, 0.0, direct)
        near_c = near_c + jnp.where(near, c, 0.0)
        near_s = near_s + jnp.where(near, s, 0.0)
        w_pow, w0_pow, c = w_pow * w, w0_pow * w0, c * (m + 1.0 - a) / (m + 1.0)

    # (w0^s - w^s) / s = w^s delta expm1(y) / y with y = s delta: a polynomial
    # in y near 0, so its b-derivatives are exact at s = 0, and a quotient with
    # nothing to cancel elsewhere. Not expm1(y) / y throughout: at |y| ~ 10
    # (w ~ 1e-16) its w-derivative loses about 1e-12.
    delta = jnp.log(w0) - jnp.log(w)
    y = near_s * delta
    small = jnp.abs(y) < 0.5
    y_small = jnp.where(small, y, 0.0)
    expm1_over = _EXPRL_COEFFS[0]
    for coeff in _EXPRL_COEFFS[1:]:
        expm1_over = expm1_over * y_small + coeff
    s_far = jnp.where(small, 1.0, near_s)
    near_term = jnp.where(
        small, w**near_s * delta * expm1_over, (w0**near_s - w**near_s) / s_far
    )
    return up + near_c * near_term  # type: ignore[no-any-return]


def _series_zw(a: gt.Sz0, b: gt.Sz0, z: gt.BBtSz0, w: gt.BBtSz0, /) -> gt.BBtSz0:
    r"""$B(a, b, z)$ from $z$ and $w = 1 - z$ by series, for $a \leq 8$, $b \leq 10$.

    `spexial.incomplete_beta` takes $z$ alone and forms $1 - z$ itself, so for
    $z \to 1$ it gets only the digits of $1 - z$ that $z$ can hold: for NFW's
    $z = x/(1+x)$ at $x = 10^8$, half of them. These are spexial's two series:
    for $z \leq 1/2$ the defining one (its ``_small_z``), and above its
    reflection about $t = 1/2$ (its ``_large_z``), evaluated from $w$:
    $B(a, b, z) = B(a, b, 1/2) + \int_w^{1/2} u^{b-1}(1-u)^{a-1}\,du$, the
    second term by `_tail_zw`. The terms fall off like $2^{-m}$, so 64 reach
    $10^{-19}$.
    """
    zc = jnp.where(z <= 0.5, z, 0.5)
    lower = jnp.zeros_like(zc)
    z_pow, c = jnp.ones_like(zc), jnp.ones_like(b)  # c = (1-b)_m / m!
    for m in range(64):
        lower = lower + c / (a + m) * z_pow
        z_pow, c = z_pow * zc, c * (m + 1.0 - b) / (m + 1.0)
    # spexial's `scan` needs one dtype for `a`, `b` and the argument.
    b_half = incomplete_beta(a, b, jnp.asarray(0.5, dtype=jnp.result_type(a, b, zc)))
    upper = b_half + _tail_zw(a, b, jnp.where(w < 0.5, w, 0.5), 0.5)
    return jnp.where(z <= 0.5, zc**a * lower, upper)  # type: ignore[no-any-return]


_SERIES_A_MAX: Final = 8.0
_SERIES_B_MAX: Final = 10.0
r"""The box $a \leq 8$, $b \leq 10$ where the series is good to better than
$10^{-12}$ and no slower than spexial; spexial's own limits for its series
(``_CF_A_FROM``, ``_CF_FROM``). Beyond it the error grows with $a$ and $b$."""

_SPLIT_B_MAX: Final = 0.1
r"""Below this $b$ (for $a > 8$), `_split_zw` rather than the reflection:
spexial's ``_CF_A_B_MIN``. The reflection subtracts from $B(a, b) \sim 1/b$ and
loses about $\log_{10}(1/b)$ digits, and it does not exist for $b \leq 0$."""


_CF_STEPS: Final = 64
"""Steps of `_fraction`: spexial's ``_CF_STEPS``."""


def _fraction(a: gt.BBtSz0, b: gt.BBtSz0, x: gt.BBtSz0, /) -> gt.BBtSz0:
    r"""Evaluate the DLMF 8.17.22 continued fraction for $B(a, b, x)$, per point.

    $B(a, b, x) = x^a (1-x)^b / a \cdot h$; this returns $h$, by the modified
    Lentz method in a fixed number of steps, as spexial's
    ``_continued_fraction``. It converges fast for $x \leq (a+1)/(a+b+2)$, and
    (for $b < 1 + 2/a$) up to $a/(a+2)$. A copy of spexial's, not an import: it
    unrolls the scan 16-fold, which is faster per point (spexial leaves it
    rolled, for compile time).
    """
    tiny = float(jnp.finfo(jnp.result_type(x, float)).tiny)

    def guard(v: gt.BBtSz0, /) -> gt.BBtSz0:
        return jnp.where(jnp.abs(v) < tiny, tiny, v)  # type: ignore[no-any-return]

    def step(
        carry: tuple[gt.BBtSz0, gt.BBtSz0, gt.BBtSz0], m: gt.Sz0, /
    ) -> tuple[tuple[gt.BBtSz0, gt.BBtSz0, gt.BBtSz0], None]:
        c, d, h = carry
        even = m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m))
        odd = -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0))
        for coeff in (even, odd):
            d = 1.0 / guard(1.0 + coeff * d)
            c = guard(1.0 + coeff / c)
            h = h * d * c
        return (c, d, h), None

    d = 1.0 / guard(1.0 - (a + b) * x / (a + 1.0))
    # A `scan`, unrolled 16-fold: fully unrolled in Python, XLA fused it with
    # `_tail_zw`'s loop and the gradient took many minutes to compile.
    steps = jnp.arange(1, _CF_STEPS + 1, dtype=jnp.result_type(x, float))
    (_, _, h), _ = jax.lax.scan(
        jax.checkpoint(step), (jnp.ones_like(d), d, d), steps, unroll=16
    )
    return h


def _power_t(a: gt.Sz0, z: gt.BBtSz0, w: gt.BBtSz0, /) -> gt.BBtSz0:
    r"""$t^a$ at the point $t = z$, or $t = 1 - w$ above $1/2$.

    Above $1/2$ from $w$ alone, as $\exp(a \log(1 - w))$: $z$ and $w$
    are rounded apart, so $z$ is $1 - w$ only to an ulp, and $a$ multiplies it
    (up to $5 \times 10^{-6}$ in float32 at $a = 50$). A power rather than
    ``exp(a log z)``, whose logarithm's rounding $a$ multiplies as well.
    """
    big = z > 0.5
    wb = jnp.where(big, w, 0.0)
    # XLA CPU's float64 `log1p` has a relative error up to 3e-14 near w = 0.4,
    # which $a$ multiplies; in float64 `log(1 - w)` loses nothing that matters
    # once w is not small (in float32 `1 - w` rounds at 6e-8, also times $a$).
    log_t = jnp.where(wb > 0.1, jnp.log(1.0 - wb), jnp.log1p(-wb))
    return jnp.where(big, jnp.exp(a * log_t), jnp.where(big, 0.5, z) ** a)  # type: ignore[no-any-return]


def _split_zw(a: gt.Sz0, b: gt.Sz0, z: gt.BBtSz0, w: gt.BBtSz0, /) -> gt.BBtSz0:
    r"""$B(a, b, z)$ for $a > 8$ and $b <$ `_SPLIT_B_MAX`, including $b \leq 0$.

    spexial's ``_large_a`` split, at $s = a/(a+2)$: `_fraction` up to $s$,
    and above it

    .. math::

        B(a, b, z) = B(a, b, s) + \int_w^{2/(a+2)} u^{b-1}(1-u)^{a-1}\,du,

    the second term by `_tail_zw`, whose terms fall like $2^m/m!$ here
    (reflected about $1/2$ instead they grow like $(a/2)^m/m!$ and cancel). No
    complete $B(a, b)$, so nothing cancels as $b \to 0$.
    """
    # The value does not depend on where the split sits, so it carries no
    # a-derivative (as in spexial): the two pieces' derivatives through it
    # would cancel at the size of the value.
    s = jax.lax.stop_gradient(a / (a + 2.0))
    w0 = 1.0 - s  # exactly 1 - s, as the identity needs
    upper = w < w0
    # z = 0 (r = 0) is clamped, as w is in `_tail_zw`: the term is then 0 with
    # finite derivatives, not log(0) times 0.
    tiny = jnp.finfo(jnp.result_type(z, float)).tiny
    zc = jnp.where(z > tiny, z, tiny)
    x = jnp.where(upper, s, zc)
    x1 = jnp.where(upper, w0, w)
    front = jnp.where(upper, s**a, _power_t(a, zc, w))
    lower = front * x1**b * _fraction(a, b, x) / a
    tail = _tail_zw(a, b, jnp.where(upper, w, w0), w0)
    return jnp.where(upper, lower + tail, lower)  # type: ignore[no-any-return]


def _reflected_zw(a: gt.Sz0, b: gt.Sz0, z: gt.BBtSz0, w: gt.BBtSz0, /) -> gt.BBtSz0:
    r"""$B(a, b, z)$ for $b > 0$ by `_fraction`, reflected above its switch point.

    Below $x_0 = (a+1)/(a+b+2)$ the fraction converges as it stands; above, the
    reflection $B(a, b) - B(b, a, w)$, with $a$ and $b$ swapped. One fraction
    per point, as in spexial's ``_large_b``, but the front factor
    $z^a w^b$ and the swapped fraction take $w$ itself. For small $b$,
    $B(a, b) \approx 1/b$ and $B(b, a, w)$ cancel, losing about
    $\log_{10}(1/b)$ digits; this route only sees $b \geq$ `_SPLIT_B_MAX`
    (or $b > 10$), where that is about one digit at most.
    """
    # z = 0 or w = 0 only at the ends (r = 0, or past ~1e154 r_s): clamped, as
    # in `_split_zw`.
    tiny = jnp.finfo(jnp.result_type(z, float)).tiny
    zc, wc = jnp.where(z > tiny, z, tiny), jnp.where(w > tiny, w, tiny)
    swap = z > (a + 1.0) / (a + b + 2.0)
    first = jnp.where(swap, b, a)
    h = _fraction(first, jnp.where(swap, a, b), jnp.where(swap, wc, zc))
    term = _power_t(a, zc, wc) * wc**b * h / first
    complete = incomplete_beta(a, b, jnp.ones((), jnp.result_type(z)))
    return jnp.where(swap, complete - term, term)  # type: ignore[no-any-return]


def incomplete_beta_zw(
    a: gt.Sz0, b: gt.Sz0, z: gt.BBtSz0, w: gt.BBtSz0, /
) -> gt.BBtSz0:
    r"""$B(a, b, z)$ from both $z$ and $w = 1 - z$, each to full precision.

    Needs $a > 0$ (spexial's domain).

    `spexial.incomplete_beta` takes $z$ alone and forms $1 - z$ itself, so for
    $z \to 1$ it gets only the digits of $1 - z$ that $z$ can hold: for NFW's
    $z = x/(1+x)$ at $x = 10^8$, half of them. Three routes take $w$ as well:

    - ``_series_zw``, for $a \leq 8$, $b \leq 10$. It is fast, and good to
      better than $10^{-12}$ in that box, but its alternating series lose digits
      as $a$ or $b$ grow, and for $b \lesssim -10$ it truncates.
    - ``_split_zw``, for $a > 8$ and $b <$ `_SPLIT_B_MAX`, including $b \leq 0$
      (where the complete beta function diverges and a reflection is not
      possible).
    - ``_reflected_zw``, for the rest ($b > 10$, or $a > 8$ with
      $b \geq$ `_SPLIT_B_MAX`).

    The last two run a continued fraction per point and are up to about ten
    times slower than the series. In float32 `_split_zw` overflows to NaN from
    about $a = 127$, so use float64 there.
    Below that, float32 values and the $a$- and $b$-derivatives are good to
    about $2 \times 10^{-5}$ and $5 \times 10^{-5}$ on the last two routes
    (pinned by a test), where $B$ is above about $10^{-20}$, and to about
    $5 \times 10^{-4}$ on the series, whose tail sum cancels near $w = 1/2$,
    where $B$ is below the float32 maximum (above it the value is NaN).
    ``a`` and ``b`` are scalars, so the choice is a `jax.lax.switch`: only one
    route runs, also under `jax.vmap` over ``z`` and ``w``; a batched ``a`` or
    ``b`` runs every route and selects.
    """
    route = jnp.where(
        (a <= _SERIES_A_MAX) & (b <= _SERIES_B_MAX),
        0,
        jnp.where(b < _SPLIT_B_MAX, 1, 2),
    )
    return jax.lax.switch(  # type: ignore[no-any-return]
        route, [_series_zw, _split_zw, _reflected_zw], a, b, z, w
    )


# ==============================================================================


@ft.lru_cache(maxsize=128)
def _nodes_for_dtype(
    order: int, interval: tuple[float, float], dtype: Any, /
) -> tuple[Shaped[Array, "O"], Shaped[Array, "O"]]:
    """Build nodes and weights, cached on the working dtype as well.

    The dtype has to be part of the key. Without it the first caller fixed it
    for every later one: under x64 the entry held float64 arrays, and a
    float32 caller got float64 back -- while the same call at an uncached
    order correctly gave float32. Same function, same config, two dtypes,
    decided by call order. That is what made float32 tests pass alone and
    fail in a file, since JAX then warns about truncation and
    ``filterwarnings = ["error"]`` turns the warning into a failure.

    Keying on it costs one extra `leggauss` per order per dtype, and there
    are only two dtypes.
    """
    x, w = np.polynomial.legendre.leggauss(order)

    # The affine map is not value-neutral, so the identity case is skipped.
    a, b = interval
    if (a, b) != (-1.0, 1.0):
        half = 0.5 * (b - a)
        x, w = half * (x + 1) + a, half * w

    # These are constants, so they must not capture whatever jit trace
    # happens to call for them first.
    with jax.ensure_compile_time_eval():
        return jnp.asarray(x, dtype=dtype), jnp.asarray(w, dtype=dtype)


def gauss_legendre_nodes(
    order: int, interval: tuple[float, float] = (0.0, 1.0), /
) -> tuple[Shaped[Array, "O"], Shaped[Array, "O"]]:
    """Gauss-Legendre nodes & weights, mapped onto ``interval``.

    The nodes and weights are constants, so they are cached: computing them
    (`numpy.polynomial.legendre.leggauss`) costs ~0.6 ms at order 50, which is
    a significant fraction of the construction time of a potential that
    integrates.

    Examples
    --------
    >>> from galax.potential._src.utils import gauss_legendre_nodes

    >>> x, w = gauss_legendre_nodes(3, (-1.0, 1.0))
    >>> x
    Array([-0.77459667,  0.        ,  0.77459667], dtype=float64)
    >>> w
    Array([0.55555556, 0.88888889, 0.55555556], dtype=float64)

    The reference interval is exact: the affine map is skipped entirely, since
    e.g. ``(x + 1) - 1`` perturbs every node by an ulp.

    >>> import numpy as np
    >>> np.array_equal(x, np.polynomial.legendre.leggauss(3)[0])
    True

    """
    return _nodes_for_dtype(order, interval, canonicalize_dtype(float))


def gauss_legendre(
    f: Callable[
        [Shaped[Array, "N"]],
        Shaped[Array, "N *batch"] | Shaped[u.AbstractQuantity, "N *batch"],
    ],
    order: int,
    /,
    *,
    interval: tuple[float, float] = (0.0, 1.0),
    dtype: Any = float,
) -> Shaped[Array, "*batch"] | Shaped[u.AbstractQuantity, "*batch"]:
    """Integrate ``f`` over ``interval`` by Gauss-Legendre quadrature.

    ``f`` maps the ``(N,)`` nodes to ``(N, *batch)``; the sum is over the node
    axis, giving ``(*batch,)``. The nodes and weights are in ``dtype``, which
    callers pass as a floating dtype: an integer one would cast the nodes to
    integers.

    This is deliberately not `jax.jit`-ed: ``f`` would have to be static, and a
    freshly-built closure -- which is what every caller passes -- then misses
    the cache on every call. Callers jit their own enclosing function instead.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> from galax.potential._src.utils import gauss_legendre

    >>> gauss_legendre(lambda x: x**2, 10).round(12)
    Array(0.33333333, dtype=float64)

    >>> gauss_legendre(jnp.sin, 10, interval=(0.0, jnp.pi)).round(12)
    Array(2., dtype=float64)

    """
    x, w = _nodes_for_dtype(
        order, (float(interval[0]), float(interval[1])), canonicalize_dtype(dtype)
    )
    y = f(x)
    w = w.reshape(w.shape + (1,) * (y.ndim - 1))
    return jnp.sum(y * w, axis=0)


_FAR: Final = 10.0
"""`chandrasekhar_integral` moves its nodes beyond this many scale radii."""


def chandrasekhar_integral(
    f: Callable[[Array], Array],
    xyz: Shaped[Array, "*batch 3"],
    q1: Shaped[Array, ""],
    q2: Shaped[Array, ""],
    order: int,
    /,
    *,
    scale: Shaped[Array, ""],
    support: float | None = None,
    adaptive_nodes: bool = False,
) -> Shaped[Array, "*batch"]:
    r"""Chandrasekhar's ellipsoid integral by Gauss-Legendre quadrature.

    .. math::

        \int_0^1 \frac{f(w(s))}
            {\sqrt{\left[(q_1^2 - 1) s^2 + 1\right]
                   \left[(q_2^2 - 1) s^2 + 1\right]}} \, ds,
        \qquad
        w(s) = s^2 \left[x^2 + \frac{y^2}{1 + (q_1^2 - 1) s^2}
            + \frac{z^2}{1 + (q_2^2 - 1) s^2}\right],

    where :math:`w(s)` is a squared radius with the units of the length squared
    (the units of ``xyz`` squared), so ``f`` forms the dimensionless radius from
    it in the way it chooses, e.g. by dividing by a squared scale radius.
    The positions may carry leading batch axes.

    At :math:`r = a\, \mathrm{scale}` with :math:`a \gg 1` the integrand
    changes on :math:`s \sim 1 / a`, which a fixed order cannot resolve. With
    ``adaptive_nodes=False`` the plain rule is used anyway. With
    ``adaptive_nodes=True`` the nodes move with :math:`a`, in one of two ways.

    If ``support`` is given, it is the dimensionless radius
    :math:`\xi / \mathrm{scale}` beyond which ``f`` is negligible in the working
    precision. The integral then stops at
    :math:`s_{\max} = \min(1, \mathrm{support} \cdot \max(1, q_1, q_2) / a)`,
    as :math:`\xi(s) \ge s\, r / \max(1, q_1, q_2)`, and the nodes are scaled
    onto :math:`[0, s_{\max}]`. Where :math:`s_{\max} = 1` the nodes are those
    of the plain rule.

    Without ``support`` the plain rule is kept up to ``_FAR = 10`` times
    ``scale``, and beyond it the nodes :math:`u \in [0, 1]` are moved by

    .. math::

        s = \frac{\exp(L\, h(u)) - 1}{b}, \qquad
        h(u) = u + \beta u (1 - u), \qquad L = \ln(1 + b),

    with :math:`b = a - 10` and :math:`\beta = b / (1 + b)`. It is log-uniform
    in :math:`s` above :math:`1 / b`, which resolves :math:`s \sim 1 / a`, and
    :math:`h` keeps nodes near :math:`s = 1`, where :math:`1 / \sqrt{f_1 f_2}`
    peaks with a width :math:`\sim q^2` for a strongly flattened model. The map
    tends to :math:`s = u` as :math:`b \to 0`. :math:`1 - s` is formed
    directly, so that :math:`f_i = q_i^2 + (1 - q_i^2)(1 - s^2)` does not
    cancel near :math:`s = 1`.

    Either way the nodes do not depend on the position under differentiation.
    The map covers all of :math:`[0, 1]`, so moving its nodes leaves the
    integral unchanged, and the cut drops only the part beyond ``support``,
    which ``f`` makes negligible.
    """
    # The node axis comes first: (N, 1, ..., 1) against the batch of `xyz`.
    batchdims = xyz.ndim - 1
    x2, y2, z2 = xyz[..., 0] ** 2, xyz[..., 1] ** 2, xyz[..., 2] ** 2

    def plain(s: Array, /) -> tuple[Array, Array, Array]:
        """s^2, f1 and f2 at the nodes s, as the plain rule forms them."""
        s2 = s**2
        return s2, (q1**2 - 1) * s2 + 1, (q2**2 - 1) * s2 + 1

    def kernel(s2: Array, f1: Array, f2: Array, /) -> Array:
        return f(s2 * (x2 + y2 / f1 + z2 / f2)) / jnp.sqrt(f1 * f2)  # type: ignore[no-any-return]

    smax = 1.0  # the plain rule: x * 1.0 is exact
    if adaptive_nodes:
        # r / scale, which sets the nodes; they are not differentiated.
        a = jax.lax.stop_gradient(jnp.sqrt(x2 + y2 + z2) / scale)
        if support is not None:
            qmax = jnp.maximum(1.0, jnp.maximum(q1, q2))
            smax = jax.lax.stop_gradient(jnp.minimum(1.0, support * qmax / a))

    if adaptive_nodes and support is None:
        far = a > _FAR
        b = jnp.where(far, a - _FAR, 1.0)  # 1 is a finite stand-in where unused
        L, beta = jnp.log1p(b), b / (1 + b)

        def integrand(u: Array) -> Array:
            u = u.reshape(u.shape + (1,) * batchdims)
            v = 1 - u  # exact on the upper half of the nodes, where 1 - s is small
            h, g = u + beta * u * v, v * (1 - beta * u)  # h(u) and 1 - h(u)
            # e = exp(L h) - 1 and e1 = exp(L (1 - h)) - 1 with one expm1: as
            # (1 + e)(1 + e1) = 1 + b, each half of the nodes gets the other
            # one without cancellation.
            lower = u < 0.5
            E = jnp.expm1(L * jnp.where(lower, h, g))
            other = (b - E) / (1 + E)
            e, e1 = jnp.where(lower, E, other), jnp.where(lower, other, E)
            t = (1 + e) * e1 / b  # 1 - s
            x = t * (2 - t)  # 1 - s^2
            s2, f1, f2 = plain(u)
            s2 = jnp.where(far, (e / b) ** 2, s2)
            f1 = jnp.where(far, q1**2 + (1 - q1**2) * x, f1)
            f2 = jnp.where(far, q2**2 + (1 - q2**2) * x, f2)
            out = kernel(s2, f1, f2)
            jac = (1 + e) * L / b * (1 + beta * (v - u))
            return jnp.where(far, jac * out, out)  # type: ignore[no-any-return]

    else:

        def integrand(u: Array) -> Array:
            u = u.reshape(u.shape + (1,) * batchdims)
            return smax * kernel(*plain(u * smax))

    # An integer position is promoted to the default float, as in the classes.
    return gauss_legendre(integrand, order, dtype=jnp.result_type(xyz.dtype, float))


# ==============================================================================

coord_dispatcher = Dispatcher(warn_redefinition=True)


@coord_dispatcher.abstract
def parse_to_xyz_t(
    to_frame: cxf.AbstractReferenceFrame | None, *args: Any, **kwargs: Any
) -> tuple[Any, Any]:  # pos, time
    """Parse input arguments to position & time.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import coordinax as cx
    >>> import galax.coordinates as gc
    >>> from galax.potential._src.utils import parse_to_xyz_t

    - `jax.Array`-like:

    >>> xyz = [1, 0, 0]
    >>> t = 0
    >>> parse_to_xyz_t(None, xyz, t, dtype=float)
    (Array([1., 0., 0.], dtype=float64),
     Array(0., dtype=float64))

    ``t=None`` is the default time, ``t=0``:

    >>> parse_to_xyz_t(None, xyz, None, dtype=float)
    (Array([1., 0., 0.], dtype=float64),
     Array(0., dtype=float64))

    - `jax.Array`:

    >>> xyz = jnp.array([1, 0, 0])
    >>> t = jnp.array(0)
    >>> parse_to_xyz_t(None, xyz, t, dtype=float)
    (Array([1., 0., 0.], dtype=float64),
     Array(0., dtype=float64))

    >>> txyz = jnp.array([0, 1, 0, 0])
    >>> parse_to_xyz_t(None, txyz, dtype=float)
    (Array([1., 0., 0.], dtype=float64),
     Array(0., dtype=float64))

    >>> parse_to_xyz_t(None, txyz, t, dtype=float)
    (Array([1., 0., 0.], dtype=float64),
     Array(0., dtype=float64))

    - `unxt.Quantity`:

    >>> q = u.Q([1, 0, 0], "kpc")
    >>> t = u.Q(1, "Gyr")
    >>> parse_to_xyz_t(None, q, t)
    (Q([1, 0, 0], 'kpc'), Q(1, 'Gyr'))

    >>> parse_to_xyz_t(None, q, t, ustrip=u.unitsystems.galactic)
    (Array([1, 0, 0], dtype=int64),
     Array(1000., dtype=float64, weak_type=True))

    >>> parse_to_xyz_t(None, q, None)
    (Q([1, 0, 0], 'kpc'), Q(0., 'Myr'))

    >>> tq = u.Q([0, 1, 0, 0], "kpc")
    >>> parse_to_xyz_t(None, tq)
    (Q([1, 0, 0], 'kpc'), Q(0., 'kpc s / m'))

    >>> parse_to_xyz_t(None, tq, u.Q(0, "Gyr"))
    (Q([1, 0, 0], 'kpc'), Q(0., 'kpc s / m'))

    - `coordinax.AbstractVector` objects:

    >>> q = cx.vecs.CartesianPos3D.from_([1, 0, 0], "kpc")
    >>> parse_to_xyz_t(None, q, t)
    (Q([1, 0, 0], 'kpc'), Q(1, 'Gyr'))

    >>> parse_to_xyz_t(None, q, t, ustrip=u.unitsystems.galactic)
    (Array([1, 0, 0], dtype=int64),
     Array(1000., dtype=float64, weak_type=True))

    >>> tq = cx.vecs.FourVector(q=q, t=t)
    >>> parse_to_xyz_t(None, tq)
    (Q([1, 0, 0], 'kpc'), Q(1, 'Gyr'))

    >>> parse_to_xyz_t(None, tq, t)
    (Q([1, 0, 0], 'kpc'), Q(1, 'Gyr'))

    - `coordinax.KinematicSpace` objects:

    >>> space = cx.KinematicSpace(length=q)
    >>> parse_to_xyz_t(None, space, t)
    (Q([1, 0, 0], 'kpc'), Q(1, 'Gyr'))

    >>> parse_to_xyz_t(None, space, t, ustrip=u.unitsystems.galactic)
    (Array([1, 0, 0], dtype=int64),
     Array(1000., dtype=float64, weak_type=True))

    >>> space = cx.KinematicSpace(length=tq)
    >>> parse_to_xyz_t(None, space)
    (Q([1, 0, 0], 'kpc'), Q(1, 'Gyr'))

    >>> parse_to_xyz_t(None, space, t)
    (Q([1, 0, 0], 'kpc'), Q(1, 'Gyr'))

    - `coordinax.AbstractCoordinate` objects:

    >>> coord = cx.Coordinate(cx.KinematicSpace(length=q),
    ...                       frame=gc.frames.simulation_frame)
    >>> parse_to_xyz_t(None, coord, t)
    (Q([1, 0, 0], 'kpc'), Q(1, 'Gyr'))

    >>> parse_to_xyz_t(None, coord, t, ustrip=u.unitsystems.galactic)
    (Array([1, 0, 0], dtype=int64),
     Array(1000., dtype=float64, weak_type=True))

    >>> coord = cx.Coordinate(cx.KinematicSpace(length=tq),
    ...                       frame=gc.frames.simulation_frame)
    >>> parse_to_xyz_t(None, coord)
    (Q([1, 0, 0], 'kpc'), Q(1, 'Gyr'))

    >>> parse_to_xyz_t(None, coord, t)
    (Q([1, 0, 0], 'kpc'), Q(1, 'Gyr'))

    - `galax.coordinates.PhaseSpacePosition` objects:

    >>> p = cx.vecs.CartesianVel3D.from_([0, 0, 0], "km/s")
    >>> w = gc.PhaseSpacePosition(q=q, p=p)
    >>> parse_to_xyz_t(None, w, t)
    (Q([1, 0, 0], 'kpc'), Q(1, 'Gyr'))

    >>> parse_to_xyz_t(None, w, t, ustrip=u.unitsystems.galactic)
    (Array([1, 0, 0], dtype=int64),
     Array(1000., dtype=float64, weak_type=True))

    - `galax.coordinates.PhaseSpaceCoordinate` objects:

    >>> wt = gc.PhaseSpaceCoordinate(q=q, p=p, t=t)

    >>> parse_to_xyz_t(None, wt)
    (Q([1, 0, 0], 'kpc'), Q(1, 'Gyr'))

    >>> parse_to_xyz_t(None, wt, ustrip=u.unitsystems.galactic)
    (Array([1, 0, 0], dtype=int64),
     Array(1000., dtype=float64, weak_type=True))

    >>> parse_to_xyz_t(None, wt, t)
    (Q([1, 0, 0], 'kpc'), Q(1, 'Gyr'))

    """


@coord_dispatcher
def parse_to_xyz_t(
    to_frame: cxf.AbstractReferenceFrame | None,
    xyz: gt.XYZArrayLike,
    t: gt.BBtLikeSz0 | None,  # TODO: consider also "*#batch 1"
    /,
    *,
    dtype: Any = None,
    ustrip: OptUSys = None,  # noqa: ARG001
) -> tuple[gt.BBtSz3, gt.BBtSz0]:
    """Parse input arguments to position & time.

    ``t=None`` means the default time, ``t=0``.
    """
    # Process the input arguments into arrays
    xyz = _asarray(xyz, dtype)
    t = _asarray(0.0 if t is None else t, dtype)

    # The coordinates are assumed to be in the simulation frame and may need to
    # be transformed to the target frame.
    if to_frame is not None:
        op = cxf.frame_transform_op(gc.frames.simulation_frame, to_frame)
        xyz, t = op(xyz, t)

    return xyz, t


@coord_dispatcher
def parse_to_xyz_t(
    to_frame: cxf.AbstractReferenceFrame | None,
    txyz: gt.BBtLikeSz4,  # Cartesian, in the reference frame
    /,
    *,
    dtype: Any = None,
    ustrip: OptUSys = None,
) -> tuple[gt.BBtSz3, gt.BBtSz0]:
    """Parse input argument to position & time."""
    txyz = _asarray(txyz, dtype)
    return parse_to_xyz_t(
        to_frame, txyz[..., 1:4], txyz[..., 0], dtype=None, ustrip=ustrip
    )


@coord_dispatcher
def parse_to_xyz_t(
    to_frame: cxf.AbstractReferenceFrame | None,
    txyz: gt.BBtLikeSz4,  # Cartesian, in the reference frame
    t_ref: gt.BBtLikeSz0 | None,
    /,
    *,
    dtype: Any = None,
    ustrip: OptUSys = None,
) -> tuple[gt.BBtSz3, gt.BBtSz0]:
    """Parse input argument to position & time."""
    txyz = _asarray(txyz, dtype)
    t, xyz = txyz[..., 0], txyz[..., 1:4]
    t = eqx.error_if(
        t,
        t_ref is not None
        and u.ustrip(AllowValue, "", jnp.logical_not(jnp.array_equal(t_ref, t))),
        "t != txyz[..., 0], None",
    )
    return parse_to_xyz_t(to_frame, xyz, t, dtype=dtype, ustrip=ustrip)


@coord_dispatcher.multi(
    (cxf.AbstractReferenceFrame | None, gt.BBtQuSz3, gt.BBtQuSz0),
    (cxf.AbstractReferenceFrame | None, gt.BBtQuSz3, gt.BBtSz0 | float | int | None),
)
def parse_to_xyz_t(
    to_frame: cxf.AbstractReferenceFrame | None,
    xyz: gt.BBtQorVSz3,
    t: gt.BBtQorVSz0 | float | int | None,
    /,
    *,
    dtype: Any = None,
    ustrip: OptUSys = None,
) -> tuple[gt.BBtQorVSz3, gt.BBtQorVSz0]:
    """Parse input arguments to position & time.

    ``t=None`` means the default time, ``t=0``.
    """
    xyz = _asarray(xyz, dtype)
    # A Quantity so that a Quantity position keeps a Quantity time. The unit is
    # immaterial for zero.
    t = _asarray(u.Q(0.0, "Myr") if t is None else t, dtype)

    if ustrip is not None:
        xyz = u.ustrip(AllowValue, ustrip["length"], xyz)
        t = u.ustrip(AllowValue, ustrip["time"], t)

    # The coordinates are assumed to be in the simulation frame and may need to
    # be transformed to the target frame.
    if to_frame is not None:
        op = cxf.frame_transform_op(gc.frames.simulation_frame, to_frame)
        xyz, t = op(xyz, t)

    return xyz, t


@coord_dispatcher
def parse_to_xyz_t(
    to_frame: cxf.AbstractReferenceFrame | None,
    txyz: gt.BBtQuSz4,
    /,
    *,
    dtype: Any = None,
    ustrip: OptUSys = None,
) -> tuple[gt.BBtQorVSz3, gt.BBtQorVSz0]:
    """Parse input arguments to position & time."""
    ct, xyz = txyz[..., 0], txyz[..., 1:4]
    t = ct / speed_of_light
    return parse_to_xyz_t(to_frame, xyz, t, dtype=dtype, ustrip=ustrip)


@coord_dispatcher
def parse_to_xyz_t(
    to_frame: cxf.AbstractReferenceFrame | None,
    txyz: gt.BBtQuSz4,
    tref: gt.BBtQuSz0 | None,
    /,
    *,
    dtype: Any = None,
    ustrip: OptUSys = None,
) -> tuple[gt.BBtQorVSz3, gt.BBtQorVSz0]:
    """Parse input arguments to position & time."""
    ct, xyz = txyz[..., 0], txyz[..., 1:4]
    t = ct / speed_of_light
    t = eqx.error_if(
        t,
        tref is not None
        and u.ustrip(AllowValue, "", jnp.logical_not(jnp.array_equal(tref, t))),
        "t != txyz[..., 0], None",
    )
    return parse_to_xyz_t(to_frame, xyz, t, dtype=dtype, ustrip=ustrip)


@coord_dispatcher
def parse_to_xyz_t(
    to_frame: cxf.AbstractReferenceFrame | None,
    q: cx.vecs.AbstractPos3D,
    t: Any,
    /,
    *,
    dtype: Any = None,
    ustrip: OptUSys = None,
) -> tuple[gt.BBtQorVSz3, gt.BBtQorVSz0]:
    """Parse input arguments to position & time."""
    xyz = convert(q.vconvert(cx.CartesianPos3D), Quantity)
    return parse_to_xyz_t(to_frame, xyz, t, dtype=dtype, ustrip=ustrip)


@coord_dispatcher
def parse_to_xyz_t(
    to_frame: cxf.AbstractReferenceFrame | None,
    q4: cx.vecs.FourVector,
    /,
    *,
    dtype: Any = None,
    ustrip: OptUSys = None,
) -> tuple[gt.BBtQuSz3, gt.BBtQuSz0]:
    """Parse input arguments to position & time."""
    return parse_to_xyz_t(to_frame, q4.q, q4.t, dtype=dtype, ustrip=ustrip)


@coord_dispatcher
def parse_to_xyz_t(
    to_frame: cxf.AbstractReferenceFrame | None,
    q4: cx.vecs.FourVector,
    tref: gt.BBtQuSz0 | None,
    /,
    *,
    dtype: Any = None,
    ustrip: OptUSys = None,
) -> tuple[gt.BBtQuSz3, gt.BBtQuSz0]:
    """Parse input arguments to position & time."""
    t = q4.t
    t = eqx.error_if(
        t,
        tref is not None
        and u.ustrip(AllowValue, "", jnp.logical_not(jnp.array_equal(tref, t))),
        "t != q4.t, None",
    )
    return parse_to_xyz_t(to_frame, q4.q, t, dtype=dtype, ustrip=ustrip)


@coord_dispatcher
def parse_to_xyz_t(
    to_frame: cxf.AbstractReferenceFrame | None,
    space: cxv.KinematicSpace,
    /,
    *,
    dtype: Any = None,
    ustrip: OptUSys = None,
) -> tuple[gt.BBtQorVSz3, gt.BBtQorVSz0]:
    """Parse input arguments to position & time."""
    # Only a `FourVector` carries its own time. A 3D position has no method
    # here, so it fails dispatch, as a bare position without a time does.
    return parse_to_xyz_t(to_frame, space["length"], dtype=dtype, ustrip=ustrip)


@coord_dispatcher
def parse_to_xyz_t(
    to_frame: cxf.AbstractReferenceFrame | None,
    space: cxv.KinematicSpace,
    t: Any,
    /,
    *,
    dtype: Any = None,
    ustrip: OptUSys = None,
) -> tuple[gt.BBtQorVSz3, gt.BBtQorVSz0]:
    """Parse input arguments to position & time."""
    q = space["length"]

    # Case 1: 3D position; `parse_pot_to_xyz_t` decides whether `t` may be None
    if isinstance(q, cx.vecs.AbstractPos3D):
        return parse_to_xyz_t(to_frame, q, t, dtype=dtype, ustrip=ustrip)

    # Case 2: 4D position, time must be equal or None
    if isinstance(q, cx.vecs.FourVector):
        return parse_to_xyz_t(to_frame, q, t, dtype=dtype, ustrip=ustrip)

    msg = f"Unsupported position type: {type(q)}"
    raise TypeError(msg)


@coord_dispatcher
def parse_to_xyz_t(
    to_frame: cxf.AbstractReferenceFrame | None,
    coord: cxf.AbstractCoordinate,
    /,
    *,
    dtype: Any = None,
    ustrip: OptUSys = None,
) -> tuple[gt.BBtQorVSz3, gt.BBtQorVSz0]:
    """Parse input arguments to position & time."""
    # Transform to the frame
    # TODO: think about the transformation of the time
    coord = coord.to_frame(gc.frames.simulation_frame if to_frame is None else to_frame)
    # Re-dispatch on the data
    # Now that the data is in the correct frame, we can just parse the data.
    return parse_to_xyz_t(None, coord.data, dtype=dtype, ustrip=ustrip)


@coord_dispatcher
def parse_to_xyz_t(
    to_frame: cxf.AbstractReferenceFrame | None,
    coord: cxf.AbstractCoordinate,
    t: Any,
    /,
    *,
    dtype: Any = None,
    ustrip: OptUSys = None,
) -> tuple[gt.BBtQorVSz3, gt.BBtQorVSz0]:
    """Parse input arguments to position & time."""
    # Transform to the frame
    # TODO: think about the transformation of the time
    coord = coord.to_frame(gc.frames.simulation_frame if to_frame is None else to_frame)
    # Re-dispatch on the data
    # Now that the data is in the correct frame, we can just parse the data.
    return parse_to_xyz_t(None, coord.data, t, dtype=dtype, ustrip=ustrip)


@coord_dispatcher
def parse_to_xyz_t(
    to_frame: cxf.AbstractReferenceFrame | None,
    w: gc.PhaseSpacePosition,
    t: Any,
    /,
    *,
    dtype: Any = None,
    ustrip: OptUSys = None,
) -> tuple[gt.BBtQuSz3, gt.BBtQuSz0]:
    """Parse input arguments to position & time."""
    # Transform to the frame
    # TODO: think about the transformation of the time
    w = w.to_frame(gc.frames.simulation_frame if to_frame is None else to_frame)
    # Re-dispatch on the data
    # Now that the data is in the correct frame, we can just parse the data.
    return parse_to_xyz_t(None, w.q, t, dtype=dtype, ustrip=ustrip)


@coord_dispatcher
def parse_to_xyz_t(
    to_frame: cxf.AbstractReferenceFrame | None,
    wt: gc.AbstractPhaseSpaceCoordinate,
    t: Any,
    /,
    *,
    dtype: Any = None,
    ustrip: OptUSys = None,
) -> tuple[gt.BBtQuSz3, gt.BBtQuSz0]:
    """Parse input arguments to position & time."""
    # Transform to the frame
    wt = wt.to_frame(gc.frames.simulation_frame if to_frame is None else to_frame)
    # Parse `t`
    t = eqx.error_if(
        _asarray(wt.t, dtype),
        t is not None
        and u.ustrip(AllowValue, "", jnp.logical_not(jnp.array_equal(wt.t, t))),
        "t != wt.t, None",
    )
    # Re-dispatch on the data
    # Now that the data is in the correct frame, we can just parse the data.
    return parse_to_xyz_t(None, wt.q, t, dtype=dtype, ustrip=ustrip)


@coord_dispatcher
def parse_to_xyz_t(
    to_frame: cxf.AbstractReferenceFrame | None,
    wt: gc.AbstractPhaseSpaceCoordinate,
    /,
    *,
    dtype: Any = None,
    ustrip: OptUSys = None,
) -> tuple[gt.BBtQuSz3, gt.BBtQuSz0]:
    """Parse input arguments to position & time."""
    # Transform to the frame
    wt = wt.to_frame(gc.frames.simulation_frame if to_frame is None else to_frame)
    # Re-dispatch on the data
    # Now that the data is in the correct frame, we can just parse the data.
    return parse_to_xyz_t(None, wt.q, _asarray(wt.t, dtype), dtype=dtype, ustrip=ustrip)


def parse_pot_to_xyz_t(
    pot: AbstractMassModel, q: Any, /, *args: Any, **kwargs: Any
) -> tuple[Any, Any]:
    """`parse_to_xyz_t`, with a potential or density supplying the parsing context.

    Most inputs mean the same thing for every potential and density and are
    passed straight through. A `coordinax.vecs.RadialPos` is the exception: a
    radius only determines a position if the field is spherically symmetric, so
    it is resolved here, where
    `galax.potential.AbstractMassModel.spatial_symmetry` is known.

    Leaving out the time (``t=None``) is the other exception: it is allowed for
    a bare position only when the field is `galax.potential.TimeSymmetry.STATIC`,
    and the time is then 0. Inputs that carry their own time, such as a
    `coordinax.vecs.FourVector`, a
    `galax.coordinates.PhaseSpaceCoordinate` or a ``(..., 4)`` array, use it.

    Examples
    --------
    >>> import unxt as u
    >>> import coordinax as cx
    >>> import galax.potential as gp
    >>> from galax.potential._src.utils import parse_pot_to_xyz_t

    >>> r = cx.vecs.RadialPos(r=u.Q(8.0, "kpc"))
    >>> t = u.Q(0, "Gyr")

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"),
    ...                             units="galactic")
    >>> parse_pot_to_xyz_t(pot, r, t)
    (Q([8., 0., 0.], 'kpc'), Q(0., 'Gyr'))

    A radius is ambiguous for anything else:

    >>> pot = gp.MiyamotoNagaiPotential(m_tot=u.Q(1e12, "Msun"), a=u.Q(5, "kpc"),
    ...                                 b=u.Q(1, "kpc"), units="galactic")
    >>> try:
    ...     parse_pot_to_xyz_t(pot, r, t)
    ... except TypeError as e:
    ...     print(e)
    MiyamotoNagaiPotential declares symmetry 'zrotation_zreflection'; a
    RadialPos needs 'spherical'. Pass a 3D position instead, e.g.
    coordinax.vecs.SphericalPos.

    A time-dependent potential called without a time raises a `TypeError`
    (see `galax.potential.TimeSymmetry`), unless the input carries its own:

    >>> pot = gp.HernquistPotential(
    ...     m_tot=gp.params.Linear(slope=u.Q(1e9, "Msun/Gyr"),
    ...                            point_value=u.Q(1e12, "Msun")),
    ...     r_s=u.Q(5, "kpc"), units="galactic")
    >>> xyz = u.Q([8.0, 0.0, 0.0], "kpc")
    >>> parse_pot_to_xyz_t(pot, cx.vecs.FourVector(q=xyz, t=u.Q(1, "Gyr")), None)
    (Q([8., 0., 0.], 'kpc'), Q(1., 'Gyr'))

    """
    if isinstance(q, cxv.RadialPos):
        # `pot.spatial_symmetry` is a `SpatialSymmetry`: `AbstractMassModel` converts a
        # class-level string when the class is defined.
        if pot.spatial_symmetry != SpatialSymmetry.SPHERICAL:
            msg = (
                f"{type(pot).__name__} declares symmetry '{pot.spatial_symmetry}'; a "
                f"RadialPos needs '{SpatialSymmetry.SPHERICAL}'. Pass a 3D position "
                "instead, e.g. coordinax.vecs.SphericalPos."
            )
            raise TypeError(msg)
        q = q.vconvert(cx.CartesianPos3D)

    # A call with no time is allowed only for a static potential, which is then
    # evaluated at t = 0. Otherwise the input must carry its own time, so the
    # `None` is dropped to parse the input alone; a bare position can't be.
    no_t = (
        bool(args) and args[0] is None and pot.time_symmetry is not TimeSymmetry.STATIC
    )
    if no_t:
        args = args[1:]

    # TODO: frame
    try:
        xyz, t = parse_to_xyz_t(None, q, *args, **({"dtype": jnp.inexact} | kwargs))
    except NotFoundLookupError:
        if not no_t:
            raise
        # An input that can't be parsed even with a time raises its own error.
        parse_to_xyz_t(None, q, None, *args, **kwargs)
        msg = (
            f"{type(pot).__name__} declares time symmetry '{pot.time_symmetry}'; "
            f"a call without a time needs '{TimeSymmetry.STATIC}'. Pass the time t."
        )
        raise TypeError(msg) from None
    # A strongly typed float array in the potential or the time, such as a
    # NumPy float64 parameter, promotes the position in the kernels anyway.
    # Promote it here instead: `lax.select` and `lax.scan` in some kernels
    # reject mixed dtypes. A narrower strongly typed time is promoted too, as
    # the old cast to the default float did.
    x, tt = getattr(xyz, "value", xyz), getattr(t, "value", t)
    arrays = [x, tt, *jax.tree.leaves(pot)]
    dtype = jnp.result_type(*(a for a in arrays if eqx.is_inexact_array(a)))
    if dtype != x.dtype:
        xyz = xyz.astype(dtype)
    if eqx.is_inexact_array(tt) and tt.dtype.itemsize < dtype.itemsize:
        t = t.astype(dtype)
    return xyz, t


# ============================================================================
# Moved here from `galax.dynamics._src.utils`: `potential` is the lower
# subpackage of the two that use it, so keeping it in `dynamics` meant
# `potential` importing upward.


def _identity[T](x: T) -> T:
    return x


def _reverse[T](x: op.CanGetitem[Any, T]) -> T:
    return x[::-1]


def cond_reverse[T](pred: Bool[Array, ""], x: T) -> T:
    """Reverse `x` if `pred` is True."""
    # A comparison of two quantities is itself a dimensionless quantity under
    # unxt 2, and `jax.lax.cond` only takes a bare array.
    pred = u.ustrip(AllowValue, "", pred)
    return cast("T", jax.lax.cond(pred, _reverse, _identity, x))
