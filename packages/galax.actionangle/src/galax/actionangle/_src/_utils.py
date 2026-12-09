"""Helpers for the action-angle module."""

__all__ = [
    "G_in_units",
    "chandrupatla",
    "derivs",
    "fill_masked",
    "finite_rows",
    "masked_span",
    "mod_2pi",
    "safe_div",
    "safe_sqrt",
    "tang",
]

import functools as ft
import operator

from collections.abc import Callable
from typing import Any, Final

import jax
import jax.numpy as jnp

_TWO_PI: Final = 2 * jnp.pi


@ft.partial(jax.jit, inline=True)
def safe_sqrt(q2: jax.Array, /) -> jax.Array:
    """Square root with a finite derivative at 0 (copy of galax.potential's)."""
    return jnp.sqrt(q2 + jnp.finfo(jnp.promote_types(q2.dtype, float)).tiny)  # type: ignore[no-untyped-call]


@ft.partial(jax.jit, inline=True)
def safe_div(a: jax.Array, b: jax.Array, /) -> jax.Array:
    """Divide `a / b`, giving 0 where `b == 0`, with a NaN-free gradient."""
    zero = b == 0
    return jnp.where(zero, 0.0, a / jnp.where(zero, 1.0, b))


def fill_masked(x: jax.Array, ok: jax.Array) -> jax.Array:
    """Replace rows where ``ok`` is False by the previous good row (else the next)."""
    i = jnp.arange(len(ok))
    prev = jax.lax.cummax(jnp.where(ok, i, -1))
    nxt = jax.lax.cummin(jnp.where(ok, i, len(ok)), reverse=True)
    idx = jnp.where(prev >= 0, prev, jnp.minimum(nxt, len(ok) - 1))
    return x[idx]


def finite_rows(*xs: jax.Array) -> jax.Array:
    """Mark the rows (leading axis) where every input is finite."""
    rows = (jnp.isfinite(x).reshape(len(x), -1).all(axis=1) for x in xs)
    return ft.reduce(operator.and_, rows)


def masked_span(x: jax.Array, mask: jax.Array) -> jax.Array:
    """``max - min`` of ``x`` along axis 0 over ``mask``; 0 where none is kept."""
    span = jnp.where(mask, x, -jnp.inf).max(axis=0) - jnp.where(mask, x, jnp.inf).min(
        axis=0
    )
    return jnp.where(mask.any(axis=0), span, 0.0)


def mod_2pi(x: jax.Array, /) -> jax.Array:
    """``x`` modulo 2 pi, in ``[0, 2 pi)``; `jnp.mod` can round up to 2 pi."""
    x = jnp.mod(x, _TWO_PI)
    return jnp.where(x >= _TWO_PI, x - _TWO_PI, x)


def G_in_units(pot: Any, /) -> Any:
    """Return the gravitational constant as a bare value in ``pot.units``."""
    usys = pot.units
    return pot.constants["G"].ustrip(
        usys["length"] ** 3 / (usys["mass"] * usys["time"] ** 2)
    )


@ft.partial(jax.jit, inline=True)
def tang(x: jax.Array, /) -> jax.Array:
    """Return the tangent part of `x`: zero in value, `dx` in derivative."""
    return x - jax.lax.stop_gradient(x)


def _best_and_converged(
    x1: jax.Array, f1: jax.Array, x2: jax.Array, f2: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Endpoint with the smaller ``|f|``, whether the lane is converged, and tl."""
    use1 = jnp.abs(f1) < jnp.abs(f2)
    xm = jnp.where(use1, x1, x2)
    fm = jnp.where(use1, f1, f2)
    width = jnp.abs(x2 - x1)
    tol = 2 * jnp.finfo(width.dtype).eps * jnp.abs(xm)  # type: ignore[no-untyped-call]
    # 2·tol ≥ width ⇔ |b - a| ≤ 4ε|x|
    return xm, (fm == 0) | (2 * tol >= width), safe_div(tol, width)


def chandrupatla(
    f: Callable[[jax.Array], jax.Array],
    a: jax.Array,
    b: jax.Array,
    fa: jax.Array,
    fb: jax.Array,
    x0: jax.Array,
    done0: jax.Array,
    n_iter: int = 16,
) -> jax.Array:
    """Fused, lane-wise Chandrupatla root finder (Scherer's form).

    ``f`` is called once per iteration on the full vector of lanes. ``x0`` is
    each lane's first trial point; ``done0`` lanes return ``x0`` unchanged. A
    lane is frozen once ``f = 0`` or ``|b - a| ≤ 4ε|x|`` and returns the
    endpoint with the smaller ``|f|``. A lane whose bracket is non-finite or
    fails the sign test, or where ``f`` returns NaN, returns NaN. An ``x0``
    not strictly inside the bracket (or NaN) is replaced by the midpoint.
    Non-finite ``f`` values (e.g. an ``±inf`` endpoint) make the
    interpolation fall back to bisection.

    The result carries no gradient (it is wrapped in `jax.lax.stop_gradient`);
    callers reattach tangents.
    """
    valid = jnp.isfinite(a) & jnp.isfinite(b) & (jnp.sign(fa) * jnp.sign(fb) <= 0)
    _, conv0, _ = _best_and_converged(a, fa, b, fb)
    t0 = safe_div(x0 - a, b - a)
    t0 = jnp.where((t0 > 0) & (t0 < 1), t0, 0.5)  # also catches a NaN x0
    init = (a, fa, b, fb, b, fb, t0, done0 | ~valid | conv0, jnp.zeros_like(done0))

    def body(_i: int, s: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        x1, f1, x2, f2, x3, f3, t, done, bad = s
        xt = x1 + t * (x2 - x1)
        f_t = f(xt)
        bad = bad | (~done & jnp.isnan(f_t))  # poisons the lane

        # Shrink the bracket to [xt, x1] or [xt, x2]; x3 is the dropped point.
        same = jnp.sign(f_t) == jnp.sign(f1)
        new = (
            xt,
            f_t,
            jnp.where(same, x2, x1),
            jnp.where(same, f2, f1),
            jnp.where(same, x1, x2),
            jnp.where(same, f1, f2),
        )
        x1, f1, x2, f2, x3, f3 = (
            jnp.where(done, o, n)
            for o, n in zip((x1, f1, x2, f2, x3, f3), new, strict=True)
        )
        _, conv, tl = _best_and_converged(x1, f1, x2, f2)

        # Inverse-quadratic step if (ξ, Φ) is in the validity region, else
        # bisection. Non-finite f's are zeroed so every ratio stays finite.
        fin = jnp.isfinite(f1) & jnp.isfinite(f2) & jnp.isfinite(f3)
        g1, g2, g3 = (jnp.where(fin, fi, 0.0) for fi in (f1, f2, f3))
        xi = safe_div(x1 - x2, x3 - x2)
        phi = safe_div(g1 - g2, g3 - g2)
        xi_in = (xi > 0) & (xi < 1)
        xi_s = jnp.where(xi_in, xi, 0.5)
        interp = fin & xi_in & (1 - jnp.sqrt(1 - xi_s) < phi) & (phi < jnp.sqrt(xi_s))
        t_iq = safe_div(g1, g2 - g1) * safe_div(g3, g2 - g3) + safe_div(
            x3 - x1, x2 - x1
        ) * safe_div(g1, g3 - g1) * safe_div(g2, g3 - g2)
        t_new = jnp.where(interp, t_iq, 0.5)
        t_new = jnp.clip(t_new, tl, 1 - tl)

        done = done | conv | bad
        return (x1, f1, x2, f2, x3, f3, jnp.where(done, t, t_new), done, bad)

    x1, f1, x2, f2, *_, bad = jax.lax.fori_loop(0, n_iter, body, init)
    best, _, _ = _best_and_converged(x1, f1, x2, f2)
    root = jnp.where(done0, x0, jnp.where(valid & ~bad, best, jnp.nan))
    return jax.lax.stop_gradient(root)


def derivs(
    f: Callable[[jax.Array], jax.Array], x: jax.Array, n: int
) -> tuple[jax.Array, ...]:
    """(f, f', ..., f^(n)) at x, by n nested `jax.jvp`s."""

    def nest(k: int) -> Callable[[jax.Array], tuple[jax.Array, ...]]:
        if k == 0:
            return lambda t: (f(t),)
        inner = nest(k - 1)

        def g(t: jax.Array) -> tuple[jax.Array, ...]:
            p, d = jax.jvp(inner, (t,), (jnp.ones_like(t),))
            return (*p, d[-1])

        return g

    return nest(n)(x)
