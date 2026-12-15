r"""Radial representation of the multipole coefficient profiles.

Profiles are stored as knot values plus knot derivatives with respect to
:math:`\log r`, not as a fitted spline object, so a `ParameterField` can carry
them as ordinary arrays that may vary with time while keeping C2 accuracy.
Evaluation applies the cubic Hermite basis to those arrays.
"""

__all__: tuple[str, ...] = ()

from jaxtyping import Array, Float

import interpax
import jax

import quaxed.numpy as jnp


def fit_log_spline(
    log_r: Float[Array, "n_r"], values: Float[Array, "n_r *rest"], /
) -> Float[Array, "n_r *rest"]:
    r"""Knot derivatives of the cubic spline through ``values``.

    Batched over every trailing axis. With `eval_log_spline` this reproduces
    ``interpax.CubicSpline(..., bc_type="not-a-knot")`` exactly.

    The end condition is load-bearing. A natural one sets the boundary second
    log-derivative to zero by fiat, and a power-law fit to the boundary data
    reads that derivative back out as its exponent -- so the fitted exponent
    would be a property of the end condition rather than of the profile. On a
    Hernquist monopole the boundary derivative is wrong by 1.5e-3 under a
    natural condition against 1.5e-8 under not-a-knot, and that error is a
    floor set by the condition, not a discretization error that ``n_r``
    reduces.

    `interpax` solves the tridiagonal system with
    `jax.lax.linalg.tridiagonal_solve` from 0.3.16 on, so this also works
    inside `jax.shard_map` when the values vary over a mapped axis while the
    knots do not -- for example a potential built per particle from a traced
    density. Older versions solved through `lineax` and failed there.
    """
    return interpax.approx_df(log_r, values, "cubic2", 0, bc_type="not-a-knot")  # type: ignore[no-any-return]


def eval_log_spline(
    log_r: Float[Array, "n_r"],
    values: Float[Array, "n_r *rest"],
    derivs: Float[Array, "n_r *rest"],
    log_rq: Float[Array, "*batch"],
    /,
) -> Float[Array, "..."]:
    r"""Evaluate the spline defined by knot values and derivatives.

    Outside the knot range the edge cubic continues: the interval index is
    clamped, the local coordinate is not.

    The Hermite basis is applied directly rather than through
    `interpax.CubicHermiteSpline`, whose object path costs ~13x more per call
    at a single query point, and this runs inside a `diffrax` scan body.
    Knots need not be uniform, hence `searchsorted`.
    """
    idx, ((w00, w10), (w01, w11)) = _hermite_weights(log_r, log_rq, 2)
    # Broadcast the (*batch,) basis factors against the (*batch, *rest) knots.
    trailing = (1,) * (values.ndim - 1)

    def rs(a: Array) -> Array:
        return a.reshape((*a.shape, *trailing))

    return (
        rs(w00) * values[idx]
        + rs(w10) * derivs[idx]
        + rs(w01) * values[idx + 1]
        + rs(w11) * derivs[idx + 1]
    )


def eval_log_spline_quintic(
    log_r: Float[Array, "n_r"],
    values: Float[Array, "n_r *rest"],
    derivs: Float[Array, "n_r *rest"],
    derivs2: Float[Array, "n_r *rest"],
    log_rq: Float[Array, "*batch"],
    /,
) -> Float[Array, "..."]:
    r"""`eval_log_spline`, but matching the second derivative too.

    The quintic Hermite basis: one degree-5 polynomial per interval agreeing
    with the knot value, first and second log-derivative at both ends, so the
    result is :math:`C^2` and exact for quintics in :math:`\log r` rather
    than cubics.

    This is worth having only because the second derivatives are *free*.
    `solve_poisson_profiles` gets :math:`\Phi_{lm}`, :math:`d\Phi_{lm}/d\log r` and
    :math:`d^2\Phi_{lm}/d\log r^2` from the same two radial integrals -- see
    its docstring -- so nothing extra is computed to feed this. Fitting a
    quintic *spline* instead, from values alone, would cost a solve and give
    no more accuracy than the exact derivatives already carry.

    On a Hernquist monopole over ``[0.05, 20]`` with 128 knots, interpolating
    the exact profile: 5.3e-8 for the cubic basis against 2.8e-13 here.

    Outside the knot range the edge quintic continues, as in `eval_log_spline`
    -- the interval index is clamped, the local coordinate is not. A quintic
    diverges faster than a cubic once past the end, which is why
    `eval_log_spline_asympt` clamps the query before calling this and uses the
    fitted power law beyond the grid instead.
    """
    idx, ((w00, w10, w20), (w01, w11, w21)) = _hermite_weights(log_r, log_rq, 3)
    trailing = (1,) * (values.ndim - 1)

    def rs(a: Array) -> Array:
        return a.reshape((*a.shape, *trailing))

    return (
        rs(w00) * values[idx]
        + rs(w10) * derivs[idx]
        + rs(w20) * derivs2[idx]
        + rs(w01) * values[idx + 1]
        + rs(w11) * derivs[idx + 1]
        + rs(w21) * derivs2[idx + 1]
    )


def fit_quintic_d2(
    x: Float[Array, "n"], f: Float[Array, "n *rest"], df: Float[Array, "n *rest"], /
) -> Float[Array, "n *rest"]:
    r"""Knot second derivatives of the quintic spline through values and slopes.

    agama's ``constructQuinticSpline``: the third derivative is continuous at
    the interior knots and the fourth is zero at the two ends. Batched over
    every trailing axis.
    """
    hi = 1 / jnp.diff(x)  # (n-1,)
    rest = (1,) * (f.ndim - 1)
    h = hi.reshape(-1, *rest)
    # The slope-and-value term of the right cell's condition, at its left knot,
    # and of the left cell's, at its right knot.
    right = (20 * (f[1:] - f[:-1]) * h - 12 * df[:-1] - 8 * df[1:]) * h**2
    left = (20 * (f[1:] - f[:-1]) * h - 12 * df[1:] - 8 * df[:-1]) * h**2
    zero = jnp.zeros_like(f[:1])
    rhs = jnp.concat([right, zero]) - jnp.concat([zero, left])
    rhs = rhs.at[0].set(
        (30 * (f[1] - f[0]) * h[0] - 14 * df[1] - 16 * df[0]) * h[0] ** 2
    )
    rhs = rhs.at[-1].set(
        (-30 * (f[-1] - f[-2]) * h[-1] + 14 * df[-2] + 16 * df[-1]) * h[-1] ** 2
    )
    z1 = jnp.zeros(1, dtype=hi.dtype)
    diag = 3 * (jnp.concat([hi, z1]) + jnp.concat([z1, hi]))
    lower = jnp.concat([z1, -hi]).at[-1].set(-2 * hi[-1])
    upper = jnp.concat([-hi, z1]).at[0].set(-2 * hi[0])
    b = rhs.reshape(x.shape[0], -1)
    out = jax.lax.linalg.tridiagonal_solve(lower, diag, upper, b)
    return out.reshape(f.shape)


def _hermite_weights(
    knots: Array, q: Array, k: int, /
) -> tuple[Array, tuple[tuple[Array, ...], tuple[Array, ...]]]:
    """Cell index and the cubic (``k = 2``) or quintic (``k = 3``) Hermite weights.

    The weights multiply the value and the first ``k - 1`` derivatives at the
    cell's lower and upper knot; the cell width is folded in.
    """
    i = jnp.clip(jnp.searchsorted(knots, q, side="right") - 1, 0, knots.size - 2)
    h = knots[i + 1] - knots[i]
    s = (q - knots[i]) / h
    lo: tuple[Array, ...]
    hi: tuple[Array, ...]
    if k == 2:
        s2, s3 = s**2, s**3
        lo = (2.0 * s3 - 3.0 * s2 + 1.0, (s3 - 2.0 * s2 + s) * h)
        hi = (-2.0 * s3 + 3.0 * s2, (s3 - s2) * h)
    else:
        s2 = s * s
        s3 = s2 * s
        s4 = s3 * s
        s5 = s4 * s
        h2 = h * h
        lo = (
            1.0 - 10.0 * s3 + 15.0 * s4 - 6.0 * s5,
            (s - 6.0 * s3 + 8.0 * s4 - 3.0 * s5) * h,
            (0.5 * s2 - 1.5 * s3 + 1.5 * s4 - 0.5 * s5) * h2,
        )
        hi = (
            10.0 * s3 - 15.0 * s4 + 6.0 * s5,
            (-4.0 * s3 + 7.0 * s4 - 3.0 * s5) * h,
            (0.5 * s3 - s4 + 0.5 * s5) * h2,
        )
    return i, (lo, hi)


def eval_hermite_2d(
    u: Float[Array, "n_u"],
    v: Float[Array, "n_v"],
    nodes: Float[Array, "k k n_u n_v *rest"],
    uq: Float[Array, "*batch"],
    vq: Float[Array, "*batch"],
    /,
) -> Float[Array, "..."]:
    r"""Evaluate the tensor-product Hermite patch through knot derivatives.

    ``nodes[a, b]`` holds :math:`\partial_u^a \partial_v^b f` at the knots: the
    bicubic patch for ``k = 2``, the biquintic for ``k = 3``. For ``k = 2`` with
    derivatives from `interpax.approx_df` this is
    ``interpax.interp2d(..., method="cubic", fx=, fy=, fxy=)``, written out:
    that call costs 5 to 14 times more at 1e5 points (measured for tables of 2
    to 12 basis functions and 7 to 9 harmonics on a 129 x 129 grid, values and
    gradients). Outside the knot range the edge patch continues.
    """
    k = nodes.shape[0]
    i, wu = _hermite_weights(u, uq, k)
    j, wv = _hermite_weights(v, vq, k)
    trailing = (1,) * (nodes.ndim - 4)
    out: Array | float = 0.0
    for di in (0, 1):
        for dj in (0, 1):
            corner = nodes[:, :, i + di, j + dj]  # (k, k, *batch, *rest)
            for a in range(k):
                for b in range(k):
                    w = wu[di][a] * wv[dj][b]
                    out = out + w.reshape((*w.shape, *trailing)) * corner[a, b]
    return out  # type: ignore[return-value]
