r"""`incomplete_beta_zw` against mpmath, for large $a$ and $b$ and as $w \to 0$.

References are mpmath at 30 digits. The point under test is $(z, w)$: for
$z \leq 1/2$ it is $t = z$, above it $t = 1 - w$ with $w$ taken as exact, which
is what the function promises (the digits of $1 - z$ that $z$ cannot hold).
"""

import itertools

import jax
import mpmath as mp
import numpy as np
import pytest

import quaxed.numpy as jnp

from galax.potential._src.utils import incomplete_beta_zw

# z <= 1/2 for the first four; the rest are given by w, down to 1 - z = 1e-12.
Z_LOW = [1e-6, 0.1, 0.3, 0.5]
W_HIGH = [0.49, 0.3, 0.1, 1e-4, 1e-8, 1e-12]
AB = list(itertools.product([0.5, 8.0, 15.0, 40.0], [0.5, 10.0, 35.0, 100.0]))


def _point(z: float, w: float) -> mp.mpf:
    return mp.mpf(z) if z <= 0.5 else 1 - mp.mpf(w)


def _ref(a: float, b: float, z: float, w: float) -> float:
    return float(mp.betainc(mp.mpf(a), mp.mpf(b), 0, _point(z, w)))


def _zw(
    *, dtype: type = np.float64, zs: list[float] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(zs if zs is not None else Z_LOW + [1.0 - w for w in W_HIGH], dtype)
    w = np.asarray([1.0 - v for v in Z_LOW] + W_HIGH, dtype)
    if zs is not None:
        w = 1.0 - z
    return z, w


@pytest.mark.parametrize(("a", "b"), AB)
def test_matches_mpmath(a: float, b: float) -> None:
    """Large and small $a$, $b$, from $z = 10^{-6}$ to $w = 10^{-12}$.

    Measured relative error <= 6e-14 on this grid, a margin of 16 at 1e-12.
    The old series alone gave 3e-4 at (15, 35) and values of order 10 at
    $a = 40$.
    """
    z, w = _zw()
    got = jax.jit(incomplete_beta_zw)(jnp.asarray(a), jnp.asarray(b), z, w)
    ref = np.asarray([_ref(a, b, zi, wi) for zi, wi in zip(z, w, strict=True)])
    np.testing.assert_allclose(got, ref, rtol=1e-12)


@pytest.mark.parametrize(("a", "b"), [(1.0, 0.0), (3.0, 0.0), (2.0, -0.5), (2.0, -2.0)])
def test_nonpositive_b_matches_mpmath(a: float, b: float) -> None:
    r"""$b \leq 0$ (the pole at $w \to 0$ is a logarithm) keeps the series."""
    z, w = _zw()
    got = jax.jit(incomplete_beta_zw)(jnp.asarray(a), jnp.asarray(b), z, w)
    ref = np.asarray([_ref(a, b, zi, wi) for zi, wi in zip(z, w, strict=True)])
    np.testing.assert_allclose(got, ref, rtol=1e-12)


@pytest.mark.parametrize(
    ("a", "b"), [(8.0, 10.0), (8.0, 10.001), (8.001, 10.0), (7.999, 9.999)]
)
def test_continuous_across_the_series_box(a: float, b: float) -> None:
    """The two routes agree at their switch, a <= 8 and b <= 10."""
    z, w = _zw()
    got = jax.jit(incomplete_beta_zw)(jnp.asarray(a), jnp.asarray(b), z, w)
    ref = np.asarray([_ref(a, b, zi, wi) for zi, wi in zip(z, w, strict=True)])
    np.testing.assert_allclose(got, ref, rtol=1e-12)


def test_traced_a_b_and_vmap_over_z() -> None:
    """``a`` and ``b`` may be traced, and ``z``, ``w`` batched, in one jit."""
    z, w = _zw()
    f = jax.jit(jax.vmap(incomplete_beta_zw, in_axes=(None, None, 0, 0)))
    for a, b in [(3.0, 2.0), (15.0, 35.0)]:  # series route, then the reflection
        ref = np.asarray([_ref(a, b, zi, wi) for zi, wi in zip(z, w, strict=True)])
        np.testing.assert_allclose(
            f(jnp.asarray(a), jnp.asarray(b), z, w), ref, rtol=1e-12
        )


def test_batched_a_b_runs_both_routes() -> None:
    """A batched ``a`` or ``b`` runs both routes.

    The `lax.cond` becomes a select: values and
    gradients of every lane must still be right, with none of them NaN.
    """
    z, w = _zw(zs=[0.2, 0.7])
    a = jnp.asarray([3.0, 15.0, 2.0, 15.0])
    b = jnp.asarray([2.0, 35.0, -0.5, 0.5])
    f = jax.vmap(incomplete_beta_zw, in_axes=(0, 0, None, None))
    got = f(a, b, z[0], w[0])
    ref = [
        _ref(ai, bi, z[0], w[0]) for ai, bi in zip(a.tolist(), b.tolist(), strict=True)
    ]
    np.testing.assert_allclose(got, ref, rtol=1e-12)

    grads = jax.vmap(
        jax.grad(incomplete_beta_zw, argnums=(0, 1)), in_axes=(0, 0, None, None)
    )(a, b, z[1], w[1])
    assert np.all(np.isfinite(np.asarray(grads)))


@pytest.mark.parametrize(("a", "b"), [(3.0, 2.0), (15.0, 35.0), (2.0, -0.5)])
@pytest.mark.parametrize("zv", [0.1, 0.9])
def test_derivatives_match_mpmath(a: float, b: float, zv: float) -> None:
    """``jax.grad`` along $w = 1 - z$, and in $a$ and $b$, against mpmath.

    d/dz is the integrand; d/da and d/db by `mpmath.diff`. Measured error
    <= 1e-11 here (z, a, b alike); asserted at 1e-8.
    """
    t = mp.mpf(zv)
    z = jnp.asarray(zv)

    def f(a_, b_, z_):
        return incomplete_beta_zw(a_, b_, z_, 1.0 - z_)

    da, db, dz = jax.grad(f, argnums=(0, 1, 2))(jnp.asarray(a), jnp.asarray(b), z)
    aa, bb = mp.mpf(a), mp.mpf(b)
    ref_z = float(t ** (aa - 1) * (1 - t) ** (bb - 1))
    ref_a = float(mp.diff(lambda x: mp.betainc(x, bb, 0, t), aa))
    ref_b = float(mp.diff(lambda x: mp.betainc(aa, x, 0, t), bb))
    np.testing.assert_allclose([dz, da, db], [ref_z, ref_a, ref_b], rtol=1e-8)


@pytest.mark.parametrize(("a", "b"), [(3.0, 2.0), (6.0, 12.0), (15.0, 35.0)])
def test_float32_is_float32_and_accurate(a: float, b: float) -> None:
    """float32 in, float32 out, to a few ulp of float32 at large $a$, $b$.

    Measured relative error <= 3e-6 over the grid; asserted at 1e-5.
    """
    z, w = _zw(dtype=np.float32)
    got = jax.jit(incomplete_beta_zw)(
        jnp.asarray(a, dtype=jnp.float32), jnp.asarray(b, dtype=jnp.float32), z, w
    )
    assert got.dtype == jnp.float32
    ref = np.asarray(
        [_ref(a, b, float(zi), float(wi)) for zi, wi in zip(z, w, strict=True)]
    )
    # atol: B(15, 35, 1e-6) ~ 1e-92 underflows float32, as it must.
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-30)
