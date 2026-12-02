"""Tests for `leapfrog_scan`.

It matches the diffrax `Leapfrog` solve step for step, and its reverse-mode derivatives
match forward mode.
"""

import diffrax as dfx
import jax
import jax.numpy as jnp

import galax.fields as gf
import galax.potential as gp
from galax.dynamics._src.experimental import leapfrog_scan

POT = gp.NFWPotential(m=1e12, r_s=15.0, units="galactic")
W = jnp.array(
    [[15.0, 0.0, 10.0, 0.0, 0.17, -0.05], [30.0, -10.0, 5.0, 0.05, 0.12, 0.08]]
)
DT, N, EVERY = -1.0, 3000, 3


def acc(t, q):
    return jax.vmap(lambda x: -POT._gradient(x, t))(q)


def end_q2(x):
    """Sum of squared end positions of one body, a scalar of its initial state."""
    qs, _ = leapfrog_scan(acc, x[None, :3], x[None, 3:], 0.0, DT, N, save_every=EVERY)
    return jnp.sum(qs[-1] ** 2)


def test_matches_diffrax():
    """Same scheme as the diffrax Leapfrog; only the step-time rounding differs."""
    ts = DT * jnp.arange(N + 1)
    terms = (
        dfx.ODETerm(lambda _t, p, _a: p),
        dfx.ODETerm(lambda t, q, _a: acc(t, q)),
    )
    sol = dfx.diffeqsolve(
        terms,
        gf.Leapfrog(),
        t0=0.0,
        t1=N * DT,
        dt0=None,
        y0=(W[:, :3], W[:, 3:]),
        stepsize_controller=dfx.StepTo(ts=ts),
        saveat=dfx.SaveAt(ts=ts[EVERY::EVERY]),
        max_steps=N,
    )
    qs, ps = leapfrog_scan(acc, W[:, :3], W[:, 3:], 0.0, DT, N, save_every=EVERY)
    err = jnp.max(jnp.abs(jnp.concatenate([qs - sol.ys[0], ps - sol.ys[1]], -1)))
    assert err < 1e-9, err


def test_reverse_matches_forward():
    """Forward-over-reverse Hessian and the gradient agree with forward mode."""
    d = jnp.array([0.0, 0.0, 0.0, 1e-3, 0.0, 0.0])

    def second(y):
        return jax.jvp(lambda z: jax.jvp(end_q2, (z,), (d,))[1], (y,), (d,))[1]

    hess = jax.jit(jax.hessian(end_q2))(W[0])
    assert jnp.allclose(d @ hess @ d, jax.jit(second)(W[0]), rtol=1e-8)
    grad = jax.jit(jax.grad(end_q2))(W[0])
    assert jnp.allclose(grad @ d, jax.jvp(end_q2, (W[0],), (d,))[1], rtol=1e-10)
