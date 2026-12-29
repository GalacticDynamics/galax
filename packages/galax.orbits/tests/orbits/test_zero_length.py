"""An orbit that starts at its first requested time has the right gradient in it."""

from dataclasses import replace

import diffrax as dfx
import jax
import jax.numpy as jnp
import pytest

import unxt as u

import galax.coordinates as gc
import galax.integrate as gi
import galax.orbits as go
import galax.potential as gp

POT = gp.HernquistPotential(m_tot=1e12, r_s=5.0, units="galactic")
FIELD = go.HamiltonianField(POT)
Q = jnp.array([8.0, 0.0, 1.0])
P = jnp.array([0.01, 0.22, 0.03])
SOLVERS = {
    "forward": go.OrbitSolver(),
    "reverse": go.OrbitSolver(adjoint=dfx.RecursiveCheckpointAdjoint()),
}
JAC = {"forward": jax.jacfwd, "reverse": jax.jacrev}


def rate(q, p):
    dq, dp = FIELD(0.0, (q, p), None)
    return jnp.concat([dq, dp], axis=-1)


def central(f, x, h=1e-3):
    return (f(x + h) - f(x - h)) / (2 * h)


@pytest.mark.parametrize("mode", SOLVERS)
@pytest.mark.parametrize("what", ["ts[0]", "w0.t", "both", "one time"])
def test_compute_orbit_from_its_own_time(mode, what):
    """``w0.t == ts[0]``: each time on its own, both, and only one requested."""

    def f(s, solver=SOLVERS[mode]):
        t_w = s if what in ("w0.t", "both") else 0.0
        first = s if what != "w0.t" else 0.0
        ts = [first] if what == "one time" else [first, 100.0]
        w0 = gc.PhaseSpaceCoordinate(
            q=u.Q(Q, "kpc"), p=u.Q(P, "kpc/Myr"), t=u.Q(t_w, "Myr")
        )
        ts = jnp.stack([jnp.asarray(t, float) for t in ts])
        o = go.compute_orbit(POT, w0, ts, solver=solver)
        return o.q.y.ustrip("kpc").ravel()[-1]

    got = JAC[mode](f)(0.0)
    assert jnp.allclose(got, central(f, 0.0), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("mode", SOLVERS)
@pytest.mark.parametrize("scheme", [dfx.Dopri8(), gi.Leapfrog()])
def test_batch_with_one_orbit_of_zero_length(mode, scheme):
    """Each orbit of a batch with its own times gets its own correction."""
    solver = replace(SOLVERS[mode], solver=scheme)
    if isinstance(scheme, gi.Leapfrog):
        solver = replace(
            solver,
            stepsize_controller=dfx.PIDController(rtol=1e-7, atol=1e-7),
            solver=gi.Leapfrog(error_estimate=True),
        )
    q = jnp.stack([Q, 1.1 * Q, 1.2 * Q])
    p = jnp.stack([P, P, 0.9 * P])
    t0 = jnp.array([0.0, 0.0, 5.0])

    def f(t1):
        y = solver.solve(FIELD, (q, p), t0, t1).ys
        return jnp.concat(y, axis=-1)[:, 0]

    J = JAC[mode](f)(jnp.array([0.0, 5.0, 5.0]))  # (3, 6, 3)
    got = J[jnp.arange(3), :, jnp.arange(3)]
    assert jnp.allclose(got[0], rate(q[0], p[0]), rtol=1e-10)
    assert jnp.allclose(got[2], rate(q[2], p[2]), rtol=1e-10)
    assert jnp.count_nonzero(got[1]) == 6
    assert jnp.allclose(J.sum(-1), got)  # no orbit depends on another's time


@pytest.mark.parametrize("mode", SOLVERS)
def test_batch_solved_as_one_system(mode):
    """Shared times: every orbit moves with them, at every saved time."""
    q, p = jnp.stack([Q, 1.1 * Q]), jnp.stack([P, P])

    def f(t1):
        y = SOLVERS[mode].solve(FIELD, (q, p), 0.0, t1, saveat=t1 * jnp.ones(2)).ys
        return jnp.concat(y, axis=-1)

    assert jnp.allclose(JAC[mode](f)(0.0), rate(q, p)[:, None], rtol=1e-10)


@pytest.mark.parametrize("mode", SOLVERS)
def test_run_from_a_state(mode):
    solver = SOLVERS[mode]
    state = solver.init(FIELD, (Q, P), jnp.array(0.0), None)
    f = lambda t1: jnp.concat(solver.run(FIELD, state, t1, None).y)
    assert jnp.allclose(JAC[mode](f)(0.0), rate(Q, P), rtol=1e-10)
