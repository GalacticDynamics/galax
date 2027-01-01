"""`compute_orbit` and `evaluate_orbit` are short for `solve` of an `OrbitProblem`."""

from dataclasses import replace

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import unxt as u

import galax.coordinates as gc
import galax.integrate as gi
import galax.orbits as go
import galax.potential as gp

POT = gp.HernquistPotential(m_tot=1e12, r_s=5.0, units="galactic")
Q = u.Q(jnp.array([[8.0, 0.0, 1.0], [9.0, 1.0, 0.0]]), "kpc")
P = u.Q(jnp.array([[0.01, 0.22, 0.03], [0.0, 0.25, 0.01]]), "kpc/Myr")
TS = u.Q(jnp.linspace(0.0, 1000.0, 5), "Myr")

W0 = {
    "before ts": gc.PhaseSpaceCoordinate(q=Q, p=P, t=u.Q(-100.0, "Myr")),
    "inside ts": gc.PhaseSpaceCoordinate(q=Q, p=P, t=u.Q(300.0, "Myr")),
    "no time": gc.PhaseSpacePosition(q=Q, p=P),
}


@pytest.fixture(autouse=True)
def _clear_caches():
    """JAX keeps every compiled program, which fills the CI runner's memory."""
    yield
    jax.clear_caches()


def assert_same(a, b):
    assert eqx.tree_equal((a.q, a.p, a.t), (b.q, b.p, b.t))


@pytest.mark.parametrize("w0_time", W0)
@pytest.mark.parametrize("ts", [TS, TS[2]], ids=["times", "one time"])
@pytest.mark.parametrize(
    "solver",
    [dfx.Tsit5(), replace(gi.default_solver, solver=dfx.Tsit5())],
    ids=["scheme", "whole"],
)
def test_compute_orbit_takes_any_solver(solver, ts, w0_time):
    want = go.compute_orbit(POT, W0[w0_time], ts, solver=go.OrbitSolver(dfx.Tsit5()))
    got = go.compute_orbit(POT, W0[w0_time], ts, solver=solver)
    assert_same(got, want)
    assert got.shape == ((2, 5) if ts is TS else (2,))


@pytest.mark.parametrize("w0_time", W0)
def test_compute_orbit_is_short_for_the_problem(w0_time):
    w0 = W0[w0_time]
    got = go.compute_orbit(POT, w0, TS, dense=True)
    problem = go.OrbitProblem(POT, w0, TS[0], TS[-1])
    want = go.solve(problem, saveat=TS, dense=True)
    assert_same(got, want)
    t = u.Q(123.0, "Myr")
    assert_same(got.interpolant(t), want.interpolant(t))


def test_evaluate_orbit_takes_a_scheme():
    got = go.integrate.evaluate_orbit(POT, W0["before ts"], TS, solver=dfx.Tsit5())
    assert_same(got, go.compute_orbit(POT, W0["before ts"], TS, solver=dfx.Tsit5()))


def test_reverse_mode_needs_no_adjoint():
    end = lambda t: go.compute_orbit(POT, W0["before ts"], u.Q(t, "Myr"))
    got = jax.jacrev(lambda t: end(t).q.x.ustrip("kpc"))(50.0)
    assert jnp.allclose(got, end(50.0).p.x.ustrip("kpc/Myr"), rtol=1e-6)


def test_the_end_time_does_not_depend_on_the_start():
    """So a solve that saves only its end can share its time under `jax.vmap`."""
    f = lambda w0: go.solve(go.OrbitProblem(POT, w0, TS[0], TS[-1]))
    w0 = replace(W0["before ts"], t=u.Q(jnp.array([-100.0, -50.0]), "Myr"))
    axes = go.shared_time_out_axes(jax.eval_shape(f, w0[0]))
    orbits = jax.vmap(f, out_axes=axes)(w0)
    assert orbits.t.shape == ()
    assert orbits.q.shape == (2,)


@pytest.mark.parametrize("ts", [TS, TS[2]], ids=["times", "one time"])
def test_composite_coordinate(ts):
    """Each part holds at its own time; the parts are solved as a batch."""
    parts = {
        k: gc.PhaseSpaceCoordinate(q=Q[i : i + 1], p=P[i : i + 1], t=u.Q([t], "Myr"))
        for i, (k, t) in enumerate({"a": 0.0, "b": 50.0}.items())
    }
    got = go.compute_orbit(POT, gc.CompositePhaseSpaceCoordinate(**parts), ts)
    for i, w0 in enumerate(parts.values()):
        want = go.compute_orbit(POT, w0[0], ts)
        a, b = got[i].q.x.ustrip("kpc"), want.q.x.ustrip("kpc")
        assert jnp.allclose(a, b, atol=1e-5)
