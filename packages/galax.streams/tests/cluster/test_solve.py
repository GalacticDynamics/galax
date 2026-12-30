"""The mass of a cluster with `galax.integrate.solve`."""

from dataclasses import replace

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
import pytest

import diffraxtra as dfxtra
import unxt as u

import galax.integrate as gi
import galax.streams.cluster as gsc

T0, T1 = u.Q(0.0, "Gyr"), u.Q(1.0, "Gyr")


def loses(mass):
    """Lose ``mass``, in Msun, in each Gyr."""
    return gsc.ConstantMassRate(u.Q(-mass, "Msun/Gyr"), units="galactic")


# Empty at 0.5 Gyr.
RATE = loses(2e4)
PROBLEM = gi.IVP(RATE, u.Q(1e4, "Msun"), T0, T1)


@pytest.mark.parametrize("m0", [1e4, 1e-4])
def test_same_numbers_as_mass_solver(m0):
    rate, m0 = loses(2 * m0), u.Q(m0, "Msun")
    saveat = u.Q(jnp.linspace(0.0, 1.0, 5), "Gyr")
    got = gi.solve(gi.IVP(rate, m0, T0, T1), saveat=saveat)
    want = gsc.MassSolver().solve(rate, m0, T0, T1, saveat=saveat)
    assert eqx.tree_equal((got.ts, got.ys, got.result), (want.ts, want.ys, want.result))


@pytest.mark.parametrize(
    "solver",
    [
        None,
        dfx.Tsit5(),
        dfxtra.DiffEqSolver(
            dfx.Dopri8(), stepsize_controller=dfx.PIDController(rtol=1e-6, atol=1e-6)
        ),
    ],
)
def test_stops_when_the_mass_runs_out(solver):
    soln = gi.solve(PROBLEM, solver)
    assert soln.result == dfx.RESULTS.event_occurred
    assert jnp.allclose(soln.ts[-1], 500.0, rtol=1e-4)  # Myr
    assert jnp.allclose(soln.ys[-1], 0.0, atol=1.0)


def test_stops_with_equal_steps():
    soln = gi.solve(PROBLEM, n_steps=7)
    assert soln.result == dfx.RESULTS.event_occurred
    assert jnp.allclose(soln.ts[-1], 500.0, rtol=1e-4)  # Myr
    assert soln.stats["num_steps"] == 4


def test_event_order():
    """The keyword, then the solver's own event, then the default one."""
    root = optx.Newton(1e-5, 1e-5, optx.rms_norm)
    at = lambda m: dfx.Event(gsc.MassBelowThreshold(u.Q(m, "Msun")), root)
    solver = replace(gsc.default_solver, event=at(5e3))
    end = lambda solver=None, **kw: gi.solve(PROBLEM, solver, **kw).ys[-1]
    assert jnp.allclose(end(solver), 5e3, rtol=1e-4)
    assert jnp.allclose(end(solver, event=at(8e3)), 8e3, rtol=1e-4)
    assert jnp.allclose(end(solver, event=None), -1e4)
    assert jnp.allclose(end(event=None), -1e4)


def test_mass_solver_without_event():
    soln = gsc.MassSolver(event=None).solve(RATE, u.Q(1e4, "Msun"), T0, T1)
    assert jnp.allclose(soln.ys[-1], -1e4)


def test_low_level_has_no_event():
    soln = gi.integrate_field(RATE, u.Q(1e4, "Msun"), T0, T1)
    assert jnp.allclose(soln.ys[-1], -1e4)


@pytest.mark.parametrize("d", [jax.grad, jax.jacfwd])
def test_both_modes(d):
    """In the starting mass, where the solve reaches the end or runs out."""
    problem = lambda m0: gi.IVP(RATE, u.Q(m0, "Msun"), T0, T1)
    assert jnp.allclose(d(lambda m: gi.solve(problem(m)).ys[-1])(3e4), 1.0)
    # It runs out after m0 / 2e4 Gyr: 0.05 Myr for each Msun.
    assert jnp.allclose(d(lambda m: gi.solve(problem(m)).ts[-1])(1e4), 0.05, rtol=1e-5)
