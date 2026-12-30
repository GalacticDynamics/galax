"""Tests for `galax.integrate.solve`, `IVP` and `integrate_field`."""

from dataclasses import replace

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import plum
import pytest

import diffraxtra as dfxtra
import unxt as u

import galax.integrate as gi
from galax.integrate.utils import resolve_solver

galactic = u.unitsystem("galactic")


class Decay(gi.AbstractField):
    """A user's own field: no `parse_inputs` of its own."""

    units: u.AbstractUnitSystem = eqx.field(default=galactic, static=True)

    def __call__(self, _t, y, _args=None, /):
        return -0.003 * y


class OwnInputs(Decay):
    """A field that reads its state from a dict."""


@gi.AbstractField.parse_inputs.dispatch
def parse_inputs(self: OwnInputs, *args, ustrip: bool = True):
    return args[0], args[1]["y"]


class Marked(Decay):
    """A field with its own `solve_field` method."""


@plum.dispatch
def solve_field(field: Marked, problem: gi.IVP, solver: None, /):
    return "Marked's method"


@pytest.mark.parametrize(
    ("y0", "t0", "t1"),
    [(1.0, 0.0, 1000.0), (u.Q(1.0, "kpc"), u.Q(0.0, "Gyr"), u.Q(1.0, "Gyr"))],
)
def test_own_field(y0, t0, t1):
    want = jnp.exp(-3)
    got = gi.solve(gi.IVP(Decay(), y0, t0, t1))
    assert jnp.allclose(got.ys[-1], want, rtol=1e-6)
    got = gi.integrate_field(Decay(), y0, t0, t1)
    assert jnp.allclose(got.ys[-1], want, rtol=1e-6)


def test_own_parse_inputs():
    """A field's own `parse_inputs` comes before the default one."""
    got = gi.integrate_field(OwnInputs(), {"y": 1.0}, 0.0, 1000.0)
    assert jnp.allclose(got.ys[-1], jnp.exp(-3), rtol=1e-6)


def test_options():
    prob = gi.IVP(Decay(), 1.0, 0.0, 1000.0)
    soln = gi.solve(
        prob,
        dfx.Tsit5(),
        saveat=u.Q([0.5, 1.0], "Gyr"),
        dense=True,
        dt0=u.Q(1.0, "Myr"),
    )
    assert soln.ts.shape == (2,)
    assert jnp.allclose(soln.evaluate(500.0), soln.ys[0], rtol=1e-6)


def test_resolve_solver():
    d = gi.default_solver
    mine = dfxtra.DiffEqSolver(dfx.Euler())
    assert resolve_solver(None, d) is d
    assert resolve_solver(mine, d) is mine
    assert eqx.tree_equal(
        resolve_solver(dfx.Tsit5(), d), replace(d, solver=dfx.Tsit5())
    )


def test_scheme_is_adaptive():
    """A bare scheme runs with the default's settings, not constant steps."""
    whole = replace(gi.default_solver, solver=dfx.Tsit5())
    got = gi.integrate_field(Decay(), 1.0, 0.0, 1000.0, solver=dfx.Tsit5())
    want = gi.integrate_field(Decay(), 1.0, 0.0, 1000.0, solver=whole)
    assert jnp.array_equal(got.ys, want.ys)


def test_continue_from_saved_state():
    end = dfx.SaveAt(t1=True, solver_state=True, controller_state=True)
    a = gi.integrate_field(Decay(), 1.0, 0.0, 400.0, saveat=end)
    b = gi.integrate_field(
        Decay(),
        a.ys[-1],
        400.0,
        1000.0,
        solver_state=a.solver_state,
        controller_state=a.controller_state,
    )
    assert jnp.allclose(b.ys[-1], jnp.exp(-3), rtol=1e-6)


def test_only_problems():
    with pytest.raises(plum.NotFoundLookupError):
        gi.solve(Decay(), 1.0, 0.0, 1000.0)


def test_ivp_takes_a_field():
    with pytest.raises(TypeError, match="OrbitProblem"):
        gi.IVP(lambda _t, y, _args: y, 1.0, 0.0, 1000.0)


def test_ivp_keeps_quantities_and_makes_arrays():
    prob = gi.IVP(Decay(), {"a": 1.0, "b": u.Q(1.0, "kpc")}, 0, u.Q(1.0, "Gyr"))
    assert isinstance(prob.y0["a"], jax.Array)
    assert isinstance(prob.t0, jax.Array)
    assert prob.y0["b"].unit == u.unit("kpc")
    assert prob.t1.unit == u.unit("Gyr")


@pytest.mark.parametrize(
    "call",
    [
        lambda f, *x: gi.solve(gi.IVP(f, *x)),
        gi.integrate_field,
    ],
    ids=["solve", "integrate_field"],
)
def test_new_values_compile_once(call):
    """New plain numbers don't trace the field again."""
    traces = []

    def rate(_t, y, _args):
        traces.append(1)
        return -0.003 * y

    field = gi.CustomField(rate)
    call(field, 1.0, 0.0, 1000.0)
    n = len(traces)
    assert n > 0
    call(field, 2.0, 1.0, 1000.0)
    call(field, 3.0, 0.0, 500.0)
    assert len(traces) == n


def test_method_follows_the_field():
    """However the field got into the problem."""
    prob = gi.IVP(Decay(), 1.0, 0.0, 1000.0)
    for p in (
        gi.IVP(Marked(), 1.0, 0.0, 1000.0),
        replace(prob, field=Marked()),
        eqx.tree_at(lambda p: p.field, prob, Marked()),
    ):
        assert gi.solve(p) == "Marked's method"


@pytest.mark.parametrize(
    ("jac", "adjoint"),
    [
        (jax.jacfwd, dfx.ForwardMode()),
        (jax.jacrev, dfx.RecursiveCheckpointAdjoint()),
    ],
)
def test_zero_length(jac, adjoint):
    """The start comes back, with the derivatives of the field in the times."""
    solver = replace(gi.default_solver, adjoint=adjoint)
    f = lambda t0, t1: gi.solve(gi.IVP(Decay(), 2.0, t0, t1), solver).ys[-1]
    assert f(1.0, 1.0) == 2.0
    dt0, dt1 = jac(f, (0, 1))(1.0, 1.0)
    assert jnp.allclose(jnp.stack([dt0, dt1]), jnp.array([0.006, -0.006]), rtol=1e-10)
