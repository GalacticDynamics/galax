"""Tests for `galax.integrate.solve`, `IVP` and `integrate_field`."""

import re
from dataclasses import replace

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
import plum
import pytest

import diffraxtra as dfxtra
import unxt as u

import galax.integrate as gi
from galax.integrate.utils import resolve_solver

galactic = u.unitsystem("galactic")
dimensionless = u.unitsystem("dimensionless")


class Decay(gi.AbstractField):
    """A user's own field: no `parse_inputs` of its own."""

    units: u.AbstractUnitSystem | None = eqx.field(default=galactic, static=True)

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


# ===================================================================
# Derivatives with the default solver


def decay(x, solver=None, **kw):
    """End of ``dy/dt = a - k y``. The field closes over ``k``."""
    y0, t0, t1, a, k = x
    field = gi.CustomField(lambda _t, y, a: a - k * y)
    return gi.solve(gi.IVP(field, y0, t0, t1), solver, args=a, **kw).ys[0]


def exact(x):
    y0, t0, t1, a, k = x
    return a / k + (y0 - a / k) * jnp.exp(-k * (t1 - t0))


STARTS = jnp.array([[1.0, 0.5, 3.0, 0.2, 0.7], [1.0, 0.5, 0.5, 0.2, 0.7]])

MODES = {
    "value": (lambda f: f, 2e-7),
    "forward": (jax.jacfwd, 1e-6),
    "reverse": (jax.grad, 1e-6),
    "forward over reverse": (lambda f: jax.jacfwd(jax.grad(f)), 1e-5),
}


@pytest.mark.parametrize("solver", [None, dfx.Tsit5()])
@pytest.mark.parametrize("mode", list(MODES))
def test_default_has_both_modes(solver, mode):
    """In the state, the times, ``args`` and a closed-over number."""
    d, tol = MODES[mode]
    # At zero length a second derivative that involves a time isn't right.
    x = STARTS[:1] if "over" in mode else STARTS
    got, want = jax.jit(d(lambda x: decay(x, solver))), d(exact)
    for xi in x:
        assert jnp.allclose(got(xi), want(xi), rtol=tol, atol=tol)
    assert jnp.allclose(jax.vmap(got)(x), jax.vmap(want)(x), rtol=tol, atol=tol)


def test_value_compiles_as_forward_mode():
    """A solve without derivatives doesn't pay for the rule."""

    def cost(adjoint):
        solver = replace(gi.default_solver, adjoint=adjoint)
        f = lambda x: decay(x, solver, saveat=jnp.linspace(0.6, 2.9, 9))
        c = jax.jit(f).lower(STARTS[0]).compile()
        n = len(re.findall(r"^\s+(?:ROOT )?%?\S+ = ", c.as_text(), re.MULTILINE))
        return n, c.cost_analysis()["flops"], c.memory_analysis().temp_size_in_bytes

    assert cost(gi.default_solver.adjoint) == cost(dfx.ForwardMode())


@pytest.mark.parametrize("whole", [True, False])
@pytest.mark.parametrize(
    ("adjoint", "works", "raises"),
    [
        (dfx.ForwardMode(), jax.jacfwd, jax.grad),
        (dfx.RecursiveCheckpointAdjoint(), jax.grad, jax.jacfwd),
    ],
)
def test_given_adjoint_is_used(whole, adjoint, works, raises):
    """Inside a whole solver, or as a keyword."""
    kw = (
        {"solver": replace(gi.default_solver, adjoint=adjoint)}
        if whole
        else {"adjoint": adjoint}
    )
    f = lambda x: decay(x, **kw)
    assert jnp.all(jnp.isfinite(works(f)(STARTS[0])))
    with pytest.raises((TypeError, ValueError), match="[Rr]everse-mode|forward-mode"):
        raises(f)(STARTS[0])


@pytest.mark.parametrize("mode", [jax.grad, jax.jacfwd])
def test_both_modes_with_a_closed_over_event(mode):
    """The time at which ``exp(-t)`` falls to ``c`` is ``-log(c)``."""
    field = gi.CustomField(lambda _t, y, _args: -y)

    def stop(c):
        cond = lambda t, y, args, **kw: y - c  # noqa: ARG005
        event = dfx.Event(cond, optx.Newton(1e-10, 1e-10))
        return gi.solve(gi.IVP(field, 1.0, 0.0, 5.0), event=event).ts[0]

    assert jnp.allclose(stop(0.3), -jnp.log(0.3), rtol=1e-6)
    # diffrax finds the time on an interpolation, which limits its accuracy.
    assert jnp.allclose(mode(stop)(0.3), -1 / 0.3, rtol=1e-5)


# ===================================================================
# Failed solves, and units

RATES = jnp.array([0.1, 100.0])  # the second needs more than `FEW` steps
FEW = replace(gi.default_solver, max_steps=8)


def decay_fails(rate, call=gi.solve, **kw):
    """``dy/dt = -rate y``, which fails for a large rate."""
    field = gi.CustomField(lambda _t, y, _args: -rate * y)
    if call is gi.integrate_field:
        return call(field, 1.0, 0.0, 1.0, solver=FEW, throw=False, **kw)
    return call(gi.IVP(field, 1.0, 0.0, 1.0), FEW, throw=False, **kw)


@pytest.mark.parametrize("wrap", [lambda f: f, jax.jit])
def test_failed_solve_is_nan(wrap):
    f = wrap(lambda rate: decay_fails(rate, saveat=jnp.array([0.0, 1.0]), dense=True))
    good, bad = f(RATES[0]), f(RATES[1])
    assert good.result == dfx.RESULTS.successful
    assert bad.result == dfx.RESULTS.max_steps_reached
    assert jnp.allclose(good.ys, jnp.exp(-RATES[0] * good.ts), rtol=1e-7)
    assert jnp.all(jnp.isnan(bad.ys))
    assert jnp.isfinite(good.evaluate(0.5))
    assert jnp.isnan(bad.evaluate(0.5))

    both = jax.vmap(f)(RATES)
    want = jnp.stack([good.ys, bad.ys])
    assert jnp.allclose(both.ys, want, rtol=1e-12, equal_nan=True)


def test_failed_solve_in_a_declared_batch_is_nan():
    field = gi.CustomField(lambda t, y, _args: -y * t)
    solve = lambda t1: gi.solve(
        gi.IVP(field, jnp.ones(t1.shape), 0.0, t1), FEW, throw=False, y0_core_ndim=0
    )
    soln = solve(jnp.array([0.1, 100.0]))
    assert jnp.allclose(soln.ys[0], solve(jnp.array([0.1])).ys[0], rtol=1e-12)
    assert jnp.all(jnp.isnan(soln.ys[1]))


@pytest.mark.parametrize("d", [jax.grad, jax.jacfwd])
def test_gradients_next_to_a_failed_solve(d):
    want = -jnp.exp(-RATES[0])
    end = lambda rate: decay_fails(rate).ys[-1]
    got = jax.vmap(d(end))(RATES)
    assert jnp.allclose(got[0], want, rtol=1e-6)
    # A number that all the solves share: the failed one must add nothing.
    total = lambda s: jnp.nansum(jax.vmap(end)(s * RATES))
    assert jnp.allclose(d(total)(1.0), RATES[0] * want, rtol=1e-6)


def test_event_is_not_a_failure():
    event = dfx.Event(lambda _t, y, _args, **_kw: y < 0.95)
    soln = decay_fails(RATES[0], event=event)
    assert soln.result == dfx.RESULTS.event_occurred
    assert jnp.isfinite(soln.ys[0])


def test_integrate_field_leaves_a_failed_solve_alone():
    soln = decay_fails(RATES[1], gi.integrate_field)
    assert soln.result == dfx.RESULTS.max_steps_reached
    assert jnp.isfinite(soln.ys[0])


def test_problem_units():
    assert u.unitsystem_of(gi.IVP(Decay(), 1.0, 0.0, 1.0)) == galactic
    assert u.unitsystem_of(gi.IVP(Decay(units=None), 1.0, 0.0, 1.0)) == dimensionless
