"""Tests for `galax.integrate.solve`, `IVP` and `integrate_field`."""

import logging
import re
from dataclasses import replace

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import plum
import pytest

import diffraxtra as dfxtra
import unxt as u

import galax.integrate as gi
from galax.integrate.utils import resolve_solver

galactic = u.unitsystem("galactic")
dimensionless = u.unitsystem("dimensionless")


@pytest.fixture(autouse=True)
def _clear_caches():
    """JAX keeps every compiled program, over 1 GB in this file."""
    yield
    jax.clear_caches()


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
def test_new_values_compile_once(call, caplog):
    """New plain numbers don't compile again."""
    field = gi.CustomField(lambda _t, y, _args: -0.003 * y)

    def compiled(*args):
        caplog.clear()
        with jax.log_compiles(), caplog.at_level(logging.WARNING):
            call(field, *args)
        return [r.message for r in caplog.records if "Finished XLA" in r.message]

    assert compiled(1.0, 0.0, 1000.0)
    assert not compiled(2.0, 1.0, 1000.0)
    assert not compiled(3.0, 0.0, 500.0)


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


@pytest.mark.parametrize("batch", [(2,), (2, 1)])
@pytest.mark.parametrize("shared", [True, False])
def test_failed_solve_in_a_declared_batch_dense(batch, shared):
    """A batch on shared times is one system, so it fails as a whole."""
    field = gi.CustomField(lambda t, y, _args: -y * t)

    def solve(*t1):
        t1 = jnp.array(t1) if not shared else jnp.array(t1[-1:] * 2)
        problem = gi.IVP(
            field, jnp.ones(batch), 0.0, t1[0] if shared else t1.reshape(batch)
        )
        return gi.solve(problem, FEW, throw=False, dense=True, y0_core_ndim=0)

    good = solve(0.1, 0.1).interpolation.evaluate(0.05)
    assert good.shape == batch
    assert jnp.allclose(good, jnp.exp(-(0.05**2) / 2), rtol=1e-7)
    bad = solve(0.1, 100.0).interpolation.evaluate(0.05)
    assert jnp.array_equal(jnp.isnan(bad.reshape(2)), jnp.array([shared, True]))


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


# ===================================================================
# Fixed steps

STEPS = {
    "forward": (jax.jacfwd, dfx.ForwardMode()),
    "reverse": (jax.jacrev, dfx.RecursiveCheckpointAdjoint()),
}


class Swing(gi.AbstractField):
    """``dy/dt = y cos(t)``, NaN outside ``[lo, hi]``."""

    lo: float = -jnp.inf
    hi: float = jnp.inf
    units: u.AbstractUnitSystem | None = eqx.field(default=dimensionless, static=True)

    def __call__(self, t, y, _args=None, /):
        inside = (self.lo <= t) & (t <= self.hi)
        return jnp.where(inside, y * jnp.cos(t), jnp.nan)


def test_n_steps_takes_equal_steps():
    problem = gi.IVP(Decay(), 1.0, 0.0, 1000.0)
    grid = dfx.StepTo(jnp.linspace(0.0, 1000.0, 101))
    got = gi.solve(problem, dfx.Heun(), n_steps=100)
    want = gi.solve(
        problem, replace(gi.default_solver, solver=dfx.Heun(), stepsize_controller=grid)
    )
    assert got.stats["num_steps"] == 100
    assert jnp.allclose(got.ys, want.ys, rtol=1e-14)


@pytest.mark.parametrize("sign", [1, -1])
def test_n_steps_saves_at_both_ends(sign):
    """3 times the rounded step falls short of the end, which is still inside."""

    @jax.jit
    def end(t0, dt):
        problem = gi.IVP(Swing(), 1.0, t0, t0 + dt)
        saveat = jnp.stack([t0, t0 + dt])
        return gi.solve(problem, dfx.Heun(), n_steps=3, saveat=saveat).ts, t0 + dt

    ts, t1 = end(0.3, sign * 0.7)
    assert ts[0] == 0.3
    assert ts[-1] == t1


@pytest.mark.parametrize("n_steps", [0, -3, 2.5, True, "10", np.int64(4)])
def test_n_steps_is_a_positive_int(n_steps):
    with pytest.raises(ValueError, match="n_steps must be a positive int"):
        gi.solve(gi.IVP(Decay(), 1.0, 0.0, 1.0), n_steps=n_steps)


@pytest.mark.parametrize("call", ["solve", "integrate_field"])
def test_n_steps_conflicts(call):
    def run(solver=None, **kw):
        if call == "solve":
            return gi.solve(gi.IVP(Decay(), 1.0, 0.0, 1.0), solver, n_steps=4, **kw)
        return gi.integrate_field(
            Decay(), 1.0, 0.0, 1.0, solver=solver, n_steps=4, **kw
        )

    with pytest.raises(ValueError, match="n_steps and dt0"):
        run(dt0=0.1)
    with pytest.raises(ValueError, match="n_steps.*PIDController"):
        run(gi.default_solver)
    constant = dfxtra.DiffEqSolver(
        dfx.Heun(), stepsize_controller=dfx.ConstantStepSize()
    )
    for solver in (None, dfx.Heun(), constant):
        assert run(solver).stats["num_steps"] == 4


def test_n_steps_goes_on_from_a_solver_state_alone():
    """A saved `diffrax.StepTo` state would skip steps of the new grid."""
    states = dfx.SaveAt(t1=True, solver_state=True, controller_state=True)
    a = gi.solve(gi.IVP(Decay(), 1.0, 0.0, 400.0), n_steps=40, saveat=states)
    rest = gi.IVP(Decay(), a.ys[-1], 400.0, 1000.0)
    b = gi.solve(rest, n_steps=60, solver_state=a.solver_state)
    whole = gi.solve(gi.IVP(Decay(), 1.0, 0.0, 1000.0), n_steps=100)
    assert jnp.allclose(b.ys, whole.ys, rtol=1e-13)
    with pytest.raises(ValueError, match="controller_state"):
        gi.solve(rest, n_steps=60, controller_state=a.controller_state)


def test_n_steps_needs_one_pair_of_times():
    problem = gi.IVP(Decay(), 1.0, jnp.zeros(2), jnp.ones(2))
    with pytest.raises(ValueError, match="jax.vmap"):
        gi.solve(problem, n_steps=4)


@pytest.mark.parametrize("mode", STEPS)
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_n_steps_over_zero_time(mode, dtype):
    """The start comes back, with the derivatives of the exact solution.

    The field is NaN anywhere else, and in float32 the next number after this
    time is about 1e-3 away.
    """
    jac, adjoint = STEPS[mode]
    t = jnp.asarray(13_800.0, dtype)

    @jax.jit
    def end(y0, t0, t1):
        problem = gi.IVP(Swing(lo=t, hi=t), y0, t0, t1)
        soln = gi.solve(problem, dfx.Heun(), n_steps=8, adjoint=adjoint)
        return soln.ys[0]

    y0 = jnp.asarray(2.0, dtype)
    assert end(y0, t, t) == 2.0
    d_y0, d_t0, d_t1 = jac(end, argnums=(0, 1, 2))(y0, t, t)
    assert jnp.allclose(d_y0, 1.0)
    assert jnp.allclose(d_t0, -2 * jnp.cos(t), rtol=1e-5)
    assert jnp.allclose(d_t1, 2 * jnp.cos(t), rtol=1e-5)


def test_n_steps_reverse_matches_forward():
    """Over enough steps for several checkpoints, with saves on step ends."""

    def saved(adjoint):
        def f(y0, t0, t1):
            problem = gi.IVP(Swing(), y0, t0, t1)
            ts = jnp.linspace(t0, t1, 11)
            return gi.solve(
                problem, dfx.Heun(), n_steps=400, saveat=ts, adjoint=adjoint
            ).ys

        return f

    args = (2.0, 0.1, 7.3)
    fwd = jax.jacfwd(saved(dfx.ForwardMode()), argnums=(0, 1, 2))(*args)
    for adjoint in (dfx.RecursiveCheckpointAdjoint(), None, dfxtra.ScanAdjoint()):
        rev = jax.jacrev(saved(adjoint), argnums=(0, 1, 2))(*args)
        for a, b in zip(rev, fwd, strict=True):
            assert jnp.allclose(a, b, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("wrap", [lambda f: f, jax.vmap])
def test_n_steps_over_zero_time_checks_the_save_times(wrap):
    solve = wrap(
        lambda t1: gi.solve(
            gi.IVP(Swing(), 2.0, 3.0, t1), dfx.Heun(), n_steps=4, saveat=[3.0, 9.0]
        ).ys
    )
    t1 = jnp.array(3.0) if wrap is not jax.vmap else jnp.array([3.0, 9.0])
    with pytest.raises(eqx.EquinoxRuntimeError, match="must lie between t0 and t1"):
        solve(t1)


def test_n_steps_over_zero_time_shows_the_real_time():
    """To a custom ``fn``, and to an event, which must not stop the solve."""
    fn = lambda t, y, _args: (t, y)
    saveat = dfx.SaveAt(subs=dfx.SubSaveAt(t0=True, ts=[30.0], t1=True, fn=fn))
    problem = gi.IVP(Swing(), 2.0, 30.0, 30.0)
    t, y = gi.solve(problem, dfx.Heun(), n_steps=40, saveat=saveat).ys
    assert jnp.array_equal(t, jnp.full(3, 30.0))
    assert jnp.array_equal(y, jnp.full(3, 2.0))

    root = optx.Newton(1e-8, 1e-8)
    conds = (
        lambda t, y, args, **kw: t - 32.0,  # noqa: ARG005
        lambda t, y, args, *, t0, **kw: t - t0 - 2.0,  # noqa: ARG005
    )

    def end(t1, cond):
        problem = gi.IVP(Swing(), 2.0, 30.0, t1)
        event = dfx.Event(cond, root)
        soln = gi.solve(problem, dfx.Heun(), n_steps=40, event=event)
        return soln.ys[0], soln.result == dfx.RESULTS.successful

    for cond in conds:
        d, ok = jax.jacfwd(end, has_aux=True)(30.0, cond)
        assert ok
        assert jnp.allclose(d, 2 * jnp.cos(30.0))


def test_n_steps_dense_over_zero_time():
    problem = gi.IVP(Swing(lo=30.0, hi=30.0), 2.0, 30.0, 30.0)
    saveat = [30.0, 30.0]
    soln = gi.solve(problem, dfx.Heun(), n_steps=4, saveat=saveat, dense=True)
    assert jnp.array_equal(soln.ts, jnp.array(saveat))
    assert jnp.array_equal(soln.ys, jnp.array([2.0, 2.0]))
    assert (soln.t0, soln.t1) == (30.0, 30.0)
    assert soln.evaluate(30.0) == 2.0


@pytest.mark.parametrize("mode", STEPS)
def test_n_steps_vmap_with_a_zero_length_solve(mode):
    jac, adjoint = STEPS[mode]

    def end(t1):
        problem = gi.IVP(Swing(), 2.0, 0.5, t1)
        return gi.solve(problem, dfx.Heun(), n_steps=200, adjoint=adjoint).ys[0]

    t1s = jnp.array([0.5, 1.5])
    want = 2 * jnp.exp(jnp.sin(t1s) - jnp.sin(0.5)) * jnp.cos(t1s)
    assert jnp.allclose(jax.vmap(jac(end))(t1s), want, rtol=1e-4)
