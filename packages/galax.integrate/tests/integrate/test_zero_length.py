"""A solve over zero time keeps the derivatives of its times."""

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import jaxmore.loop_strategies as lstrat
import numpy as np
import pytest

import diffraxtra as dfxtra
import unxt as u

import galax.integrate as gi

PID = dfx.PIDController(rtol=1e-10, atol=1e-10)
FIELD = gi.CustomField(lambda t, y, _args: -y * (1 + t))


def exact(y0, t0, t):
    return y0 * jnp.exp(-(t - t0) - (t**2 - t0**2) / 2)


def solve(y0, t0, t1, saveat, adjoint):
    solver = dfxtra.DiffEqSolver(dfx.Tsit5(), stepsize_controller=PID, adjoint=adjoint)
    return solver(FIELD, t0=t0, t1=t1, dt0=None, y0=y0, saveat=saveat)


MODES = {
    "forward": (jax.jacfwd, dfx.ForwardMode()),
    "reverse": (jax.jacrev, dfx.RecursiveCheckpointAdjoint()),
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("t1", [0.3, 0.7])  # zero length, and not
@pytest.mark.parametrize("save", ["t1", "t0, ts and t1"])
def test_derivatives_match_the_exact_solution(mode, t1, save):
    """In the start, both ends and the save times, when ``t0 == t1`` too."""
    jac, adjoint = MODES[mode]

    def saved(y0, t0, t1):
        return t1[None] if save == "t1" else jnp.stack([t0, t0, t1, t1])

    def saveat(t0, t1):
        if save == "t1":
            return dfx.SaveAt(t1=True)
        return dfx.SaveAt(t0=True, ts=jnp.stack([t0, t1]), t1=True)

    x = (jnp.array(2.0), jnp.array(0.3), jnp.array(t1))
    got = lambda y0, t0, t1: solve(y0, t0, t1, saveat(t0, t1), adjoint)
    want = lambda y0, t0, t1: exact(y0, t0, saved(y0, t0, t1))

    assert jnp.allclose(got(*x).ys, want(*x), rtol=1e-8)
    for a, b in (
        (lambda *x: got(*x).ys, want),
        (lambda *x: got(*x).ts, saved),
    ):
        for da, db in zip(
            jac(a, (0, 1, 2))(*x), jax.jacfwd(b, (0, 1, 2))(*x), strict=True
        ):
            assert jnp.allclose(da, db, rtol=1e-7, atol=1e-8)


def test_values_do_not_change():
    """The start comes back exactly, also where the rate is not finite."""
    field = gi.CustomField(lambda _t, y, _args: 1 / y)
    solver = dfxtra.DiffEqSolver(dfx.Tsit5(), stepsize_controller=PID)
    soln = solver(field, t0=0.0, t1=0.0, dt0=None, y0=jnp.zeros(2))
    assert jnp.array_equal(soln.ys, jnp.zeros((1, 2)))


def test_quantities_and_integrate_field():
    """Times with units, and `integrate_field`, whose times are all equal here."""
    f = lambda t: solve(
        1.0, u.Q(0.0, "Gyr"), u.Q(t, "Gyr"), dfx.SaveAt(t1=True), dfx.ForwardMode()
    ).ys[-1]
    assert jnp.allclose(jax.jacfwd(f)(0.0), -1000.0, rtol=1e-10)  # Gyr -> Myr

    g = lambda t: gi.integrate_field(
        FIELD,
        jnp.array(1.0),
        jnp.array([0.0, t]),
        solver=dfxtra.DiffEqSolver(
            dfx.Tsit5(), stepsize_controller=PID, adjoint=dfx.ForwardMode()
        ),
    ).ys[-1]
    assert jnp.allclose(jax.jacfwd(g)(0.0), -1.0, rtol=1e-10)


@pytest.mark.parametrize("mode", MODES)
def test_field_that_closes_over_a_traced_value(mode):
    """A parameter inside the field's function, under `jax.jit`."""
    jac, adjoint = MODES[mode]
    solver = dfxtra.DiffEqSolver(dfx.Tsit5(), stepsize_controller=PID, adjoint=adjoint)

    def f(k, t1):
        field = gi.CustomField(lambda _t, y, _args: -k * y)
        return solver(field, t0=0.0, t1=t1, dt0=None, y0=jnp.array(2.0)).ys[-1]

    dk, dt1 = jax.jit(jac(f, (0, 1)))(3.0, 0.0)
    assert jnp.allclose(jnp.stack([dk, dt1]), jnp.array([0.0, -6.0]), rtol=1e-10)
    if mode == "forward":  # the rate's own derivative in the parameter
        d2 = jax.jit(jac(jac(f, 1), 0))(3.0, 0.0)
        assert jnp.allclose(d2, -2.0, rtol=1e-10)


def test_field_sees_the_types_the_solve_gives_it():
    """Integer times and states: diffrax hands the field floats, so must we."""
    field = gi.CustomField(
        lambda t, y, _args: -jax.grad(lambda y: y**2 / 2)(y) * jax.grad(jnp.sin)(t)
    )
    solver = dfxtra.DiffEqSolver(dfx.Tsit5(), stepsize_controller=PID)
    soln = solver(field, t0=0, t1=1, dt0=None, y0=jnp.array(1))
    assert jnp.allclose(soln.ys, jnp.exp(-jnp.sin(1.0)), rtol=1e-8)


class KickField(gi.AbstractField):
    """``dq/dt = p`` and ``dp/dt = -1/q**2``, split for a semi-implicit solver."""

    units: None = None
    check: bool = False

    def __call__(self, _t, y, _args=None, /):
        q, p = y
        return p, -1 / q**2


@gi.AbstractField.terms.dispatch
def terms(self: KickField, _solver: dfx.SemiImplicitEuler, /):
    def kick(_t, q, _args):
        if self.check:
            q = eqx.error_if(q, q <= 0, "q must be positive")
        return -1 / q**2

    return dfx.ODETerm(lambda _t, p, _args: p), dfx.ODETerm(kick)


def kick(t1, q0, p0, *, check=False, **kw):
    """One step from ``q0``, ``p0``: ``q = q0 + p0 t1``, then ``p = p0 - t1 / q**2``."""
    solver = dfxtra.DiffEqSolver(
        dfx.SemiImplicitEuler(),
        stepsize_controller=dfx.ConstantStepSize(),
        adjoint=dfx.DirectAdjoint(),
        max_steps=4,
        loop_strategy=lstrat.VMap,
    )
    field = KickField(check=check)
    return solver(field, t0=0.0, t1=t1, dt0=5.0, y0=(q0, p0), **kw).ys


def test_rate_that_is_infinite_at_the_start():
    """A solve that takes steps never uses it, also next to one of zero length."""
    q0, p0 = jnp.array([0.0, 2.0]), jnp.ones(2)
    f = lambda dt: kick(jnp.array([2.0, 0.0]) + dt, q0, p0, y0_core_ndim=0)
    dq, dp = jax.jacfwd(f)(0.0)
    assert jnp.allclose(dq[:, 0], jnp.array([1.0, 1.0]), rtol=1e-10)
    assert jnp.allclose(dp[:, 0], jnp.array([0.25, -0.25]), rtol=1e-10)


@pytest.mark.parametrize("wrap", [lambda f: f, jax.vmap])
@pytest.mark.parametrize("jac", [jax.jacfwd, jax.jacrev])
def test_rate_is_not_evaluated_after_steps(jac, wrap):
    """A check in the field that fails only at the start doesn't raise."""
    f = jac(lambda t1: kick(t1, 0.0, 1.0, check=True, y0_core_ndim=0))
    t1 = 2.0 if wrap is not jax.vmap else jnp.array([2.0, 2.0])
    dq, dp = wrap(f)(t1)
    assert jnp.allclose(dq, 1.0, rtol=1e-10)
    assert jnp.allclose(dp, 0.25, rtol=1e-10)


def test_second_derivative_after_steps():
    """The infinite rate at the start doesn't reach a second reverse derivative."""
    dq = lambda q0: jax.jacfwd(lambda t1: kick(t1, q0, 1.0, y0_core_ndim=0))(2.0)
    d2q, d2p = jax.jacrev(dq)(0.0)
    # dp/dt1 = -1/q**2 + 2 t1 p0/q**3 at q = q0 + t1, and its derivative in q0
    assert jnp.allclose(jnp.stack([d2q, d2p]), jnp.array([[0.0], [-0.5]]), atol=1e-10)


@pytest.mark.parametrize("t1", [0.0, 1.0])
@pytest.mark.parametrize(
    ("strategy", "size", "batched_times"),
    [
        (lstrat.Scan, 2, False),
        (lstrat.Determine, 2, True),  # a scan on CPU
        (lstrat.VMap, 1, False),  # a batch dim of size 1 is not mapped
        (lstrat.VMap, 0, True),  # an empty batch is a scan
    ],
)
def test_field_that_cannot_be_vmapped(strategy, size, batched_times, t1):
    """The rate runs over the batch the way the solve does."""

    def rate(_t, y, _args):
        return jax.pure_callback(lambda y: -np.asarray(y), y, y)

    solver = dfxtra.DiffEqSolver(
        dfx.Tsit5(), stepsize_controller=PID, loop_strategy=strategy
    )
    y0 = jnp.array([[1.0, 2.0], [3.0, 4.0]])[:size]
    end = jnp.full(size, t1) if batched_times else t1
    soln = solver(gi.CustomField(rate), t0=0.0, t1=end, dt0=None, y0=y0, y0_core_ndim=1)
    assert jnp.allclose(soln.ys[:, 0], y0 * jnp.exp(-t1), rtol=1e-8)


@pytest.mark.parametrize("t1", [0.0, 1.0])
@pytest.mark.parametrize("part", ["time", "state"])
def test_what_a_batch_shares_is_not_vmapped(part, t1):
    """As in the solve: a field that can't be vmapped may use the shared part."""
    host = lambda x: jax.pure_callback(np.cos, x, x)

    def rate(t, y, _args):
        a, b = y
        return jnp.zeros_like(a), -b * host(t if part == "time" else a)

    solver = dfxtra.DiffEqSolver(dfx.Tsit5(), loop_strategy=lstrat.VMap)
    y0 = (jnp.array(0.0), jnp.array([1.0, 2.0]))  # the first is shared
    soln = solver(gi.CustomField(rate), t0=0.0, t1=t1, dt0=0.05, y0=y0, y0_core_ndim=0)
    want = y0[1] * jnp.exp(-jnp.sin(t1) if part == "time" else -t1)
    assert jnp.allclose(soln.ys[1][:, 0], want, rtol=1e-7)


@pytest.mark.parametrize(
    ("strategy", "batched_times", "want"),
    [
        # One system: the sum is over the batch.
        (lstrat.Determine, False, [-4.0, -12.0]),
        (lstrat.Determine, True, [-1.0, -9.0]),
        (lstrat.Scan, False, [-1.0, -9.0]),
        (lstrat.VMap, False, [-1.0, -9.0]),
    ],
)
def test_batch_derivative(strategy, batched_times, want):
    """At zero length, for a batch solved as one system or one by one."""
    field = gi.CustomField(lambda _t, y, _args: -y * jnp.sum(y))
    solver = dfxtra.DiffEqSolver(
        dfx.Tsit5(),
        stepsize_controller=PID,
        adjoint=dfx.ForwardMode(),
        loop_strategy=strategy,
    )

    def f(t1):
        end = jnp.stack([t1, t1]) if batched_times else t1
        y0 = jnp.array([1.0, 3.0])
        return solver(field, t0=0.0, t1=end, dt0=None, y0=y0, y0_core_ndim=0).ys[:, 0]

    assert jnp.allclose(jax.jacfwd(f)(0.0), jnp.array(want), rtol=1e-10)


def test_only_the_end_time_is_batched():
    solver = dfxtra.DiffEqSolver(
        dfx.Tsit5(), adjoint=dfx.ForwardMode(), loop_strategy=lstrat.Scan
    )
    f = lambda t1: solver(
        FIELD, t0=0.0, t1=t1, dt0=0.1, y0=jnp.array(2.0), y0_core_ndim=0
    ).ys[:, 0]
    assert jnp.allclose(jax.jacfwd(f)(jnp.zeros(2)), -2 * jnp.eye(2), rtol=1e-10)


@pytest.mark.parametrize("t1", [0.0, 1.0])
def test_strict_dtype_promotion(t1):
    """The save times and the added term are converted explicitly."""
    ts = jnp.array([0, 1])
    with jax.numpy_dtype_promotion("strict"):
        soln = solve(1.0, 0.0, 1.0, dfx.SaveAt(ts=ts), dfx.ForwardMode())
        # Times in float32 with a state in float64.
        solver = dfxtra.DiffEqSolver(dfx.Tsit5(), adjoint=dfx.ForwardMode())
        decay = gi.CustomField(lambda _t, y, _args: -y)
        t0, dt0, y0 = jnp.float32(0), jnp.float32(0.1), jnp.float64(2)
        f = lambda t1: solver(decay, t0=t0, t1=t1, dt0=dt0, y0=y0).ys[0]
        got = jax.jacfwd(f)(jnp.float32(t1))
    assert jnp.allclose(soln.ys, exact(1.0, 0.0, ts), rtol=1e-8)
    assert jnp.allclose(got, -2 * jnp.exp(-t1), rtol=1e-6)


def test_shared_state_of_one_system():
    """One system has a copy of a shared part for each element of its batch."""
    field = gi.CustomField(
        lambda _t, y, _args: jax.tree.map(lambda y_: -y_ * jnp.sum(y[0]), y)
    )
    solver = dfxtra.DiffEqSolver(
        dfx.Tsit5(), adjoint=dfx.ForwardMode(), loop_strategy=lstrat.Determine
    )
    y0 = (jnp.array(1.0), jnp.array([1.0, 2.0]))  # the first is shared
    f = lambda t1: solver(field, t0=0.0, t1=t1, dt0=0.1, y0=y0, y0_core_ndim=0).ys
    a, b = jax.jacfwd(f)(0.0)
    assert jnp.allclose(a[:, 0], jnp.array([-2.0, -2.0]), rtol=1e-10)
    assert jnp.allclose(b[:, 0], jnp.array([-2.0, -4.0]), rtol=1e-10)


def test_event_that_stops_at_the_start():
    """Where an event stops the solve at ``t0``, the end time changes nothing."""
    solver = dfxtra.DiffEqSolver(
        dfx.Tsit5(),
        stepsize_controller=PID,
        adjoint=dfx.ForwardMode(),
        event=dfx.Event(lambda _t, y, _args, **_kw: y < 5.0),
        loop_strategy=lstrat.VMap,
    )

    def f(t1):
        y0 = jnp.array([2.0, 8.0])  # stopped, and not
        soln = solver(FIELD, t0=0.0, t1=t1, dt0=None, y0=y0, y0_core_ndim=0)
        return soln.ts[:, 0], soln.ys[:, 0]

    dts, dys = jax.jacfwd(f)(0.0)
    assert jnp.allclose(dts, jnp.array([0.0, 1.0]))
    assert jnp.allclose(dys, jnp.array([0.0, -8.0]), rtol=1e-10)


@pytest.mark.parametrize(
    "saveat",
    [dfx.SaveAt(t1=True, fn=lambda _t, y, _args: 2 * y), dfx.SaveAt(steps=True)],
)
def test_other_saves_are_left_alone(saveat):
    """A custom ``fn``, or ``steps``: diffrax's own answer at zero length."""
    f = lambda t1: solve(1.0, 0.0, t1, saveat, dfx.ForwardMode()).ys[0]
    assert jax.jacfwd(f)(0.0) == 0


class TwoTermField(gi.AbstractField):
    """``dy/dt = -y``, given to diffrax as the sum of two terms."""

    units: None = None

    def __call__(self, _t, y, _args=None, /):
        return -y


@gi.AbstractField.terms.dispatch
def terms(self: TwoTermField, _solver: dfx.AbstractSolver, /):
    half = dfx.ODETerm(lambda _t, y, _args: -y / 2)
    return dfx.MultiTerm(half, half)


def test_other_terms_are_left_alone():
    """Only a `diffrax.ODETerm` has a rate; other terms solve as before."""
    solver = dfxtra.DiffEqSolver(
        dfx.Heun(),
        stepsize_controller=dfx.ConstantStepSize(),
        adjoint=dfx.ForwardMode(),
    )
    f = lambda t1: solver(
        TwoTermField(), t0=0.0, t1=t1, dt0=0.01, y0=jnp.array(1.0)
    ).ys[-1]
    assert jnp.allclose(jax.jacfwd(f)(1.0), -jnp.exp(-1.0), rtol=1e-4)
    assert jax.jacfwd(f)(0.0) == 0  # diffrax's answer
