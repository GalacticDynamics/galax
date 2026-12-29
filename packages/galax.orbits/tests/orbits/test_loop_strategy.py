"""`OrbitSolver.loop_strategy`: one system for a batch, or one solve per orbit."""

import diffrax as dfx
import jax
import jaxmore.loop_strategies as lstrat
import numpy as np
import pytest

import diffraxtra as dfxtra
import quaxed.numpy as jnp
import unxt as u

import galax.coordinates as gc
import galax.orbits as go
import galax.potential as gp
from galax.orbits.integrate import evaluate_orbit

FIELD = go.HamiltonianField(gp.HernquistPotential(m_tot=1e12, r_s=5, units="galactic"))
POT = FIELD.potential
# An outer disc orbit, and an orbit near the centre that needs more steps
# (kpc, kpc/Myr).
OUTER = (jnp.array([8.0, 0, 0]), jnp.array([0, 0.225, 0]))
STIFF = (jnp.array([0.3, 0, 0]), jnp.array([0, 0.5, 0.1]))
BOTH = tuple(jnp.stack([a, b]) for a, b in zip(OUTER, STIFF, strict=True))
T1 = 300.0
TS = jnp.linspace(0.0, T1, 11)

PER_ORBIT = (lstrat.VMap, lstrat.Vectorize, lstrat.Scan)
# `Determine` is `NoLoop` here, and `Vectorize` is `VMap`.
STIFF_CASES = (lstrat.NoLoop, lstrat.VMap, lstrat.Scan)


def _solver(strategy):
    return go.OrbitSolver(loop_strategy=strategy)


def _rel(a, b):
    """Largest difference relative to the largest value."""
    return float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))


def _check_outer(strategy, got, alone):
    """Per-orbit control leaves the outer orbit as if solved alone.

    A vectorized solve reorders some floating-point sums, so it matches to
    1e-10. Shared control moves it by more than 1e-9, from the stiff orbit's
    error.
    """
    if strategy in PER_ORBIT:
        assert _rel(got, alone) < 1e-10
    else:
        assert _rel(got, alone) > 1e-9


@pytest.mark.parametrize("strategy", STIFF_CASES, ids=lambda s: s.__name__)
def test_solve_with_a_stiff_orbit(strategy):
    """Batch first under every strategy; a stiff orbit moves another only if shared."""
    solver = _solver(strategy)
    alone = solver.solve(FIELD, OUTER, 0.0, T1, saveat=TS).ys[0]
    soln = solver.solve(FIELD, BOTH, 0.0, T1, saveat=TS)
    assert soln.ys[0].shape == soln.ys[1].shape == (2, 11, 3)
    assert soln.ts.shape == (2, 11)
    assert soln.t0.shape == soln.t1.shape == soln.result._value.shape == (2,)
    assert soln.stats["num_steps"].shape == (2,)
    _check_outer(strategy, soln.ys[0][0], alone)
    steps = soln.stats["num_steps"]
    assert (steps[0] < steps[1]) == (strategy in PER_ORBIT)


@pytest.mark.parametrize("strategy", STIFF_CASES, ids=lambda s: s.__name__)
def test_run_with_a_stiff_orbit(strategy):
    """`run` on an `init` state follows the strategy too."""
    solver = _solver(strategy)
    alone = solver.run(FIELD, solver.init(FIELD, OUTER, 0.0, None), T1, None)
    state = solver.run(FIELD, solver.init(FIELD, BOTH, 0.0, None), T1, None)
    assert state.y[0].shape == (2, 3)
    # One solve keeps one time, so the next `run` is one solve too.
    assert state.t.shape == (() if strategy is lstrat.NoLoop else (2,))
    assert solver.run(FIELD, state, T1 + 10, None).t.shape == state.t.shape
    _check_outer(strategy, state.y[0][0], alone.y[0])


@pytest.mark.parametrize("strategy", STIFF_CASES, ids=lambda s: s.__name__)
def test_compute_orbit_with_a_stiff_orbit(strategy):
    """`compute_orbit` takes the strategy from its solver."""
    solver = _solver(strategy)
    alone = go.compute_orbit(POT, OUTER, TS, solver=solver)
    orbit = go.compute_orbit(POT, BOTH, TS, solver=solver)
    assert orbit.shape == (2, 11)
    _check_outer(strategy, u.ustrip("kpc", orbit.q[0].x), u.ustrip("kpc", alone.q.x))


@pytest.mark.parametrize("strategy", STIFF_CASES, ids=lambda s: s.__name__)
def test_evaluate_orbit_with_a_stiff_orbit(strategy):
    """`evaluate_orbit` takes the strategy from its solver."""
    solver = _solver(strategy)
    ts = u.Q(TS, "Myr")
    alone = evaluate_orbit(POT, jnp.concat(OUTER), ts, solver=solver)
    orbit = evaluate_orbit(POT, jnp.concat(BOTH, axis=-1), ts, solver=solver)
    assert orbit.shape == (2, 11)
    _check_outer(strategy, u.ustrip("kpc", orbit.q[0].x), u.ustrip("kpc", alone.q.x))


def test_batched_times_layout():
    """Batched start times give per-orbit times, batch first."""
    soln = go.OrbitSolver().solve(FIELD, BOTH, jnp.array([0.0, 100.0]), T1)
    assert soln.ys[0].shape == (2, 1, 3)
    assert soln.ts.shape == (2, 1)
    assert soln.t0.shape == (2,)


def test_save_times_and_batched_t1_keep_each_end_time():
    """``SaveAt(ts=..., t1=True)`` with a batched ``t1`` saves each orbit's own end."""
    saveat = dfx.SaveAt(ts=TS[1:5], t1=True)
    t1 = jnp.array([T1, 200.0])
    soln = go.OrbitSolver().solve(FIELD, BOTH, 0.0, t1, saveat=saveat)
    np.testing.assert_array_equal(soln.ts[:, :-1], jnp.stack([TS[1:5], TS[1:5]]))
    np.testing.assert_array_equal(soln.ts[:, -1], t1)


def test_batched_dt0_gives_per_orbit_times():
    """A batched ``dt0`` is solved per orbit, each with its own steps."""
    soln = go.OrbitSolver().solve(FIELD, BOTH, 0.0, T1, dt0=jnp.array([1.0, 0.5]))
    assert soln.ts.shape == (2, 1)
    # One system would give both orbits the stiff orbit's step count.
    assert soln.stats["num_steps"][0] < soln.stats["num_steps"][1]


@pytest.mark.parametrize(
    "kw",
    [{"t1": jnp.array([100.0, 200.0, 300.0])}, {"dt0": jnp.array([1.0, 0.5, 0.25])}],
    ids=["t1", "dt0"],
)
@pytest.mark.parametrize("via", ["solve", "run"])
def test_one_orbit_state_widened_by_its_times(kw, via):
    """Times that batch a one-orbit state solve it afresh, once per time.

    Three times match the three components, so splitting the state would fail.
    """
    solver = go.OrbitSolver()
    kw = dict(kw)  # pytest shares the parametrized dict between the two `via` cases
    t1 = kw.pop("t1", T1)
    state = solver.init(FIELD, OUTER, 0.0, None)
    if via == "solve":
        got = solver.solve(FIELD, state, u.Q(t1, "Myr"), **kw).ys[0][..., -1, :]
    else:
        got = solver.run(FIELD, state, t1, None, **kw).y[0]
    want = solver.solve(FIELD, OUTER, 0.0, t1, **kw).ys[0][..., -1, :]
    np.testing.assert_array_equal(got, want)


def test_batch_of_one_orbit_at_one_time_keeps_its_batch_axis():
    """With one save time, only the time axis is dropped, also for one orbit."""
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q([OUTER[0]], "kpc"), p=u.Q([OUTER[1]], "kpc/Myr"), t=u.Q(0.0, "Myr")
    )
    assert go.compute_orbit(POT, w0, u.Q([T1], "Myr")).shape == (1,)
    soln = go.OrbitSolver().solve(FIELD, w0, u.Q(T1, "Myr"), unbatch_time=True)
    w = gc.PhaseSpaceCoordinate.from_(soln, units=FIELD.units, frame=w0.frame)
    assert w.shape == (1,)


def test_empty_batch():
    """A batch of no orbits solves to an empty result."""
    qp0 = (jnp.zeros((0, 3)), jnp.zeros((0, 3)))
    soln = go.OrbitSolver().solve(FIELD, qp0, 0.0, T1)
    assert soln.ys[0].shape == (0, 1, 3)
    assert soln.ts.shape == (0, 1)


def test_run_an_empty_batch_twice():
    """One solve of an empty batch keeps a scalar time, so it can run again."""
    solver = go.OrbitSolver(loop_strategy=lstrat.NoLoop)
    qp0 = (jnp.zeros((0, 3)), jnp.zeros((0, 3)))
    state = solver.init(FIELD, qp0, 0.0, None)
    state = solver.run(FIELD, solver.run(FIELD, state, 100.0, None), T1, None)
    assert jnp.shape(state.t) == ()
    assert state.t == T1


def test_plain_diffrax_solution_converts_batch_first():
    """A `diffrax.diffeqsolve` solution has its batch after the times.

    The conversion goes by the shape of ``t0``, not of ``ys``: with as many
    orbits as save times both layouts have the same shape.
    """
    ts = jnp.array([50.0, 100.0])  # two save times for two orbits
    plain = dfx.diffeqsolve(
        FIELD.terms(go.OrbitSolver()),
        dfx.Dopri8(),
        0.0,
        100.0,
        None,
        BOTH,
        saveat=dfx.SaveAt(ts=ts, dense=True),
        stepsize_controller=dfx.PIDController(rtol=1e-8, atol=1e-8),
    )
    ours = go.OrbitSolver().solve(FIELD, BOTH, 0.0, 100.0, saveat=ts, dense=True)
    assert plain.ys[0].shape == ours.ys[0].shape == (2, 2, 3)
    want = ours.ys[0][..., 0]  # (orbit, time)
    for soln in (plain, ours):
        orbit = go.Orbit.from_(soln, units=POT.units, frame=gc.frames.simulation_frame)
        np.testing.assert_allclose(u.ustrip("kpc", orbit.q.x), want, rtol=1e-12)
        later = orbit(u.Q(ts, "Myr"))
        np.testing.assert_allclose(u.ustrip("kpc", later.q.x), want, rtol=1e-12)
        interp = go.PhaseSpaceInterpolation(soln.interpolation, units=POT.units)
        grid = interp.evaluate(u.Q(jnp.stack([ts, ts[::-1]]), "Myr"))
        assert grid.shape == (2, 2, 2)  # (orbit, *time)
        np.testing.assert_allclose(u.ustrip("kpc", grid.q.x[:, 1]), want[:, ::-1])


def test_vmapped_diffrax_solution_converts_batch_first():
    """A vmapped solve has its own batch first and the inner batch after T."""
    t0 = jnp.array([0.0, 10.0, 20.0])
    y0 = jax.tree.map(lambda x: jnp.stack([x] * 3), BOTH)  # (outer, inner, 3)

    def one(t0, y0):
        return dfx.diffeqsolve(
            FIELD.terms(go.OrbitSolver()),
            dfx.Dopri8(),
            t0,
            t0 + 100.0,
            None,
            y0,
            saveat=dfx.SaveAt(ts=t0 + jnp.array([50.0, 75.0, 100.0])),
            stepsize_controller=dfx.PIDController(rtol=1e-8, atol=1e-8),
        )

    w = gc.PhaseSpaceCoordinate.from_(
        jax.vmap(one)(t0, y0), units=POT.units, frame=gc.frames.simulation_frame
    )
    assert w.shape == (3, 2, 3)  # (outer, inner, time)
    ts = jnp.array([50.0, 75.0, 100.0])
    want_t = jnp.broadcast_to(t0[:, None, None] + ts, (3, 2, 3))
    np.testing.assert_array_equal(u.ustrip("Myr", w.t), want_t)
    want = go.OrbitSolver().solve(FIELD, BOTH, 0.0, 100.0, saveat=ts).ys[0][..., 0]
    np.testing.assert_allclose(u.ustrip("kpc", w.q.x[0]), want, rtol=1e-12)


def test_no_loop_with_batched_times_raises():
    """One system can't start each orbit at its own time."""
    with pytest.raises(ValueError, match="NoLoop"):
        _solver(lstrat.NoLoop).solve(FIELD, BOTH, jnp.array([0.0, 100.0]), T1)


def test_unbatch_time_squeezes_the_time_axis():
    """``unbatch_time`` drops a save-time axis of length 1, batch first."""
    soln = go.OrbitSolver().solve(FIELD, BOTH, 0.0, T1, unbatch_time=True)
    assert soln.ys[0].shape == (2, 3)
    assert soln.ts.shape == (2,)


def test_from_state_splits_the_solver_state():
    """A batched `init` state is split per orbit, and matches a fresh solve."""
    solver = _solver(lstrat.VMap)
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q(BOTH[0], "kpc"), p=u.Q(BOTH[1], "kpc/Myr"), t=u.Q(0.0, "Myr")
    )
    t1 = u.Q(T1, "Myr")
    got = solver.solve(FIELD, solver.init(FIELD, w0, None), t1).ys[0]
    want = solver.solve(FIELD, w0, t1).ys[0]
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    ("strategy", "want"),
    [(lstrat.NoLoop, lstrat.Determine), (lstrat.Scan, lstrat.Scan)],
    ids=["default", "explicit"],
)
def test_from_diffeqsolver(strategy, want):
    """`from_` keeps a chosen strategy and swaps diffraxtra's default for galax's."""
    diffeqsolver = dfxtra.DiffEqSolver(dfx.Dopri8(), loop_strategy=strategy)
    assert go.OrbitSolver.from_(diffeqsolver).loop_strategy is want
    assert go.OrbitSolver().loop_strategy is lstrat.Determine
