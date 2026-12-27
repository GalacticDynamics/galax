# ruff: noqa: ARG005

from dataclasses import replace

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import jaxmore.loop_strategies as lstrat
import optimistix as optx
import pytest

import diffraxtra as dfxtra
import unxt as u
from xmmutablemap import ImmutableMap

import galax.coordinates as gc
import galax.fields as gf
import galax.fields.utils as gfu
import galax.orbits as go
import galax.orbits._src.experimental as experimental
import galax.potential as gp
from galax.orbits import HamiltonianField


def shaped_allclose(x, y, **kwargs):
    return jnp.shape(x) == jnp.shape(y) and jnp.allclose(x, y, **kwargs)


@pytest.mark.parametrize("solver", [gf.Leapfrog()])
def test_symplectic_solvers(solver):
    dq_dt = dfx.ODETerm(lambda t, p, args: p)
    dp_dt = dfx.ODETerm(lambda t, q, args: -q)
    y0 = (1.0, -0.5)
    dt0 = 0.001
    sol1 = dfx.diffeqsolve(
        (dq_dt, dp_dt),
        solver,
        0,
        1,
        dt0,
        y0,
        max_steps=2000,
    )
    term_combined = dfx.ODETerm(lambda t, y, args: (y[1], -y[0]))
    sol2 = dfx.diffeqsolve(term_combined, dfx.Tsit5(), 0, 1, 0.001, y0)
    assert shaped_allclose(sol1.ys[0], sol2.ys[0])
    assert shaped_allclose(sol1.ys[1], sol2.ys[1])


def test_leapfrog_time_dependent_force():
    """The second kick must evaluate the force at ``t1`` (post-drift), not ``t0``.

    A time-independent force can't distinguish these -- galax's potentials are
    usually static, so this guards against a future refactor silently swapping
    the two.  With a time-dependent force, evaluating the second kick at the
    wrong time turns the O(h^2) global error into O(h).
    """
    dq_dt = dfx.ODETerm(lambda t, p, args: p)
    dp_dt = dfx.ODETerm(lambda t, q, args: -q + 0.3 * jnp.sin(2 * t))
    y0 = (1.0, -0.5)
    dt0 = 0.01

    sol = dfx.diffeqsolve((dq_dt, dp_dt), gf.Leapfrog(), 0, 1, dt0, y0, max_steps=1000)

    term_combined = dfx.ODETerm(lambda t, y, args: (y[1], -y[0] + 0.3 * jnp.sin(2 * t)))
    ref = dfx.diffeqsolve(
        term_combined,
        dfx.Tsit5(),
        0,
        1,
        0.0001,
        y0,
        stepsize_controller=dfx.PIDController(rtol=1e-10, atol=1e-10),
        max_steps=200_000,
    )

    # Correct: ~1.5e-5. A t0/t1 swap in the 2nd kick: ~1e-3. 1e-4 cleanly
    # separates the two with margin on both sides.
    assert jnp.abs(sol.ys[0][-1] - ref.ys[0][-1]) < 1e-4
    assert jnp.abs(sol.ys[1][-1] - ref.ys[1][-1]) < 1e-4


def test_leapfrog_conserves_energy_over_many_periods():
    """A symplectic integrator's energy error oscillates; it should not drift.

    Uses a step size coarse enough (50 steps/period) that the per-step error
    is easily visible, over enough periods that a bug breaking the symplectic
    structure (e.g. the drift step using the wrong velocity) would show up as
    unbounded growth rather than being masked by an overly accurate step.
    """
    dq_dt = dfx.ODETerm(lambda t, p, args: p)
    dp_dt = dfx.ODETerm(lambda t, q, args: -q)
    y0 = (1.0, 0.0)

    period = 2 * jnp.pi
    n_periods = 100
    dt0 = period / 50
    t1 = n_periods * period
    saveat = dfx.SaveAt(ts=jnp.linspace(0, t1, n_periods * 10))

    sol = dfx.diffeqsolve(
        (dq_dt, dp_dt),
        gf.Leapfrog(),
        0,
        t1,
        dt0,
        y0,
        saveat=saveat,
        max_steps=1_000_000,
    )
    q, p = sol.ys
    energy = 0.5 * p**2 + 0.5 * q**2
    rel_err = jnp.abs(energy - energy[0]) / energy[0]

    half = len(rel_err) // 2
    first_half_max = rel_err[:half].max()
    second_half_max = rel_err[half:].max()

    # Bounded, not growing: 100 periods in, the error is still the same order
    # as it was at the start (a non-symplectic or otherwise broken step blows
    # up by many orders of magnitude over this many periods -- see e.g. a
    # drift step using v0 instead of v_half).
    assert second_half_max < 5 * first_half_max
    assert second_half_max < 0.05


# ---------------------------------------------------------------------------
# Direction (GalacticDynamics/galax#963)


def _nfw_leapfrog(t0, t1, w0):
    """`OrbitSolver(Leapfrog)` on an NFW, fixed |dt| = 1 Myr, final state (6,)."""
    pot = gp.NFWPotential(m=1e12, r_s=15, units="galactic")
    solver = go.OrbitSolver(gf.Leapfrog(), stepsize_controller=dfx.ConstantStepSize())
    n = int(abs(t1 - t0))
    soln = solver.solve(
        HamiltonianField(pot),
        (w0[:3], w0[3:]),
        t0,
        t1,
        dt0=jnp.sign(t1 - t0) * 1.0,
        max_steps=n + 1,
    )
    return pot, jnp.concat([soln.ys[0].reshape(-1), soln.ys[1].reshape(-1)])


W0 = jnp.array([15.0, 0.0, 10.0, 0.0, 0.17, -0.05])


def test_leapfrog_backward():
    """t1 < t0 integrates backward: matches a hand-written KDK scan with h = -dt."""
    pot, w = _nfw_leapfrog(0.0, -1000.0, W0)

    def kdk(qp, _):
        q, p = qp
        h = -1.0
        p = p - 0.5 * h * pot._gradient(q, 0.0)
        q = q + h * p
        p = p - 0.5 * h * pot._gradient(q, 0.0)
        return (q, p), None

    (q, p), _ = jax.lax.scan(kdk, (W0[:3], W0[3:]), length=1000)
    assert jnp.allclose(w, jnp.concat([q, p]), rtol=1e-12, atol=0)


def test_leapfrog_round_trip():
    """Forward 1000 Myr then back returns the initial state to round-off."""
    _, w1 = _nfw_leapfrog(0.0, 1000.0, W0)
    _, w2 = _nfw_leapfrog(1000.0, 0.0, w1)
    assert jnp.max(jnp.abs(w2[:3] - W0[:3])) <= 1e-10
    assert jnp.max(jnp.abs(w2[3:] - W0[3:])) <= 1e-12


# ---------------------------------------------------------------------------
# A fixed step whose sign doesn't match the direction


def test_fixed_step_dt0_sign_follows_direction():
    """With a constant step, `dt0` sets the size; t0 -> t1 sets the direction."""
    field = HamiltonianField(gp.NFWPotential(m=1e12, r_s=15, units="galactic"))
    solver = go.OrbitSolver(gf.Leapfrog(), stepsize_controller=dfx.ConstantStepSize())
    y0 = (W0[:3], W0[3:])
    want = solver.solve(field, y0, 0.0, -100.0, dt0=-1.0, max_steps=101)
    got = solver.solve(field, y0, 0.0, -100.0, dt0=1.0, max_steps=101)
    assert jnp.array_equal(got.ys[0], want.ys[0])
    assert jnp.array_equal(got.ys[1], want.ys[1])


@pytest.mark.parametrize("method", ["solve", "run"])
def test_fixed_step_dt0_quantity(method):
    """A `unxt.Quantity` ``dt0`` is converted to the field's time unit."""
    field = HamiltonianField(gp.NFWPotential(m=1e12, r_s=15, units="galactic"))
    solver = go.OrbitSolver(gf.Leapfrog(), stepsize_controller=dfx.ConstantStepSize())
    y0 = (W0[:3], W0[3:])

    def ys(dt0):
        if method == "solve":
            return solver.solve(field, y0, 0.0, -100.0, dt0=dt0, max_steps=101).ys
        state = solver.init(field, y0, 0.0, None)
        return solver.run(field, state, -100.0, None, dt0=dt0, max_steps=101).y

    want, got = ys(1.0), ys(u.Q(1000, "kyr"))
    # Same steps; diffrax 0.7.1 and later round a Python float `dt0` and a traced
    # one differently, ~1e-15 apart. A wrong unit is off by orders of magnitude.
    assert jnp.allclose(got[0], want[0], rtol=0, atol=1e-12)
    assert jnp.allclose(got[1], want[1], rtol=0, atol=1e-12)


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["forward", "backward"])
def test_compute_orbit_fixed_step_dt0(sign):
    """`compute_orbit` passes ``dt0`` on, so a constant-step solver runs through it.

    It matches `OrbitSolver.solve` with the same ``dt0``. A
    `PhaseSpaceCoordinate` starting before ``ts[0]`` (in the direction of
    integration) takes a first leg to ``ts[0]``, here 20 steps of 0.5 Myr.
    """
    field = HamiltonianField(gp.NFWPotential(m=1e12, r_s=15, units="galactic"))
    solver = go.OrbitSolver(
        gf.Leapfrog(),
        stepsize_controller=dfx.ConstantStepSize(),
        max_steps=400,
    )
    ts = sign * jnp.linspace(10.0, 100.0, 10)
    dt0 = u.Q(0.5, "Myr")

    def via_solve(y0, t0):
        soln = solver.solve(
            field, y0, t0, ts[-1], saveat=dfx.SaveAt(ts=ts), dt0=0.5, unbatch_time=True
        )
        return jnp.concat(soln.ys, axis=-1)

    def via_compute(w0):
        orbit = go.compute_orbit(field, w0, u.Q(ts, "Myr"), solver=solver, dt0=dt0)
        q = [u.ustrip("kpc", getattr(orbit.q, c)) for c in "xyz"]
        p = [u.ustrip("kpc/Myr", getattr(orbit.p, c)) for c in "xyz"]
        return jnp.stack(q + p, axis=-1)

    q0, p0 = u.Q(W0[:3], "kpc"), u.Q(W0[3:], "kpc/Myr")

    # PhaseSpacePosition: w0 is at ts[0]
    got = via_compute(gc.PhaseSpacePosition(q=q0, p=p0))
    want = via_solve((W0[:3], W0[3:]), ts[0])
    assert jnp.allclose(got, want, rtol=1e-12, atol=0)

    # PhaseSpaceCoordinate: w0 is at t = 0, integrated to ts[0] first
    got = via_compute(gc.PhaseSpaceCoordinate(q=q0, p=p0, t=u.Q(0.0, "Myr")))
    leg0 = solver.solve(field, (W0[:3], W0[3:]), 0.0, ts[0], dt0=0.5, unbatch_time=True)
    want = via_solve(leg0.ys, ts[0])
    assert jnp.allclose(got, want, rtol=1e-12, atol=0)


def test_experimental_integrate_orbit_fixed_step_backward():
    """`experimental.integrate_orbit` (used by `StreamSimulator`) gets the same fix.

    A constant step with ``dt0 = +0.5`` integrates backward with steps of 0.5,
    matching a hand-written backward KDK scan.
    """
    pot = gp.NFWPotential(m=1e12, r_s=15, units="galactic")
    solver = dfxtra.DiffEqSolver(
        gf.Leapfrog(),
        stepsize_controller=dfx.ConstantStepSize(),
        max_steps=100,
    )
    soln = experimental.integrate_orbit(
        pot,
        (W0[:3], W0[3:]),
        0.0,
        -50.0,
        solver=solver,
        solver_kwargs=ImmutableMap({"dt0": 0.5}),
    )

    def kdk(qp, _):
        q, p = qp
        h = -0.5
        p = p - 0.5 * h * pot._gradient(q, 0.0)
        q = q + h * p
        p = p - 0.5 * h * pot._gradient(q, 0.0)
        return (q, p), None

    (q, p), _ = jax.lax.scan(kdk, (W0[:3], W0[3:]), length=100)
    assert jnp.allclose(soln.ys[0][-1], q, rtol=1e-12, atol=0)
    assert jnp.allclose(soln.ys[1][-1], p, rtol=1e-12, atol=0)


# One force evaluation per step


class _TwoEvalLeapfrog(gf.Leapfrog):
    """Reference: the same KDK step, evaluating the force twice per step."""

    def init(self, terms, t0, t1, y0, args):
        return None

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        f, g = terms
        q0, p0 = y0
        cf, cg = f.contr(t0, t1), g.contr(t0, t1)
        p_half = p0 + g.vf_prod(t0, q0, args, 0.5 * cg)
        q1 = q0 + f.vf_prod(t0, p_half, args, cf)
        p1 = p_half + g.vf_prod(t1, q1, args, 0.5 * cg)
        y1 = (q1, p1)
        return y1, None, {"y0": y0, "y1": y1}, None, dfx.RESULTS.successful


def _counting_force():
    """Return a force -q that records each evaluation, and the record."""
    n_evals = []

    def force(t, q, args):
        jax.debug.callback(lambda: n_evals.append(1))
        return -q

    return force, n_evals


def test_leapfrog_one_force_evaluation_per_step():
    """The end-of-step force is reused as the next step's start force."""
    force, n_evals = _counting_force()

    dfx.diffeqsolve(
        (dfx.ODETerm(lambda t, p, args: p), dfx.ODETerm(force)),
        gf.Leapfrog(),
        0.0,
        1.0,
        0.1,
        (1.0, -0.5),
        stepsize_controller=dfx.ConstantStepSize(),
        max_steps=20,
    )
    jax.effects_barrier()
    assert len(n_evals) == 11  # one at the start, then one per step


class _ConstantStep(dfx.AbstractAdaptiveStepSizeController):
    """A constant step size that `ClipStepSizeController` accepts.

    diffrax 0.7.1 and later only wrap adaptive controllers in
    `ClipStepSizeController`. This steps by `dt0` and ignores tolerances.
    """

    rtol: float = 0.0
    atol: float = 0.0
    norm: object = None

    def wrap(self, direction):
        return self

    def init(self, terms, t0, t1, y0, dt0, args, func, error_order):
        return t0 + dt0, dt0

    def adapt_step_size(
        self, t0, t1, y0, y1_candidate, args, y_error, error_order, controller_state
    ):
        return (
            True,
            t1,
            t1 + controller_state,
            False,
            controller_state,
            dfx.RESULTS.successful,
        )


def _smooth(t, q, args):
    return -q + 0.3 * jnp.sin(2 * t)


def _jumpy(t, q, args):  # a jump at 0.55, plus smooth time dependence
    return -q + jnp.where(t > 0.55, 1.0, 0.0) + 0.3 * jnp.sin(2 * t)


@pytest.mark.parametrize(
    ("force", "t1", "dt0", "controller"),
    [
        (_smooth, 1.0, 0.01, dfx.ConstantStepSize()),
        (_smooth, -1.0, -0.01, dfx.ConstantStepSize()),
        (
            _jumpy,
            1.0,
            0.1,
            dfx.ClipStepSizeController(_ConstantStep(), jump_ts=jnp.array([0.55])),
        ),
    ],
    ids=["forward", "backward", "jump"],
)
def test_leapfrog_reused_force_matches_two_evaluations(force, t1, dt0, controller):
    """Reusing the force changes nothing, forward, backward, or after a jump."""
    terms = (dfx.ODETerm(lambda t, p, args: p), dfx.ODETerm(force))
    kw = {"stepsize_controller": controller, "max_steps": 200}
    got = dfx.diffeqsolve(terms, gf.Leapfrog(), 0.0, t1, dt0, (1.0, -0.5), **kw)
    ref = dfx.diffeqsolve(terms, _TwoEvalLeapfrog(), 0.0, t1, dt0, (1.0, -0.5), **kw)
    assert jnp.allclose(got.ys[0], ref.ys[0], rtol=1e-13, atol=0)
    assert jnp.allclose(got.ys[1], ref.ys[1], rtol=1e-13, atol=0)


def test_leapfrog_one_force_evaluation_per_step_under_vmap():
    """Under vmap with possible jumps but none taken, still one force per step.

    The callback has no batched arguments, so it fires once per batched
    evaluation. Without `unvmap_any`, the recompute would run every step.
    """
    force, n_evals = _counting_force()

    def solve(t_jump):
        return dfx.diffeqsolve(
            (dfx.ODETerm(lambda t, p, args: p), dfx.ODETerm(force)),
            gf.Leapfrog(),
            0.0,
            1.0,
            0.1,
            (1.0, -0.5),
            stepsize_controller=dfx.ClipStepSizeController(
                _ConstantStep(), jump_ts=jnp.atleast_1d(t_jump)
            ),
            max_steps=20,
        ).ys

    # A batched jump time makes `made_jump` batched; none is reached.
    jax.vmap(solve)(jnp.array([5.0, 6.0, 7.0, 8.0]))
    jax.effects_barrier()
    assert len(n_evals) == 11


def test_leapfrog_orbitsolver_step_after_run():
    """`OrbitSolver.run` keeps no solver state; the next `step` still works."""
    field = go.HamiltonianField(gp.NFWPotential(m=1e12, r_s=15, units="galactic"))
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q(W0[:3], "kpc"), p=u.Q(W0[3:], "kpc/Myr"), t=u.Q(0.0, "Myr")
    )
    out = []
    for leapfrog in (gf.Leapfrog(), _TwoEvalLeapfrog()):
        solver = go.OrbitSolver(
            solver=leapfrog, stepsize_controller=dfx.ConstantStepSize(), max_steps=200
        )
        state = solver.run(
            field, solver.init(field, w0, None), u.Q(50, "Myr"), None, dt0=1.0
        )
        out.append(solver.step(field, state, u.Q(60, "Myr"), None).y)
    assert jnp.allclose(out[0][0], out[1][0], rtol=1e-13, atol=0)
    assert jnp.allclose(out[0][1], out[1][1], rtol=1e-13, atol=0)


@pytest.mark.parametrize(
    "solver",
    [gf.Leapfrog(), None],
    ids=["leapfrog", "default"],
)
def test_solve_from_init_state_with_batched_t1(solver):
    """A state from `OrbitSolver.init` solves to a batched end time.

    The batched solve is split per particle, so the stored solver state, which
    is batched over both particles, can't be reused as is.
    """
    field = go.HamiltonianField(
        gp.HernquistPotential(m_tot=1e12, r_s=5, units="galactic")
    )
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q([[8.0, 0, 9], [9, 0, 3]], "kpc"),
        p=u.Q([[0.0, 220, 0], [0, 200, 10]], "km/s"),
        t=u.Q(0.0, "Myr"),
    )
    t1 = u.Q([100.0, 50.0], "Myr")
    if solver is None:
        s, kw = go.OrbitSolver(), {}
    else:
        s = go.OrbitSolver(solver, stepsize_controller=dfx.ConstantStepSize())
        kw = {"dt0": 0.5}
    got = s.solve(field, s.init(field, w0, None), t1, **kw).ys
    want = s.solve(field, w0, t1, **kw).ys
    assert jnp.allclose(got[0], want[0], rtol=1e-13, atol=0)
    assert jnp.allclose(got[1], want[1], rtol=1e-13, atol=0)


def test_solve_from_state_reuses_the_stored_force(monkeypatch, request):
    """An unbatched solve from a saved state reuses its force: 10 steps, 10 forces."""
    n_evals = []
    dv_dt = HamiltonianField.dv_dt

    def counted(self, t, q, args):
        jax.debug.callback(lambda: n_evals.append(1))
        return dv_dt(self, t, q, args)

    monkeypatch.setattr(HamiltonianField, "dv_dt", counted)
    # The patched method isn't part of the jit cache key: drop compiled solves
    # so this one retraces with the counter, and drop the counted trace after
    # the test so no later solve reuses it.
    jax.clear_caches()
    request.addfinalizer(jax.clear_caches)

    field = go.HamiltonianField(
        gp.HernquistPotential(m_tot=1e12, r_s=5, units="galactic")
    )
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q([8.0, 0, 9], "kpc"), p=u.Q([0.0, 220, 0], "km/s"), t=u.Q(0.0, "Myr")
    )
    solver = go.OrbitSolver(gf.Leapfrog(), stepsize_controller=dfx.ConstantStepSize())
    state = solver.init(field, w0, None)
    jax.effects_barrier()
    n_evals.clear()
    solver.solve(field, state, u.Q(100.0, "Myr"), dt0=10.0).ys[0].block_until_ready()
    jax.effects_barrier()
    assert len(n_evals) == 10


# ===================================================================
# Adaptive step sizes


def _kepler(t, q, args):
    return -q / jnp.sum(q**2, axis=-1, keepdims=True) ** 1.5


KEPLER_TERMS = (dfx.ODETerm(lambda t, p, args: p), dfx.ODETerm(_kepler))


def _kepler_y0(e):
    """Pericentre of a G M = 1, a = 1 Kepler orbit of eccentricity ``e``."""
    return (jnp.array([1.0 - e, 0.0]), jnp.array([0.0, jnp.sqrt((1 + e) / (1 - e))]))


def _exact_step(y0, t0, t1, terms=KEPLER_TERMS):
    """Return the flow of ``terms`` from ``y0`` over ``[t0, t1]``, to about 1e-14."""
    f, g = terms
    term = dfx.ODETerm(lambda t, y, args: (f.vf(t, y[1], args), g.vf(t, y[0], args)))
    sol = dfx.diffeqsolve(
        term,
        dfx.Dopri8(),
        t0,
        t1,
        (t1 - t0) / 8,
        y0,
        stepsize_controller=dfx.PIDController(rtol=1e-14, atol=1e-14),
        max_steps=10_000,
    )
    return jax.tree.map(lambda x: x[-1], sol.ys)


def test_leapfrog_is_adaptive():
    """`Leapfrog` gives an order-3 error estimate, so `PIDController` takes it."""
    solver = gf.Leapfrog()
    assert isinstance(solver, dfx.AbstractAdaptiveSolver)
    assert solver.order(KEPLER_TERMS) == 2
    assert solver.error_order(KEPLER_TERMS) == 3


def _one_step_with_history(y0, h, terms=KEPLER_TERMS):
    """Take a step of size ``h`` from ``y0``, then the measured step of size ``h``.

    Returns the measured step's start state, end state and error estimate.
    """
    solver = gf.Leapfrog()
    state = solver.init(terms, 0.0, h, y0, None)
    y_h, _, _, state, _ = solver.step(terms, 0.0, h, y0, None, state, made_jump=False)
    y_2h, err, _, _, _ = solver.step(terms, h, 2 * h, y_h, None, state, made_jump=False)
    return y_h, y_2h, err


def test_leapfrog_error_estimate_scales_with_order():
    """Both parts of the estimate shrink as ``h**3`` and match the true error.

    The measured step has history, so both parts use their order-3 formulas.
    """
    y0 = _exact_step(_kepler_y0(0.5), 0.0, 0.7)  # off pericentre: all terms on
    hs = 0.04 * 2.0 ** -jnp.arange(5)
    est, true = [], []
    for h in hs:
        y_h, y_2h, err = _one_step_with_history(y0, h)
        exact = _exact_step(y_h, h, 2 * h)
        est.append([jnp.linalg.norm(e) for e in err])
        true.append([jnp.linalg.norm(a - b) for a, b in zip(y_2h, exact, strict=True)])
        rel = [
            jnp.linalg.norm(e - (a - b)) / jnp.linalg.norm(a - b)
            for e, a, b in zip(err, y_2h, exact, strict=True)
        ]
    est, true = jnp.log(jnp.array(est)), jnp.log(jnp.array(true))
    for part in (0, 1):
        slope = jnp.polyfit(jnp.log(hs), est[:, part], 1)[0]
        assert abs(slope - 3) < 0.2, (part, slope)
        assert abs(jnp.polyfit(jnp.log(hs), true[:, part], 1)[0] - 3) < 0.2
    # At the smallest step the estimate is the true error to 2% (0.7% sampled).
    assert max(rel) < 0.02, rel


@pytest.mark.parametrize("m", [0.25, 4.0])
def test_leapfrog_error_estimate_with_mass(m):
    """With ``dq/dt = p / m`` the estimate is still the true error.

    The ``q`` error goes through ``f``'s derivative, here ``1 / m``.
    """
    terms = (dfx.ODETerm(lambda t, p, args: p / m), dfx.ODETerm(_kepler))
    y0 = (jnp.array([0.6, 0.3]), m * jnp.array([0.2, 1.0]))
    h = 1e-3
    y_h, y_2h, err = _one_step_with_history(y0, h, terms)
    exact = _exact_step(y_h, h, 2 * h, terms)
    for e, y, ex in zip(err, y_2h, exact, strict=True):
        true = y - ex
        assert jnp.linalg.norm(e - true) < 0.02 * jnp.linalg.norm(true)


@pytest.mark.parametrize("t1", [10.0, -10.0], ids=["forward", "backward"])
def test_leapfrog_fixed_step_bitwise(t1):
    """With fixed steps, every state is bit-for-bit the plain step's."""
    kw = {
        "stepsize_controller": dfx.ConstantStepSize(),
        "saveat": dfx.SaveAt(steps=True),
        "max_steps": 1000,
    }
    y0 = _kepler_y0(0.5)
    dt0 = jnp.copysign(0.0137, t1)
    got = dfx.diffeqsolve(KEPLER_TERMS, gf.Leapfrog(), 0.0, t1, dt0, y0, **kw).ys
    want = dfx.diffeqsolve(KEPLER_TERMS, _TwoEvalLeapfrog(), 0.0, t1, dt0, y0, **kw).ys
    assert jnp.array_equal(got[0], want[0], equal_nan=True)
    assert jnp.array_equal(got[1], want[1], equal_nan=True)


def test_leapfrog_error_estimate_dtype():
    """A float32 step gives a float32 error estimate."""
    y0 = jax.tree.map(lambda x: x.astype(jnp.float32), _kepler_y0(0.5))
    t0, t1 = jnp.float32(0.0), jnp.float32(0.01)
    solver = gf.Leapfrog()
    state = solver.init(KEPLER_TERMS, t0, t1, y0, None)
    y1, err, _, state, _ = solver.step(
        KEPLER_TERMS, t0, t1, y0, None, state, made_jump=False
    )
    _, err2, _, _, _ = solver.step(
        KEPLER_TERMS, t1, 2 * t1, y1, None, state, made_jump=False
    )
    for e in (*err, *err2):
        assert e.dtype == jnp.float32


def test_leapfrog_adaptive_gradient_is_finite():
    """`jax.grad` through an adaptive solve is finite."""

    def final_x(vy0):
        y0 = (jnp.array([0.5, 0.0]), jnp.array([0.0, vy0]))
        sol = dfx.diffeqsolve(
            KEPLER_TERMS,
            gf.Leapfrog(),
            0.0,
            3.0,
            0.01,
            y0,
            stepsize_controller=dfx.PIDController(rtol=1e-8, atol=1e-8),
            max_steps=100_000,
        )
        return sol.ys[0][-1, 0]

    grad = jax.grad(final_x)(jnp.sqrt(3.0))
    assert jnp.isfinite(grad)


def test_leapfrog_step_without_init():
    """``solver_state=None`` is a fresh start: the first-order fallback estimate."""
    y0 = _kepler_y0(0.5)
    h = 0.01
    solver = gf.Leapfrog()
    y1, err, _, _, _ = solver.step(
        KEPLER_TERMS, 0.0, h, y0, None, None, made_jump=False
    )
    a0, a1 = _kepler(0.0, y0[0], None), _kepler(h, y1[0], None)
    assert jnp.allclose(err[0], -(h**2) / 6 * (a1 - a0), rtol=1e-12, atol=0)
    assert jnp.allclose(err[1], h / 2 * (a1 - a0), rtol=1e-12, atol=0)


@pytest.mark.parametrize("k", [0.0, -0.01], ids=["no-history", "reversed"])
def test_leapfrog_error_estimate_gradient_without_history(k):
    """The estimate's gradient is finite on a step with no usable history.

    With ``k = 0`` the ``h / k`` term, and with ``k = -h`` the ``h + k``
    denominator, would put NaN in the gradient of the unused branch.
    (`PIDController` stops gradients through the error, so a solve can't see it.)
    """
    y0 = _kepler_y0(0.5)
    solver = gf.Leapfrog()
    state = solver.init(KEPLER_TERMS, 0.0, 0.01, y0, None)._replace(k=jnp.asarray(k))

    def p_err(t1):
        _, err, _, _, _ = solver.step(
            KEPLER_TERMS, 0.0, t1, y0, None, state, made_jump=False
        )
        return jnp.sum(err[1])

    assert jnp.isfinite(jax.grad(p_err)(0.01))


def test_leapfrog_init_at_integer_times_stores_a_floating_control():
    """An integer time gives a floating control, which later steps don't truncate."""
    state = gf.Leapfrog().init(KEPLER_TERMS, 0, 0, _kepler_y0(0.5), None)
    assert jnp.issubdtype(state.k.dtype, jnp.inexact)


def test_leapfrog_error_estimate_jump_per_lane():
    """Under `jax.vmap` only the lane that jumped drops its history."""
    y0 = _kepler_y0(0.5)
    h = 0.01
    solver = gf.Leapfrog()
    state = solver.init(KEPLER_TERMS, 0.0, h, y0, None)
    y_h, _, _, state, _ = solver.step(
        KEPLER_TERMS, 0.0, h, y0, None, state, made_jump=False
    )

    def err(solver_state, *, made_jump):
        return solver.step(
            KEPLER_TERMS, h, 2 * h, y_h, None, solver_state, made_jump=made_jump
        )[1]

    got = jax.vmap(lambda j: err(state, made_jump=j))(jnp.array([True, False]))
    fresh = err(None, made_jump=False)
    with_history = err(state, made_jump=False)
    assert not jnp.allclose(fresh[1], with_history[1])
    for lane, want in ((0, fresh), (1, with_history)):
        for g, w in zip(got, want, strict=True):
            assert jnp.allclose(g[lane], w, rtol=1e-12, atol=0)


class _PerRowTerm(dfx.ODETerm):
    """One control per row, broadcast by `prod` (as the stream spray's terms do)."""

    scale: jax.Array

    def contr(self, t0, t1, **kwargs):
        return (t1 - t0) * self.scale

    def prod(self, vf, control):
        return jax.tree.map(lambda v: v * control[:, None], vf)


def test_leapfrog_error_estimate_per_row_control():
    """With one control per row, each row's estimate is its own lone step's."""
    scale = jnp.array([1.0, 0.5])
    terms = tuple(_PerRowTerm(term.vector_field, scale) for term in KEPLER_TERMS)
    y0 = _kepler_y0(0.5)
    y0s = tuple(jnp.stack([x, x]) for x in y0)
    solver, h = gf.Leapfrog(), 0.01
    state = solver.init(terms, 0.0, h, y0s, None)
    y1, err1, _, state, _ = solver.step(
        terms, 0.0, h, y0s, None, state, made_jump=False
    )
    _, err2, _, _, _ = solver.step(terms, h, 2 * h, y1, None, state, made_jump=False)
    for row, s in enumerate(scale):
        _, lone1, _, _, _ = solver.step(
            KEPLER_TERMS, 0.0, h * s, y0, None, None, made_jump=False
        )
        _, _, lone2 = _one_step_with_history(y0, h * s)
        for got, want in zip((*err1, *err2), (*lone1, *lone2), strict=True):
            assert jnp.allclose(got[row], want, rtol=1e-12, atol=1e-18)


def test_leapfrog_one_force_evaluation_per_step_adaptive():
    """Under `PIDController`, one force per accepted or rejected step."""
    force, n_evals = _counting_force()
    sol = dfx.diffeqsolve(
        (dfx.ODETerm(lambda t, p, args: p), dfx.ODETerm(force)),
        gf.Leapfrog(),
        0.0,
        10.0,
        0.5,
        (1.0, -0.5),
        stepsize_controller=dfx.PIDController(rtol=1e-6, atol=1e-6),
        max_steps=10_000,
    )
    jax.effects_barrier()
    n_steps = sol.stats["num_accepted_steps"] + sol.stats["num_rejected_steps"]
    assert sol.stats["num_rejected_steps"] > 0  # the count covers rejections
    assert len(n_evals) == 1 + int(n_steps)


def _step_errors(ts, ys, vf, rtol, atol):
    """Return the true local error of every step, normalized as `PIDController` does.

    ``ts`` and ``ys`` hold the start and every step's end
    (``SaveAt(t0=True, steps=True)``, padded with ``inf``). Each step is
    retaken from its start with a tight `Dopri8`, and its error is divided by
    ``atol + rtol * max(|y0|, |y1|)`` and RMS-normed over the state.
    """
    n = int(jnp.sum(jnp.isfinite(ts)))
    ts, ys = ts[:n], jax.tree.map(lambda y: y[:n], ys)
    terms = (
        dfx.ODETerm(lambda t, p, args: p),
        dfx.ODETerm(lambda t, q, args: vf(t, q)),
    )

    def exact(t0, t1, y0):
        return _exact_step(y0, t0, t1, terms)

    y0s, y1s = jax.tree.map(lambda y: y[:-1], ys), jax.tree.map(lambda y: y[1:], ys)
    err = jax.tree.map(jnp.subtract, y1s, jax.vmap(exact)(ts[:-1], ts[1:], y0s))

    def norm(y0, y1, e):
        scale = jax.tree.map(
            lambda a, b: atol + rtol * jnp.maximum(jnp.abs(a), jnp.abs(b)), y0, y1
        )
        return optx.rms_norm(jax.tree.map(jnp.divide, e, scale))

    return jax.vmap(norm)(y0s, y1s, err)


STEPS = dfx.SaveAt(t0=True, steps=True)
# Every step's true error, normalized as `PIDController` measures it, is below
# this. The largest sampled is 1.13: Kepler e = 0.3-0.97 both ways, an NFW
# orbit, and a jumping force, at tolerances 1e-5 to 1e-10.
STEP_ERROR_BOUND = 2.0


@pytest.mark.parametrize("tol", [1e-6, 1e-9])
@pytest.mark.parametrize("t1", [2 * jnp.pi, -2 * jnp.pi], ids=["forward", "backward"])
def test_leapfrog_adaptive_meets_tolerance_kepler(t1, tol):
    """An e = 0.9 Kepler orbit: every accepted step is within twice the tolerance."""
    sol = dfx.diffeqsolve(
        KEPLER_TERMS,
        gf.Leapfrog(),
        0.0,
        t1,
        jnp.copysign(1e-3, t1),
        _kepler_y0(0.9),
        stepsize_controller=dfx.PIDController(rtol=tol, atol=tol),
        saveat=STEPS,
        max_steps=100_000,
    )
    errs = _step_errors(sol.ts, sol.ys, lambda t, q: _kepler(t, q, None), tol, tol)
    assert errs.max() < STEP_ERROR_BOUND, errs.max()


@pytest.mark.parametrize("tol", [1e-6, 1e-9])
def test_leapfrog_adaptive_meets_tolerance_nfw(tol):
    """An NFW orbit through `OrbitSolver`: every step is within twice the tolerance.

    `compute_orbit` takes the same solver.
    """
    pot = gp.NFWPotential(m=1e12, r_s=15, units="galactic")
    field = HamiltonianField(pot)
    solver = go.OrbitSolver(
        gf.Leapfrog(), stepsize_controller=dfx.PIDController(rtol=tol, atol=tol)
    )
    sol = solver.solve(
        field, (W0[:3], W0[3:]), 0.0, 2000.0, dt0=1.0, saveat=STEPS, max_steps=100_000
    )
    errs = _step_errors(sol.ts, sol.ys, lambda t, q: field.dv_dt(t, q, None), tol, tol)
    assert errs.max() < STEP_ERROR_BOUND, errs.max()

    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q(W0[:3], "kpc"), p=u.Q(W0[3:], "kpc/Myr"), t=u.Q(0.0, "Myr")
    )
    orbit = go.compute_orbit(
        pot, w0, u.Q(jnp.linspace(0.0, 2000.0, 5), "Myr"), solver=solver, dt0=1.0
    )
    final = jnp.array([u.ustrip("kpc", getattr(orbit.q, c))[-1] for c in "xyz"])
    last = int(jnp.sum(jnp.isfinite(sol.ts))) - 1
    assert jnp.allclose(final, sol.ys[0][last], rtol=1e-10, atol=0)


def test_leapfrog_adaptive_jump_ts_under_vmap():
    """Steps after a jump in the force meet the tolerance, per vmapped lane.

    The force jumps at 0.55. Dropping the history at the jump is checked
    directly by `test_leapfrog_error_estimate_jump_per_lane`.
    """
    tol = 1e-8

    def solve(q0):
        return dfx.diffeqsolve(
            (dfx.ODETerm(lambda t, p, args: p), dfx.ODETerm(_jumpy)),
            gf.Leapfrog(),
            0.0,
            2.0,
            0.01,
            (q0, -0.5),
            stepsize_controller=dfx.ClipStepSizeController(
                dfx.PIDController(rtol=tol, atol=tol), jump_ts=jnp.array([0.55])
            ),
            saveat=STEPS,
            max_steps=10_000,
        )

    sols = jax.vmap(solve)(jnp.array([1.0, 0.3]))
    for ts, q, p in zip(sols.ts, *sols.ys, strict=True):
        errs = _step_errors(ts, (q, p), lambda t, q: _jumpy(t, q, None), tol, tol)
        assert errs.max() < STEP_ERROR_BOUND, errs.max()


def test_leapfrog_adaptive_no_worse_than_fixed():
    """On an e = 0.9 orbit, adaptive steps beat fixed steps at equal force counts."""
    y0, period = _kepler_y0(0.9), 2 * jnp.pi
    adaptive = dfx.diffeqsolve(
        KEPLER_TERMS,
        gf.Leapfrog(),
        0.0,
        period,
        1e-3,
        y0,
        stepsize_controller=dfx.PIDController(rtol=1e-9, atol=1e-9),
        max_steps=100_000,
    )
    stats = adaptive.stats
    n_forces = 1 + int(stats["num_accepted_steps"] + stats["num_rejected_steps"])
    fixed = dfx.diffeqsolve(
        KEPLER_TERMS,
        gf.Leapfrog(),
        0.0,
        period,
        period / (n_forces - 1),
        y0,
        stepsize_controller=dfx.ConstantStepSize(),
        max_steps=n_forces,
    )

    def error(sol):
        return max(
            jnp.abs(y[-1] - y_0).max() for y, y_0 in zip(sol.ys, y0, strict=True)
        )

    assert error(adaptive) < error(fixed)


# The error estimate turned off for fixed steps


def _spy():
    """Make a `Leapfrog` that records ``error_estimate`` when a step is traced.

    Each call makes a new class, so jit's cache never hides its steps.
    """
    seen = []

    class Spy(gf.Leapfrog):
        def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
            seen.append(self.error_estimate)
            return super().step(terms, t0, t1, y0, args, solver_state, made_jump)

    return Spy(), seen


def test_leapfrog_without_error_estimate():
    """``error_estimate=False``: the state is the force, the steps are the same."""
    y0 = _kepler_y0(0.5)
    solver = gf.Leapfrog(error_estimate=False)
    state = solver.init(KEPLER_TERMS, 0.0, 0.01, y0, None)
    assert jnp.array_equal(state, _kepler(0.0, y0[0], None))
    y1, err, _, state, _ = solver.step(
        KEPLER_TERMS, 0.0, 0.01, y0, None, state, made_jump=False
    )
    assert err is None
    want = gf.Leapfrog().step(KEPLER_TERMS, 0.0, 0.01, y0, None, None, made_jump=False)
    assert all(jnp.array_equal(a, b) for a, b in zip(y1, want[0], strict=True))
    assert jnp.array_equal(state, _kepler(0.01, y1[0], None))


def test_leapfrog_without_error_estimate_rejects_adaptive_steps():
    """An adaptive controller raises rather than step without an estimate."""
    with pytest.raises(RuntimeError, match="does not provide error estimates"):
        dfx.diffeqsolve(
            KEPLER_TERMS,
            gf.Leapfrog(error_estimate=False),
            0.0,
            1.0,
            0.01,
            _kepler_y0(0.5),
            stepsize_controller=dfx.PIDController(rtol=1e-6, atol=1e-6),
        )


@pytest.mark.parametrize(
    ("controller", "want"),
    [
        (dfx.ConstantStepSize(), False),
        (dfx.StepTo(ts=jnp.linspace(0.0, 1.0, 5)), False),
        (dfx.PIDController(rtol=1e-6, atol=1e-6), True),
        (
            dfx.ClipStepSizeController(
                dfx.PIDController(rtol=1e-6, atol=1e-6), step_ts=jnp.array([0.5])
            ),
            True,
        ),
    ],
    ids=["constant", "step-to", "pid", "clip-pid"],
)
def test_drop_unread_estimate(controller, want):
    """Fixed-step controllers turn the estimate off; adaptive ones keep it."""
    solver = gfu.drop_unread_estimate(gf.Leapfrog(), controller)
    assert isinstance(solver, gf.Leapfrog)
    assert solver.error_estimate is want
    dopri = dfx.Dopri5()
    assert gfu.drop_unread_estimate(dopri, controller) is dopri


def test_drop_unread_estimate_keeps_subclass_without_the_argument():
    """A subclass whose ``__init__`` takes no ``error_estimate`` is kept as is."""

    class Tagged(gf.Leapfrog):
        tag: int = eqx.field(static=True)

        def __init__(self, tag):
            self.tag = tag

    solver = Tagged(7)
    assert gfu.drop_unread_estimate(solver, dfx.ConstantStepSize()) is solver


def test_drop_unread_estimate_keeps_diffeqsolver_subclass_without_the_argument():
    """A `DiffEqSolver` subclass whose ``__init__`` sets its controller is kept."""

    class Fixed(dfxtra.DiffEqSolver):
        def __init__(self, solver):
            super().__init__(solver, stepsize_controller=dfx.ConstantStepSize())

    solver = Fixed(gf.Leapfrog())
    assert gfu.drop_unread_estimate(solver) is solver


def test_drop_unread_estimate_keeps_a_preset_inner_solver():
    """A `DiffEqSolver` subclass that pins its solver (``init=False``) is kept."""

    class Preset(dfxtra.DiffEqSolver):
        solver: dfx.AbstractSolver = eqx.field(default_factory=gf.Leapfrog, init=False)

    solver = Preset(stepsize_controller=dfx.ConstantStepSize())
    assert gfu.drop_unread_estimate(solver) is solver


@pytest.mark.parametrize(
    "controller",
    [dfx.ConstantStepSize(), dfx.PIDController(rtol=1e-6, atol=1e-6)],
    ids=["constant", "pid"],
)
def test_drop_unread_estimate_keeps_a_wrapped_leapfrog(controller):
    """A wrapped Leapfrog comes back unchanged, though diffrax's isinstance matches."""
    solver = dfx.HalfSolver(gf.Leapfrog())
    assert gfu.drop_unread_estimate(solver, controller) is solver


def test_orbitsolver_solves_with_a_wrapped_leapfrog():
    """`HalfSolver(Leapfrog())` with a PID controller solves, as it did before."""
    pid = dfx.PIDController(rtol=1e-6, atol=1e-6)
    solver = go.OrbitSolver(dfx.HalfSolver(gf.Leapfrog()), stepsize_controller=pid)
    pot = gp.KeplerPotential(m_tot=1e11, units="galactic")
    w0 = (jnp.array([20.0, 0, 0]), jnp.array([0, 0.04, 0]))
    soln = solver.solve(go.HamiltonianField(pot), w0, 0.0, 100.0, dt0=1.0)
    assert soln.result == dfx.RESULTS.successful


def test_leapfrog_subclass_adds_a_required_field():
    """A subclass may add a field without a default, as before the switch."""

    class Tagged(gf.Leapfrog):
        tag: int = eqx.field(static=True)

    solver = gfu.drop_unread_estimate(Tagged(7), dfx.ConstantStepSize())
    assert (solver.tag, solver.error_estimate) == (7, False)


@pytest.mark.parametrize("loop", [lstrat.Scan, lstrat.VMap])
@pytest.mark.parametrize(
    ("controller", "want"),
    [(dfx.ConstantStepSize(), False), (dfx.PIDController(rtol=1e-6, atol=1e-6), True)],
    ids=["fixed", "adaptive"],
)
def test_orbitsolver_drops_unread_estimate(loop, controller, want):
    """`OrbitSolver` steps a batch without the estimate when its steps are fixed."""
    spy, seen = _spy()
    solver = go.OrbitSolver(spy, stepsize_controller=controller, max_steps=1000)
    pot = gp.KeplerPotential(m_tot=1e11, units="galactic")
    w0 = (
        jnp.array([[20.0, 0, 0], [15, 0, 0]]),
        jnp.array([[0, 0.04, 0], [0, 0.05, 0]]),
    )
    # Batched times: scalar ones take the scalar solve, whatever the loop.
    t0, t1 = jnp.zeros(2), jnp.full(2, 100.0)
    solver.solve(loop, go.HamiltonianField(pot), w0, t0, t1, dt0=1.0)
    assert set(seen) == {want}


def test_orbitsolver_keeps_estimate_for_a_controller_swapped_in():
    """A fixed-step `OrbitSolver` given an adaptive controller later still adapts."""
    spy, seen = _spy()
    fixed = go.OrbitSolver(spy, stepsize_controller=dfx.ConstantStepSize())
    solver = replace(fixed, stepsize_controller=dfx.PIDController(rtol=1e-6, atol=1e-6))
    pot = gp.KeplerPotential(m_tot=1e11, units="galactic")
    w0 = (jnp.array([20.0, 0, 0]), jnp.array([0, 0.04, 0]))
    solver.solve(go.HamiltonianField(pot), w0, 0.0, 100.0, dt0=1.0)
    assert set(seen) == {True}


def test_diffeqsolver_on_field_drops_unread_estimate():
    """A `DiffEqSolver` called on a field steps without the estimate when fixed.

    `integrate_field`, `OrbitSolver` and the experimental `integrate_orbit` all
    solve through this call.
    """
    spy, seen = _spy()
    field = go.HamiltonianField(gp.KeplerPotential(m_tot=1e11, units="galactic"))
    solver = dfxtra.DiffEqSolver(spy, stepsize_controller=dfx.ConstantStepSize())
    solver(field, 0.0, 10.0, 1.0, (jnp.array([20.0, 0, 0]), jnp.array([0, 0.04, 0])))
    assert set(seen) == {False}


@pytest.mark.parametrize(
    ("saved", "resumed"), [(True, False), (False, True)], ids=["on-off", "off-on"]
)
def test_leapfrog_state_from_other_setting_raises(saved, resumed):
    """A state saved with the other ``error_estimate`` raises a clear error.

    One orbit's force is a (3,) array, which a tuple unpacking would split.
    """
    y0 = _kepler_y0(0.5)
    state = gf.Leapfrog(error_estimate=saved).init(KEPLER_TERMS, 0.0, 0.01, y0, None)
    with pytest.raises(ValueError, match="error_estimate"):
        gf.Leapfrog(error_estimate=resumed).step(
            KEPLER_TERMS, 0.0, 0.01, y0, None, state, made_jump=False
        )


def test_orbitsolver_subclass_solves_from_its_own_init_state():
    """A subclass with its own ``__init__``: init, step and solve agree."""

    class Fixed(go.OrbitSolver):
        def __init__(self):
            super().__init__(gf.Leapfrog(), stepsize_controller=dfx.ConstantStepSize())

    field = go.HamiltonianField(gp.KeplerPotential(m_tot=1e11, units="galactic"))
    w0 = (jnp.array([8.0, 0, 0]), jnp.array([0, 0.22, 0]))
    solver = Fixed()
    state = solver.init(field, w0, 0.0)
    solver.solve(field, state, u.Q(10.0, "Myr"), dt0=1.0)


@pytest.mark.parametrize(
    "t0", [0, u.Q(0, "Myr"), jnp.float32(0)], ids=["int", "int-quantity", "float32"]
)
def test_orbitsolver_init_time_dtype_then_adaptive_solve(t0):
    """A start time of another dtype gives a state an adaptive solve takes."""
    field = go.HamiltonianField(gp.KeplerPotential(m_tot=1e11, units="galactic"))
    w0 = (jnp.array([8.0, 0, 0]), jnp.array([0, 0.22, 0]))
    pid = dfx.PIDController(rtol=1e-7, atol=1e-7)
    solver = go.OrbitSolver(gf.Leapfrog(), stepsize_controller=pid, max_steps=10_000)
    t1 = u.Q(jnp.float64(10.0), "Myr")  # the solve's time dtype
    solver.solve(field, solver.init(field, w0, t0), t1)


def test_orbitsolver_resume_across_controllers_raises():
    """`OrbitSolver.step` from an adaptive solver's state, with fixed steps."""
    pot = gp.KeplerPotential(m_tot=1e11, units="galactic")
    field = go.HamiltonianField(pot)
    w0 = (jnp.array([20.0, 0, 0]), jnp.array([0, 0.04, 0]))
    pid = dfx.PIDController(rtol=1e-6, atol=1e-6)
    state = go.OrbitSolver(gf.Leapfrog(), stepsize_controller=pid).init(field, w0, 0.0)
    fixed = go.OrbitSolver(gf.Leapfrog(), stepsize_controller=dfx.ConstantStepSize())
    with pytest.raises(ValueError, match="error_estimate"):
        fixed.step(field, state, 1.0, None)


class _EstimateOn(gf.Leapfrog):
    """Keeps the estimate: the code before the switch.

    `drop_unread_estimate` leaves a subclass whose ``__init__`` takes no
    ``error_estimate`` unchanged.
    """

    def __init__(self):
        pass


def _compiled_grad(loss, x):
    """Gradient, compiled temp memory in bytes, and flops of ``jax.grad(loss)``."""
    f = jax.jit(jax.grad(loss))
    compiled = f.lower(x).compile()
    cost = compiled.cost_analysis()
    cost = cost[0] if isinstance(cost, list) else cost
    return f(x), compiled.memory_analysis().temp_size_in_bytes, cost["flops"]


def test_orbitsolver_fixed_step_gradient_costs_as_plain_step():
    """A fixed-step checkpointed gradient costs what the plain step's does.

    `Leapfrog(error_estimate=False)` is the plain step, bit for bit (see
    `test_leapfrog_without_error_estimate`). With the estimate kept, the
    checkpoints store one more force, so the memory goes up.
    """
    pot = gp.KeplerPotential(m_tot=1e11, units="galactic")
    q0 = jnp.tile(jnp.array([20.0, 0, 0]), (64, 1))
    p0 = jnp.tile(jnp.array([0, 0.04, 0]), (64, 1))

    def loss_for(lf):
        solver = go.OrbitSolver(
            lf,
            stepsize_controller=dfx.ConstantStepSize(),
            adjoint=dfx.RecursiveCheckpointAdjoint(checkpoints=16),
            max_steps=200,
        )
        field = go.HamiltonianField(pot)
        return lambda p: jnp.sum(
            solver.solve(field, (q0, p), 0.0, 200.0, dt0=1.0).ys[0]
        )

    g, mem, flops = _compiled_grad(loss_for(gf.Leapfrog()), p0)
    g_plain, mem_plain, flops_plain = _compiled_grad(
        loss_for(gf.Leapfrog(error_estimate=False)), p0
    )
    g_on, mem_on, _ = _compiled_grad(loss_for(_EstimateOn()), p0)
    assert (mem, flops) == (mem_plain, flops_plain)
    assert mem_on > mem
    assert jnp.array_equal(g, g_plain)
    assert jnp.allclose(g, g_on, rtol=1e-9, atol=0)  # another program: rounding
