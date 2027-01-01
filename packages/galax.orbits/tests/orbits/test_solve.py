"""Orbit fields in `galax.integrate.solve`, and `OrbitProblem`."""

from dataclasses import replace

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
import pytest

import coordinax.vecs as cxv
import diffraxtra as dfxtra
import unxt as u

import galax.coordinates as gc
import galax.integrate as gi
import galax.orbits as go
import galax.potential as gp

POT = gp.HernquistPotential(m_tot=1e12, r_s=5.0, units="galactic")
FIELD = go.HamiltonianField(POT)
Q = jnp.array([[8.0, 0.0, 1.0], [9.0, 1.0, 0.0]])
P = jnp.array([[0.01, 0.22, 0.03], [0.0, 0.25, 0.01]])
GRID = jnp.linspace(0.0, 1000.0, 5)  # Myr


@pytest.fixture(autouse=True)
def _clear_caches():
    """JAX keeps every compiled program, over 1 GB in this file."""
    yield
    jax.clear_caches()


def coordinate(t, q=Q, p=P):
    return gc.PhaseSpaceCoordinate(q=u.Q(q, "kpc"), p=u.Q(p, "kpc/Myr"), t=t)


def assert_same(a, b):
    assert eqx.tree_equal(a, b)


# ===================================================================
# Orbit fields in an IVP


def _leapfrog():
    return dfxtra.DiffEqSolver(
        gi.Leapfrog(), stepsize_controller=dfx.ConstantStepSize(), max_steps=2**12
    )


@pytest.mark.parametrize(
    "case",
    [
        "shared grid",
        "batched t0",
        "batched t1",
        "Tsit5",
        "old solver",
        "coordinate",
        "fixed-step leapfrog",
    ],
)
def test_same_numbers_as_orbit_solver(case):
    old, new = go.OrbitSolver(), None
    t0, t1, kw = 0.0, 1000.0, {}
    y0 = y0_new = (Q, P)
    match case:
        case "shared grid":
            kw = {"saveat": GRID, "dense": True}
        case "batched t0":
            t0 = jnp.array([0.0, 200.0])
        case "batched t1":
            t1 = jnp.array([500.0, 1000.0])
        case "Tsit5":
            old, new = go.OrbitSolver(dfx.Tsit5()), dfx.Tsit5()
        case "old solver":
            old = new = go.OrbitSolver(dfx.Dopri5(), max_steps=2**12)
        case "coordinate":
            y0, y0_new = (u.Q(Q, "kpc"), u.Q(P, "kpc/Myr")), coordinate(u.Q(0, "Gyr"))
        case "fixed-step leapfrog":
            old, new = go.OrbitSolver.from_(_leapfrog()), _leapfrog()
            kw = {"dt0": 1.0}
    want = old.solve(FIELD, y0, t0, t1, **kw)
    got = gi.solve(gi.IVP(FIELD, y0_new, t0, t1), new, **kw)
    assert_same((got.ts, got.ys), (want.ts, want.ys))


def test_potential_is_not_a_field():
    with pytest.raises(TypeError, match="OrbitProblem"):
        gi.IVP(POT, (Q, P), 0.0, 1.0)


@pytest.mark.parametrize("form", ["coordinate", "four-vector", "array of seven"])
def test_own_time_must_match_t0(form):
    """A coordinate at another time is a question for `OrbitProblem`."""
    w0 = coordinate(u.Q([0.5, 0.5], "Gyr"))
    if form == "four-vector":
        w0 = (cxv.FourVector(t=w0.t, q=w0.q), w0.p)
    elif form == "array of seven":
        w0 = jnp.concat([jnp.full((2, 1), 500.0), Q, P], axis=-1)
    with pytest.raises(Exception, match="OrbitProblem"):
        gi.solve(gi.IVP(FIELD, w0, 0.0, 1000.0))
    got = gi.solve(gi.IVP(FIELD, w0, u.Q(0.5, "Gyr"), 1000.0))
    want = gi.solve(gi.IVP(FIELD, (Q, P), 500.0, 1000.0))
    assert_same(got.ys, want.ys)


def test_noloop_with_batched_t0():
    """A user's own `DiffEqSolver` solves a batch as one system."""
    solver = dfxtra.DiffEqSolver(
        dfx.Dopri8(), stepsize_controller=dfx.PIDController(rtol=1e-8, atol=1e-8)
    )
    with pytest.raises(ValueError, match="Determine"):
        gi.solve(gi.IVP(FIELD, (Q, P), jnp.array([0.0, 1.0]), 1000.0), solver)


def test_reverse_matches_forward():
    def end(q0, adjoint):
        solver = replace(gi.default_solver, adjoint=adjoint)
        return gi.solve(gi.IVP(FIELD, (q0, P), 0.0, 1000.0), solver).ys[0][0, 0, 0]

    fwd = jax.jacfwd(end)(Q, dfx.ForwardMode())
    rev = jax.grad(end)(Q, dfx.RecursiveCheckpointAdjoint())
    assert jnp.allclose(fwd, rev, rtol=1e-8, atol=1e-12)


# ===================================================================
# OrbitProblem


def test_solve_is_one_function():
    assert go.solve is gi.solve


@pytest.mark.parametrize("ts", [GRID + 100, jnp.array([100.0])], ids=["grid", "one"])
@pytest.mark.parametrize("w0_time", [0.0, 600.0, 2000.0, [0.0, 300.0], None])
def test_orbit_problem(w0_time, ts):
    """``w0`` before, inside or after the stretch, one time each, and no time."""
    if w0_time is None:
        w0 = gc.PhaseSpacePosition(q=u.Q(Q, "kpc"), p=u.Q(P, "kpc/Myr"))
    else:
        w0 = coordinate(u.Q(w0_time, "Myr"))
    want = go.compute_orbit(POT, w0, ts)
    got = go.solve(go.OrbitProblem(POT, w0, ts[0], ts[-1]), saveat=ts)
    assert got.shape == want.shape
    assert_same((got.q, got.p, got.t), (want.q, want.p, want.t))


@pytest.mark.parametrize("form", ["arrays", "quantities", "six numbers"])
def test_orbit_problem_starts(form):
    """Positions without a time hold at ``t0``."""
    w0 = {
        "arrays": (Q, P),
        "quantities": (u.Q(Q, "kpc"), u.Q(P, "kpc/Myr")),
        "six numbers": jnp.concat([Q, P], axis=-1),
    }[form]
    got = go.solve(go.OrbitProblem(POT, w0, 0.0, 1000.0))
    want = go.solve(go.OrbitProblem(POT, coordinate(u.Q(0, "Myr")), 0.0, 1000.0))
    assert_same((got.q, got.p), (want.q, want.p))


def test_orbit_problem_default():
    """Without ``saveat`` the orbit has only its end."""
    orbit = go.solve(go.OrbitProblem(POT, (Q[0], P[0]), 0.0, u.Q(1, "Gyr")))
    assert isinstance(orbit, go.Orbit)
    assert orbit.shape == ()
    assert orbit.t == u.Q(1000.0, "Myr")


def test_orbit_problem_from_field():
    a = go.solve(go.OrbitProblem(FIELD, (Q, P), 0.0, 1000.0), saveat=GRID)
    b = go.solve(go.OrbitProblem(POT, (Q, P), 0.0, 1000.0), saveat=GRID)
    assert_same((a.q, a.p, a.t), (b.q, b.p, b.t))


def test_orbit_problem_rejects():
    with pytest.raises(TypeError, match="IVP"):
        go.OrbitProblem(gi.CustomField(lambda _t, y, _args: y), (Q, P), 0.0, 1.0)
    w0s = gc.CompositePhaseSpaceCoordinate(
        a=coordinate(u.Q(0, "Myr")), b=coordinate(u.Q(1, "Myr"))
    )
    with pytest.raises(TypeError, match="one OrbitProblem for each"):
        go.OrbitProblem(POT, w0s, 0.0, 1.0)


def test_orbit_problem_numbers_are_arrays():
    """So new times reuse the compiled solve."""
    problem = go.OrbitProblem(POT, (Q, P), 0.0, 100)
    assert eqx.is_array(problem.t0)
    assert eqx.is_array(problem.t1)


def test_zero_length_leg_in_a_batch():
    """Two orbits, one that starts at ``t0``: right in ``w0``'s time and ``t0``."""

    def f(tw, t0):
        w0 = coordinate(u.Q(jnp.stack([tw, jnp.array(-50.0)]), "Myr"))
        orbit = go.solve(go.OrbitProblem(POT, w0, t0, 100.0), saveat=jnp.stack([t0]))
        return u.ustrip("kpc", orbit.q.x)

    h, x = 1e-3, (jnp.array(0.0), jnp.array(0.0))
    for i in range(2):
        got = jax.jacfwd(f, i)(*x)
        lo, hi = ([t + s * h * (i == j) for j, t in enumerate(x)] for s in (-1, 1))
        assert jnp.allclose(got, (f(*hi) - f(*lo)) / (2 * h), rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("fails", ["to t0", "from t0"])
def test_failed_orbit_is_nan(fails):
    """Also where only the solve from the orbit's own time to ``t0`` fails."""
    few = replace(gi.default_solver, max_steps=16)
    far = u.Q(jnp.array([-1.0, -5000.0]), "Myr")
    t, t1 = (far, 1.0) if fails == "to t0" else (u.Q(jnp.zeros(2), "Myr"), -far)
    problem = go.OrbitProblem(POT, coordinate(t), 0.0, t1)
    orbit = go.solve(problem, few, throw=False)
    assert jnp.all(jnp.isfinite(orbit.q.x.ustrip("kpc")[0]))
    for x in (orbit.q.x.ustrip("kpc"), orbit.p.x.ustrip("kpc/Myr")):
        assert jnp.all(jnp.isnan(x[1]))
    with pytest.raises(eqx.EquinoxRuntimeError, match="maximum number of solver steps"):
        go.solve(problem, few)


def test_failed_orbit_leaves_the_others_dense():
    few = replace(gi.default_solver, max_steps=16)
    t1 = jnp.array([10.0, 1e5])
    problem = go.OrbitProblem(POT, (Q, P), 0.0, t1)
    orbit = go.solve(problem, few, throw=False, dense=True)
    got = orbit.interpolant(u.Q(5.0, "Myr")).q.x.ustrip("kpc")
    want = go.solve(go.OrbitProblem(POT, (Q[0], P[0]), 0.0, 5.0)).q.x.ustrip("kpc")
    assert jnp.allclose(got[0], want, rtol=1e-6)
    assert jnp.isnan(got[1])


def test_event_only_from_t0():
    """An event stops the orbit after t0, not on its way there from w0."""
    root = optx.Newton(1e-8, 1e-8)
    late = lambda end: dfx.Event(lambda t, y, args, **kw: t - end, root)  # noqa: ARG005
    problem = go.OrbitProblem(POT, coordinate(u.Q(-100.0, "Myr")), 0.0, 100.0)
    solve = lambda t: go.solve(problem, replace(gi.default_solver, event=late(t)))
    want = go.solve(replace(problem, t1=jnp.asarray(50.0)))
    got = solve(50.0)
    assert jnp.allclose(got.t.ustrip("Myr"), 50.0)
    assert jnp.allclose(got.q.x.ustrip("kpc"), want.q.x.ustrip("kpc"), rtol=1e-6)
    on_the_way = solve(-50.0)
    assert jnp.array_equal(
        on_the_way.q.x.ustrip("kpc"), go.solve(problem).q.x.ustrip("kpc")
    )


@pytest.mark.parametrize("d", [jax.grad, jax.jacfwd])
def test_orbit_problem_has_both_modes(d):
    """And a given adjoint is used in both solves."""
    w0 = coordinate(u.Q(-100.0, "Myr"), Q[0], P[0])
    end = lambda t1, **kw: go.solve(go.OrbitProblem(POT, w0, 0.0, t1), **kw).q.x.ustrip(
        "kpc"
    )
    v = go.solve(go.OrbitProblem(POT, w0, 0.0, 300.0)).p.x.ustrip("kpc/Myr")
    assert jnp.allclose(d(end)(300.0), v, rtol=1e-6)
    only = dfx.ForwardMode() if d is jax.jacfwd else dfx.RecursiveCheckpointAdjoint()
    assert jnp.allclose(d(lambda t1: end(t1, adjoint=only))(300.0), v, rtol=1e-6)
    other = dfx.ForwardMode() if d is jax.grad else dfx.RecursiveCheckpointAdjoint()
    with pytest.raises((TypeError, ValueError), match="[Rr]everse-mode|forward-mode"):
        d(lambda t1: end(t1, adjoint=other))(300.0)


def test_orbit_problem_units():
    for pot in (POT, FIELD):
        problem = go.OrbitProblem(pot, (Q, P), 0.0, 1.0)
        assert u.unitsystem_of(problem) == POT.units


# ===================================================================
# Fixed steps


@pytest.mark.parametrize("leapfrog", [True, False])
def test_n_steps_batch(leapfrog):
    """A batch takes the same steps as each of its orbits alone."""
    solver = gi.Leapfrog() if leapfrog else dfx.Heun()
    solve = lambda q, p: go.solve(
        go.OrbitProblem(POT, (q, p), 0.0, 1000.0), solver, n_steps=500, saveat=GRID
    )
    got = solve(Q, P)
    for i in range(2):
        want = solve(Q[i], P[i])
        assert jnp.allclose(
            got.q.x[i].ustrip("kpc"), want.q.x.ustrip("kpc"), rtol=1e-11
        )


@pytest.mark.parametrize("batch", [True, False])
@pytest.mark.parametrize("t1", [100.0, 0.0])
def test_n_steps_dense(batch, t1):
    """Also at zero length, where the interpolation has only the start."""
    q, p = (Q, P) if batch else (Q[0], P[0])
    problem = go.OrbitProblem(POT, (q, p), 0.0, t1)
    orbit = go.solve(problem, n_steps=200, dense=True)
    got = orbit.interpolant(u.Q(t1 / 2, "Myr")).q.x.ustrip("kpc")
    want = go.solve(problem, n_steps=200, saveat=t1 / 2).q.x.ustrip("kpc")
    assert jnp.allclose(got, want, rtol=1e-10)


def test_dense_from_saveat():
    problem = go.OrbitProblem(POT, (Q, P), 0.0, 10.0)
    assert go.solve(problem, saveat=dfx.SaveAt(t1=True, dense=True)).interpolant


def test_n_steps_needs_the_start_time():
    """The count says nothing about the way from the orbit's own time to t0."""
    w0 = coordinate(u.Q(0.0, "Myr"))
    with pytest.raises(ValueError, match="own time"):
        go.solve(go.OrbitProblem(POT, w0, 0.0, 1000.0), dfx.Heun(), n_steps=100)
