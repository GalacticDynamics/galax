"""Astropy times give the same orbit as `unxt` times."""

import astropy.units as apyu
import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import jaxmore.loop_strategies as lstrat
import numpy as np
import pytest

import coordinax as cx
import unxt as u

import galax.coordinates as gc
import galax.orbits as go
import galax.potential as gp

POT = gp.KeplerPotential(m_tot=1e12, units="galactic")
FIELD = go.HamiltonianField(POT)
Q, P = u.Q([8.0, 0.0, 0.0], "kpc"), u.Q([0.0, 220.0, 0.0], "km/s")
QP_ARR = (u.ustrip("kpc", Q), u.ustrip("kpc/Myr", P))
W_POSITION = gc.PhaseSpacePosition(q=Q, p=P)
SPACE = cx.KinematicSpace(length=cx.vector(Q), speed=cx.vector(P))
W_COORDINATE = gc.PhaseSpaceCoordinate(q=Q, p=P, t=u.Q(0.0, "Myr"))
SPAN = u.Q([0.0, 0.1], "Gyr")
SOLVER = go.OrbitSolver()
FIXED = go.OrbitSolver(
    solver=dfx.Dopri8(), stepsize_controller=dfx.ConstantStepSize(), max_steps=200
)


def unxt_time(value):
    return u.Q(value, "Gyr")


def astropy_time(value):
    return value * apyu.Gyr


def assert_same(func):
    """``func`` gives the same arrays for either kind of time, in Gyr."""
    got, expected = func(astropy_time), func(unxt_time)
    assert jax.tree.structure(got) == jax.tree.structure(expected)
    for a, b in zip(
        jax.tree.leaves(eqx.filter(got, eqx.is_array)),
        jax.tree.leaves(eqx.filter(expected, eqx.is_array)),
        strict=True,
    ):
        assert jnp.allclose(a, b, rtol=1e-12, equal_nan=True)


@pytest.mark.parametrize(
    "w0",
    [W_COORDINATE, W_POSITION, (Q, P), jnp.concat(QP_ARR)],
    ids=["coordinate", "position", "qp", "array"],
)
def test_compute_orbit(w0):
    orbit = go.compute_orbit(POT, w0, np.array([0.0, 0.1]) * apyu.Gyr)
    assert jnp.allclose(u.ustrip("Myr", orbit.t), jnp.asarray([0.0, 100.0]))
    assert_same(lambda T: go.compute_orbit(POT, w0, T(np.array([0.0, 0.1]))))


@pytest.mark.parametrize("w0", [W_COORDINATE, W_POSITION], ids=["coord", "position"])
def test_compute_orbit_dt0(w0):
    assert_same(
        lambda T: go.compute_orbit(POT, w0, SPAN, solver=FIXED, dt0=T(1e-3)),
    )


def test_dense_orbit_call():
    orbit = go.compute_orbit(POT, W_POSITION, SPAN, dense=True)
    assert_same(lambda T: orbit(T(np.array([0.02, 0.05]))))
    assert_same(lambda T: orbit.interpolant.evaluate(T(np.array([0.02, 0.05]))))


@pytest.mark.parametrize("w0", [W_COORDINATE, (Q, P)], ids=["coordinate", "qp"])
def test_evaluate_orbit(w0):
    ts = np.array([0.0, 0.1])
    assert_same(lambda T: go.integrate.evaluate_orbit(POT, w0, T(ts)))
    assert_same(lambda T: go.integrate.evaluate_orbit(POT, w0, t=T(ts)))


@pytest.mark.parametrize(
    "solve",
    [
        lambda T: SOLVER.solve(FIELD, W_COORDINATE, T(0.1)),
        lambda T: SOLVER.solve(FIELD, W_POSITION, T(0.0), T(0.1)),
        lambda T: SOLVER.solve(FIELD, QP_ARR, T(0.0), T(0.1)),
        lambda T: SOLVER.solve(FIELD, SPACE, T(0.02), T(0.1)),
        lambda T: SOLVER.solve(
            FIELD,
            cx.Coordinate(SPACE, frame=gc.frames.simulation_frame),
            T(0.02),
            T(0.1),
        ),
        lambda T: SOLVER.solve(
            FIELD, W_POSITION, *SPAN, saveat=T(np.array([0.05, 0.1]))
        ),
        lambda T: FIXED.solve(FIELD, W_POSITION, *SPAN, dt0=T(1e-3)),
        lambda T: SOLVER.init(FIELD, (Q, P), T(0.1), None),
        lambda T: SOLVER.init(FIELD, QP_ARR, T(0.1), None),
        lambda T: SOLVER.step(
            FIELD, SOLVER.init(FIELD, W_COORDINATE, None), T(1e-3), None
        ),
        lambda T: SOLVER.run(
            FIELD, SOLVER.init(FIELD, W_COORDINATE, None), T(0.1), None
        ),
        lambda T: FIXED.run(
            FIELD, FIXED.init(FIELD, W_COORDINATE, None), SPAN[1], None, dt0=T(1e-3)
        ),
    ],
    ids=[
        "solve-coordinate",
        "solve-position",
        "solve-arrays",
        "solve-space",
        "solve-frame-coordinate",
        "solve-saveat",
        "solve-dt0",
        "init",
        "init-arrays",
        "step",
        "run",
        "run-dt0",
    ],
)
def test_orbit_solver(solve):
    assert_same(solve)


@pytest.mark.parametrize("strategy", [lstrat.Scan, lstrat.VMap, lstrat.Vectorize])
def test_loop_strategies(strategy):
    t1, ts = np.array([0.05, 0.1]), np.array([0.02, 0.04])
    assert_same(
        lambda T: SOLVER.solve(
            strategy, FIELD, QP_ARR, T(np.zeros(2)), T(t1), saveat=T(ts)
        )
    )


@pytest.mark.filterwarnings("ignore:.*Integrator:DeprecationWarning")
@pytest.mark.parametrize("t1", [0.1, np.array([0.05, 0.1])], ids=["scalar", "batch"])
def test_deprecated_integrator(t1):
    integrator = go.integrate.Integrator()
    ts = np.array([0.0, 0.05])
    assert_same(lambda T: integrator(FIELD, W_POSITION, T(0.0), T(t1), saveat=T(ts)))
    t0, t1 = u.Q(0.0, "Gyr"), u.Q(t1, "Gyr")
    assert_same(lambda T: integrator(FIELD, W_POSITION, t0, t1, saveat=T(ts)))


def test_field_call():
    """The field of a potential that changes with time."""
    m_tot = gp.params.Linear(
        slope=u.Q(1e9, "Msun/Myr"),
        point_time=u.Q(0.0, "Myr"),
        point_value=u.Q(1e12, "Msun"),
    )
    field = go.HamiltonianField(gp.KeplerPotential(m_tot=m_tot, units="galactic"))
    assert_same(lambda T: field(T(0.5), Q, P))
    assert_same(lambda T: field(T(0.5), (Q, P)))


def test_field_call_four_vector():
    """The time is in the four-vector, as a length."""
    p = [0.0, 220.0, 0.0]
    got = ([0.0, 8000.0, 0.0, 0.0] * apyu.pc, p * apyu.km / apyu.s)
    expected = jnp.stack(FIELD((u.Q([0.0, 8.0, 0.0, 0.0], "kpc"), u.Q(p, "km/s"))))
    assert jnp.allclose(jnp.stack(FIELD(got)), expected, rtol=1e-12)
    assert jnp.allclose(jnp.stack(FIELD(*got)), expected, rtol=1e-12)
