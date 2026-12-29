"""Tests for `galax.nbody.moving_potential`."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

import unxt as u

import galax.nbody as gn
import galax.orbits as go
import galax.potential as gp

MW = gp.NFWPotential(m=1e12, r_s=15.0, units="galactic")
LMC = gp.NFWPotential(m=1e11, r_s=10.0, units="galactic")
FIELD = gn.RigidBodyField(
    {"mw": MW, "lmc": LMC},
    forces=(
        gn.ChandrasekharFriction(
            "lmc", "mw", mass=1e11, coulomb_log=3.0, velocity_dispersion=0.12
        ),
    ),
)
W0 = {
    "mw": (jnp.zeros(3), jnp.zeros(3)),
    "lmc": (jnp.array([-0.6, -41.3, -27.1]), jnp.array([-0.065, -0.219, 0.211])),
}
# A fine table, and a coarse one made of its even times: the odd times are
# exact states between the coarse nodes. The solution is body first,
# (body, time, 3); Q and P are time first, for the expected values.
TS = jnp.linspace(0.0, -2000.0, 401)
_SOLN = go.OrbitSolver().solve(FIELD, W0, TS[0], TS[-1], saveat=TS)
Q, P = (jnp.moveaxis(y, 0, 1) for y in _SOLN.ys)
T2, Q2, P2 = TS[::2], _SOLN.ys[0][:, ::2], _SOLN.ys[1][:, ::2]
X = jnp.array([-8.1, 3.0, 1.5])  # a tracer near the Sun


def bodies_acceleration(x, k):
    """Acceleration at `x` from the bodies at fine row `k`."""
    return -sum(gp.gradient(pot, x - Q[k, i], TS[k]) for i, pot in enumerate((MW, LMC)))


def acc(pot, x, t):
    return u.ustrip("kpc/Myr2", pot.acceleration(u.Q(x, "kpc"), u.Q(t, "Myr")))


def expected(frame, k):
    """Return the tracer position and its acceleration at fine row `k`."""
    if frame is None:
        return X, bodies_acceleration(X, k)
    i = FIELD.names.index(frame)
    a_frame = FIELD.acceleration(TS[k], Q[k], P[k])[i]
    return X - Q[k, i], bodies_acceleration(X, k) - a_frame


@pytest.mark.parametrize(
    ("frame", "keys"),
    [
        (None, ["mw", "lmc"]),
        ("mw", ["mw", "lmc", "frame"]),
        # The LMC feels friction, so its frame also checks the velocities.
        ("lmc", ["mw", "lmc", "frame"]),
    ],
)
def test_matches_the_bodies_at_the_nodes(frame, keys):
    """At the nodes the potential is the bodies at their tabulated positions.

    Centred on a body it is that minus the body's acceleration.
    """
    pot = gn.moving_potential(FIELD, T2, Q2, P2, frame=frame)
    assert list(pot.keys()) == keys
    for k in (0, 50, 200, 400):
        x, want = expected(frame, k)
        np.testing.assert_allclose(acc(pot, x, TS[k]), want, rtol=1e-12)


@pytest.mark.parametrize("frame", [None, "mw"])
def test_between_the_nodes(frame):
    """With nodes 10 Myr apart, each component is within 2e-6 times the largest."""
    pot = gn.moving_potential(FIELD, T2, Q2, P2, frame=frame)
    for k in range(1, 400, 20):
        x, want = expected(frame, k)
        np.testing.assert_allclose(
            acc(pot, x, TS[k]), want, rtol=1e-6, atol=1e-6 * jnp.abs(want).max()
        )


def test_the_solution_can_be_passed_as_it_is():
    """``soln.ts`` of shape (body, time) and body-first paths are accepted."""
    a = gn.moving_potential(FIELD, TS, *_SOLN.ys, frame="lmc")
    b = gn.moving_potential(FIELD, _SOLN.ts, *_SOLN.ys, frame="lmc")
    np.testing.assert_array_equal(acc(a, X, -555.0), acc(b, X, -555.0))


# The LMC feels friction, so its frame also checks the velocities' axes.
@pytest.mark.parametrize("frame", [None, "lmc"])
def test_as_many_times_as_bodies(frame):
    """With T == N the shapes cannot tell the axes apart; the values can."""
    k = jnp.array([0, 400])
    q, p = _SOLN.ys[0][:, k], _SOLN.ys[1][:, k]
    pot = gn.moving_potential(FIELD, _SOLN.ts[:, k], q, p, frame=frame)
    for kk in (0, 400):
        x, want = expected(frame, kk)
        np.testing.assert_allclose(acc(pot, x, TS[kk]), want, rtol=1e-12)


def test_increasing_times_give_the_same_potential():
    a = gn.moving_potential(FIELD, T2, Q2, P2, frame="lmc")
    b = gn.moving_potential(FIELD, T2[::-1], Q2[:, ::-1], P2[:, ::-1], frame="lmc")
    for t in (-3.0, -777.0, -1995.0):
        np.testing.assert_allclose(acc(a, X, t), acc(b, X, t), rtol=1e-12)


def test_outside_the_table_is_nan():
    for frame in (None, "mw"):
        pot = gn.moving_potential(FIELD, T2, Q2, P2, frame=frame)
        assert jnp.isnan(acc(pot, X, 10.0)).all()
    frame = gn.moving_potential(FIELD, T2, Q2, P2, frame="mw")["frame"]
    assert jnp.isnan(u.ustrip("kpc/Myr2", frame.a(10.0))).all()


def test_quantity_inputs_match_arrays():
    a = gn.moving_potential(FIELD, T2, Q2, P2, frame="lmc")
    b = gn.moving_potential(
        FIELD,
        u.Q(T2 / 1e3, "Gyr"),
        u.Q(Q2, "kpc"),
        u.Q(P2, "kpc/Myr").uconvert("km/s"),
        frame="lmc",
    )
    np.testing.assert_allclose(acc(a, X, -555.0), acc(b, X, -555.0), rtol=1e-10)


def test_jit_matches_eager():
    build = eqx.filter_jit(gn.moving_potential)
    a = gn.moving_potential(FIELD, T2, Q2, P2, frame="mw")
    b = build(FIELD, T2, Q2, P2, frame="mw")
    np.testing.assert_allclose(acc(a, X, -555.0), acc(b, X, -555.0), rtol=1e-12)


@pytest.mark.parametrize(
    ("bodies", "frame", "match"),
    [
        ({"mw": MW, "lmc": LMC}, "sgr", "not one of the bodies"),
        ({"mw": MW, "frame": LMC}, "mw", "called 'frame'"),
    ],
)
def test_bad_frame_raises(bodies, frame, match):
    field = gn.RigidBodyField(bodies)
    with pytest.raises(ValueError, match=match):
        gn.moving_potential(field, T2, Q2, P2, frame=frame)


def test_wrong_shape_raises():
    with pytest.raises(ValueError, match="must have shape"):
        gn.moving_potential(FIELD, T2, Q2[:1], P2[:1])
    with pytest.raises(ValueError, match="must have shape"):  # time first
        gn.moving_potential(FIELD, T2, jnp.moveaxis(Q2, 0, 1), jnp.moveaxis(P2, 0, 1))
    with pytest.raises(ValueError, match="t must have shape"):
        gn.moving_potential(FIELD, T2[0], Q2, P2)
    with pytest.raises(ValueError, match="t must have shape"):
        gn.moving_potential(FIELD, jnp.stack([T2] * 3), Q2, P2)
    with pytest.raises(ValueError, match="T >= 2"):
        gn.moving_potential(FIELD, T2[:1], Q2[:, :1], P2[:, :1])
    with pytest.raises(ValueError, match=r"got \(2, 1\)"):
        gn.moving_potential(FIELD, _SOLN.ts[:, :1], Q2[:, :1], P2[:, :1])


def test_frame_accepts_a_bare_time():
    frame = gn.moving_potential(FIELD, T2, Q2, P2, frame="mw")["frame"]
    np.testing.assert_array_equal(
        u.ustrip("kpc/Myr2", frame.a(-500.0)),
        u.ustrip("kpc/Myr2", frame.a(u.Q(-0.5, "Gyr"))),
    )
