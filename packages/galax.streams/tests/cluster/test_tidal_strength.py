"""Tests for `galax.streams.cluster.tidal_strength`."""

import jax
import jax.numpy as jnp
import pytest

import coordinax as cx
import unxt as u
from unxt.quantity import AllowValue

import galax.coordinates as gc
import galax.orbits as go
import galax.potential as gp
import galax.streams.cluster as gsc

M_TOT = 1e11
POT = gp.KeplerPotential(m_tot=u.Q(M_TOT, "Msun"), units="galactic")
G = u.ustrip(AllowValue, "kpc3 / (solMass Myr2)", POT.constants["G"])
GM = G * M_TOT  # kpc3 / Myr2
R = 8.0  # kpc
OMEGA2 = GM / R**3  # 1 / Myr2
V_CIRC = (GM / R) ** 0.5  # kpc / Myr

X = jnp.array([R, 0.0, 0.0])
V = jnp.array([0.0, V_CIRC, 0.0])
T0 = 0.0


def test_kepler_circular_is_three_gm_over_r_cubed():
    """For a point mass, Omega^2 = GM/r^3 and d2Phi/dr2 = -2GM/r^3."""
    T = gsc.tidal_strength(POT, X, V, t=T0)
    assert jnp.allclose(T, 3 * OMEGA2, rtol=1e-12, atol=0)


def test_dispatches_agree():
    """Arrays, Quantities, vectors, a space and a phase-space coordinate agree."""
    t = u.Q(0.0, "Myr")
    q, p = u.Q(X, "kpc"), u.Q(V, "kpc/Myr")
    ref = gsc.tidal_strength(POT, X, V, t=T0)

    out_q = gsc.tidal_strength(POT, q, p, t=t)
    assert jnp.allclose(u.ustrip("1/Myr2", out_q), ref, rtol=1e-12, atol=0)

    qv, pv = cx.CartesianPos3D.from_(q), cx.CartesianVel3D.from_(p)
    out_v = gsc.tidal_strength(POT, qv, pv, t=t)
    assert jnp.allclose(u.ustrip("1/Myr2", out_v), ref, rtol=1e-12, atol=0)

    space = cx.KinematicSpace(length=qv, speed=pv)
    out_s = gsc.tidal_strength(POT, space, t=t)
    assert jnp.allclose(u.ustrip("1/Myr2", out_s), ref, rtol=1e-12, atol=0)

    coord = cx.frames.Coordinate(space, frame=gc.frames.simulation_frame)
    out_c = gsc.tidal_strength(POT, coord, t=t)
    assert jnp.allclose(u.ustrip("1/Myr2", out_c), ref, rtol=1e-12, atol=0)

    w = gc.PhaseSpaceCoordinate(q=qv, p=pv, t=t)
    out_w = gsc.tidal_strength(POT, w)
    assert jnp.allclose(u.ustrip("1/Myr2", out_w), ref, rtol=1e-12, atol=0)


def test_matches_the_angular_speed_form():
    """A generic state gives Omega^2 - d2Phi/dr2 with Omega from `angular_speed`."""
    pot = gp.MilkyWayPotential2022()
    x = jnp.array([[8.0, 1.0, 2.0], [-3.0, 5.0, 0.5]])
    v = jnp.array([[10.0, 0.2, -0.05], [0.1, -0.15, 0.03]])
    expected = go.angular_speed(x, v) ** 2 - pot.d2potential_dr2(x, 0.0)
    assert jnp.allclose(
        gsc.tidal_strength(pot, x, v, t=0.0), expected, rtol=1e-12, atol=0
    )


@pytest.mark.parametrize(
    ("x", "v"),
    [
        (X, V),
        (
            jnp.array([[8.0, 1.0, 2.0], [-3.0, 5.0, 0.5]]),
            jnp.array([[0.0, 0.1, 0.0]] * 2),
        ),
    ],
    ids=["single", "batch"],
)
def test_king_radius_cubed_is_gm_over_strength(x, v):
    """`tidal_radius_king1962` is cbrt(G m / tidal_strength)."""
    m = 1e4
    r_t = gsc.radius.tidal_radius_king1962(POT, x, v, mass=m, t=T0)
    T = gsc.tidal_strength(POT, x, v, t=T0)
    assert jnp.allclose(r_t**3 * T, G * m, rtol=1e-12, atol=0)


def test_radial_orbit_has_finite_gradient():
    """The gradient at zero angular momentum is finite, and T = -d2Phi/dr2 there."""
    pot = gp.HarmonicOscillatorPotential(omega=u.Q(0.03, "1/Myr"), units="galactic")
    x = jnp.array([4.0, 0.0, 0.0])
    v = jnp.array([0.0, 0.0, 0.0])

    T = gsc.tidal_strength(pot, x, v, t=0.0)
    assert jnp.allclose(T, -pot.d2potential_dr2(x, 0.0), rtol=1e-12, atol=0)
    assert T < 0  # no tidal limit: the curvature of the potential wins

    gx, gv = jax.grad(lambda x, v: gsc.tidal_strength(pot, x, v, t=0.0), (0, 1))(x, v)
    assert jnp.all(jnp.isfinite(gx))
    assert jnp.all(jnp.isfinite(gv))


@pytest.mark.parametrize(
    ("length_unit", "speed_unit", "per_kpc", "per_kms"),
    [
        ("km", "km/s", 3.0856775814913673e16, 1.0),
        ("m", "m/s", 3.0856775814913673e19, 1e3),
    ],
    ids=["km", "m"],
)
def test_float32_in_small_units_does_not_overflow(
    length_unit, speed_unit, per_kpc, per_kms
):
    """A float32 state in km or m has |x cross v|^2 or r^2 beyond the float32 range.

    8 kpc is 2.5e17 km, so |x cross v|^2 and r^4 overflow in km, and r^2 overflows
    in m. The state is converted to the potential's units first, so it matches the
    same state in kpc and km/s.
    """
    x = u.Q(jnp.asarray([8.0 * per_kpc, 0.0, 0.0], dtype=jnp.float32), length_unit)
    v = u.Q(jnp.asarray([0.0, 220.0 * per_kms, 0.0], dtype=jnp.float32), speed_unit)
    t = u.Q(0.0, "Myr")

    T = gsc.tidal_strength(POT, x, v, t=t)
    ref = gsc.tidal_strength(
        POT, u.Q([8.0, 0.0, 0.0], "kpc"), u.Q([0.0, 220.0, 0.0], "km/s"), t=t
    )
    T, ref = (u.ustrip(AllowValue, "1/Myr2", a) for a in (T, ref))
    assert jnp.isfinite(T)
    assert jnp.allclose(T, ref, rtol=1e-4, atol=0)


@pytest.mark.parametrize(
    ("length_unit", "speed_unit"),
    [("pc", "km/s"), ("kpc", "kpc/Myr")],
    ids=["converted", "same-unit"],
)
def test_integer_quantities_do_not_wrap(length_unit, speed_unit):
    """Integer positions would wrap in r^2, so they are made floats first.

    The position is 50000 in the given unit, so r^2 = 2.5e9 is past the int32
    range, with a unit conversion and without one.
    """
    t = u.Q(0.0, "Myr")
    x = u.Q(jnp.asarray([50000, 0, 0], dtype=jnp.int32), length_unit)
    v = u.Q(jnp.asarray([0, 1, 0], dtype=jnp.int32), speed_unit)
    x_float = u.Q([50000.0, 0.0, 0.0], length_unit)
    v_float = u.Q([0.0, 1.0, 0.0], speed_unit)

    T = gsc.tidal_strength(POT, x, v, t=t)
    ref = gsc.tidal_strength(POT, x_float, v_float, t=t)
    T, ref = (u.ustrip(AllowValue, "1/Myr2", a) for a in (T, ref))
    assert jnp.allclose(T, ref, rtol=1e-6, atol=0)


def test_integer_arrays_do_not_wrap():
    """A bare integer array in the potential's units is made floats too."""
    x = jnp.asarray([50000, 0, 0], dtype=jnp.int32)  # kpc
    v = jnp.asarray([0, 1, 0], dtype=jnp.int32)  # kpc / Myr
    T = gsc.tidal_strength(POT, x, v, t=0.0)
    ref = gsc.tidal_strength(POT, x.astype(float), v.astype(float), t=0.0)
    assert jnp.allclose(T, ref, rtol=1e-12, atol=0)
