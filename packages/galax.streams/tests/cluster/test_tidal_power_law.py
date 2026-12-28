"""Tests for `galax.streams.cluster.TidalPowerLawMassRate`."""

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import unxt as u
from unxt.quantity import AllowValue

import galax.coordinates as gc
import galax.orbits as go
import galax.potential as gp
import galax.streams.cluster as gsc
from galax.streams._src.cluster.dmdt import _TIDAL_RATIO_FLOOR as FLOOR

TREF = 1e-3  # 1 / Myr2, the field's default tidal_ref
AMP = 2e-3  # Msun / Myr
M = 1e4  # Msun

# ---------------------------------------------------------------------
# A point mass, where everything is known.

KEPLER = gp.KeplerPotential(m_tot=u.Q(1e11, "Msun"), units="galactic")
G = u.ustrip(AllowValue, "kpc3 / (solMass Myr2)", KEPLER.constants["G"])
GM = G * 1e11  # kpc3 / Myr2
R = 8.0  # kpc
OMEGA = (GM / R**3) ** 0.5  # 1 / Myr
T_CIRC = 3 * GM / R**3  # 1 / Myr2


def circular_orbit(n: int = 11, t1: float = 1000.0) -> go.Orbit:
    """Build a hand-set circular orbit, saved only (no interpolant)."""
    ts = jnp.linspace(0.0, t1, n)
    c, s = jnp.cos(OMEGA * ts), jnp.sin(OMEGA * ts)
    z = jnp.zeros_like(ts)
    return go.Orbit(
        q=u.Q(R * jnp.stack([c, s, z], axis=-1), "kpc"),
        p=u.Q(R * OMEGA * jnp.stack([-s, c, z], axis=-1), "kpc/Myr"),
        t=u.Q(ts, "Myr"),
        frame=gc.frames.SimulationFrame(),
    )


# ---------------------------------------------------------------------
# An eccentric orbit in the Milky Way, integrated.

MW = gp.MilkyWayPotential2022()
W0 = gc.PhaseSpaceCoordinate(
    q=u.Q([8.0, 0.0, 1.0], "kpc"),
    p=u.Q([20.0, 90.0, 30.0], "km/s"),
    t=u.Q(0.0, "Myr"),
)
T_END = 1000.0  # Myr
ORBIT_DENSE = go.integrate.evaluate_orbit(MW, W0, u.Q([0.0, T_END], "Myr"), dense=True)
ORBIT_SAVED = go.integrate.evaluate_orbit(
    MW, W0, u.Q(jnp.linspace(0.0, T_END, 501), "Myr")
)
ORBIT_SAVED_FINE = go.integrate.evaluate_orbit(
    MW, W0, u.Q(jnp.linspace(0.0, T_END, 2001), "Myr")
)

# ---------------------------------------------------------------------
# The envelope of a stripping model: a start switch and binned residuals.

RAMP = gp.params.LogisticRamp(t_mid=u.Q(200.0, "Myr"), width=u.Q(20.0, "Myr"))
STEPS = gp.params.PiecewiseConstant(
    edges=u.Q(jnp.asarray([0.0, 300.0, 700.0, 1000.0]), "Myr"),
    values=u.Q(jnp.asarray([1.0, 2.0, 3.0]), ""),
)


def strength_at(t: float) -> float:
    """Return T at time t on the dense eccentric orbit, evaluated directly."""
    w = ORBIT_DENSE(u.Q(t, "Myr"))
    return float(u.ustrip(AllowValue, "1/Myr2", gsc.tidal_strength(MW, w)))


def args_for(orbit, pot):
    return {"orbit": orbit, "potential": pot}


def close(actual, expected, rtol):
    """Compare to a relative tolerance only, with no absolute floor."""
    return jnp.allclose(actual, expected, rtol=rtol, atol=0)


# ---------------------------------------------------------------------


def test_alpha_zero_is_constant_and_matches_constant_mass_rate():
    """With alpha = 0 and no envelope the rate is -amplitude, also in a solve."""
    field = gsc.TidalPowerLawMassRate(0.0, 30.0, amplitude=AMP)
    args = args_for(circular_orbit(), KEPLER)

    assert close(field(100.0, M, args), -AMP, 1e-14)

    solver = gsc.MassSolver(
        dfx.Euler(), stepsize_controller=dfx.ConstantStepSize(), event=None
    )
    t0, t1 = u.Q(0.0, "Myr"), u.Q(500.0, "Myr")
    kw = {"dt0": u.Q(1.0, "Myr"), "saveat": u.Q(jnp.linspace(0.0, 500.0, 6), "Myr")}
    got = solver.solve(field, u.Q(M, "Msun"), t0, t1, args=args, **kw)
    ref = solver.solve(gsc.ConstantMassRate(-AMP), u.Q(M, "Msun"), t0, t1, **kw)
    assert close(got.ys, ref.ys, 1e-12)


@pytest.mark.parametrize("tau", [0.0, 37.0, 5000.0], ids=["0", "37", "past-end"])
@pytest.mark.parametrize("t", [0.0, 410.0])
def test_alpha_one_on_a_circular_orbit_is_three_gm_over_r_cubed(t, tau):
    """On a circular orbit T is 3GM/r^3 for all times, so tau does not matter."""
    field = gsc.TidalPowerLawMassRate(1.0, tau, amplitude=AMP)
    rate = field(t, M, args_for(circular_orbit(), KEPLER))
    assert close(rate, -AMP * T_CIRC / TREF, 1e-12)


def test_alpha_one_on_an_integrated_circular_orbit():
    """Along an integrated orbit the rate holds to the integrator's tolerance."""
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q([R, 0.0, 0.0], "kpc"),
        p=u.Q([0.0, R * OMEGA, 0.0], "kpc/Myr"),
        t=u.Q(0.0, "Myr"),
    )
    orbit = go.integrate.evaluate_orbit(
        KEPLER, w0, u.Q([0.0, 1000.0], "Myr"), dense=True
    )
    field = gsc.TidalPowerLawMassRate(1.0, 50.0, amplitude=AMP)
    rate = field(120.0, M, args_for(orbit, KEPLER))
    assert close(rate, -AMP * T_CIRC / TREF, 1e-6)


@pytest.mark.parametrize("t", [0.0, 120.0, 500.0])
def test_rate_at_t_is_the_formula_at_t_plus_tau(t):
    """The rate at t is evaluated by hand at t + tau."""
    alpha, tau = 1.5, 40.0
    field = gsc.TidalPowerLawMassRate(alpha, tau, amplitude=AMP)
    rate = field(t, M, args_for(ORBIT_DENSE, MW))
    expected = -AMP * (strength_at(t + tau) / TREF) ** alpha
    assert close(rate, expected, 1e-10)


@pytest.mark.parametrize("orbit", [ORBIT_DENSE, ORBIT_SAVED], ids=["dense", "saved"])
@pytest.mark.parametrize(
    ("t", "tau", "edge"),
    [
        (-10.0, 0.0, 0.0),
        (20.0, -50.0, 0.0),
        (T_END - 10, 60.0, T_END),
        (T_END + 10, 0.0, T_END),
    ],
    ids=["before-start", "negative-tau", "past-end", "t-past-end"],
)
def test_time_outside_the_orbit_holds_the_end_value(orbit, t, tau, edge):
    """A time t + tau before the start or past the end gives the rate at that end.

    The orbit is eccentric, so T changes along it and an extrapolated value would
    differ from the end value.
    """
    args = args_for(orbit, MW)
    shifted = gsc.TidalPowerLawMassRate(1.5, tau, amplitude=AMP)(t, M, args)
    at_edge = gsc.TidalPowerLawMassRate(1.5, 0.0, amplitude=AMP)(edge, M, args)
    assert close(shifted, at_edge, 1e-12)


def test_dense_orbit_uses_the_interpolants_span_not_the_saved_times():
    """A dense orbit saved at one time is still evaluated across its interpolant."""
    narrow = eqx.tree_at(
        lambda o: (o.q, o.p, o.t),
        ORBIT_DENSE,
        (ORBIT_DENSE.q[-1:], ORBIT_DENSE.p[-1:], ORBIT_DENSE.t[-1:]),
    )
    field = gsc.TidalPowerLawMassRate(1.5, 40.0, amplitude=AMP)
    full = field(120.0, M, args_for(ORBIT_DENSE, MW))
    assert close(field(120.0, M, args_for(narrow, MW)), full, 1e-12)


def test_dense_orbit_in_a_unit_system_with_a_rounded_time_conversion():
    """The clamp does not step past the interpolant's end when units differ.

    700 Myr is 0.7000000000000001 Gyr, and that is 700.0000000000001 Myr again,
    one ulp past the end of an interpolant that is checked without a tolerance.
    """
    orbit = go.integrate.evaluate_orbit(MW, W0, u.Q([0.0, 700.0], "Myr"), dense=True)
    kw = {
        "amplitude": u.Q(AMP, "Msun/Myr"),
        "tidal_ref": u.Q(TREF, "1/Myr2"),
        "envelope": (RAMP,),
    }
    gyr = u.unitsystem("kpc", "Gyr", "Msun", "rad")
    in_gyr = gsc.TidalPowerLawMassRate(1.0, 0.2, units=gyr, **kw)  # tau = 200 Myr
    in_myr = gsc.TidalPowerLawMassRate(1.0, 200.0, **kw)
    got = in_gyr(0.6, M, args_for(orbit, MW))  # Msun / Gyr
    ref = in_myr(600.0, M, args_for(orbit, MW))  # Msun / Myr
    assert close(got, 1000 * ref, 1e-12)


def test_the_rate_takes_an_array_of_times():
    """An array of times gives the rate at each, for the grid function."""
    field = gsc.TidalPowerLawMassRate(1.5, 40.0, amplitude=AMP, envelope=(RAMP,))
    ts = jnp.linspace(0.0, 900.0, 7)
    args = args_for(ORBIT_DENSE, MW)
    batched = field(ts, M, args)
    assert batched.shape == ts.shape
    assert close(batched, jnp.stack([field(t, M, args) for t in ts]), 1e-12)


def test_dense_and_saved_orbits_agree_within_a_bound_set_by_the_grid():
    """Linear interpolation of T on saved times converges as the grid refines."""
    field = gsc.TidalPowerLawMassRate(1.0, 40.0, amplitude=AMP)
    ts = jnp.linspace(0.0, 950.0, 78)  # 12.34 Myr steps, off both grids but the ends

    def error(orbit):
        dense = jax.vmap(lambda t: field(t, M, args_for(ORBIT_DENSE, MW)))(ts)
        saved = jax.vmap(lambda t: field(t, M, args_for(orbit, MW)))(ts)
        return float(jnp.max(jnp.abs(saved / dense - 1)))

    coarse, fine = error(ORBIT_SAVED), error(ORBIT_SAVED_FINE)
    assert coarse < 5e-2  # 2 Myr spacing
    assert fine < coarse / 8  # 4x the points, much less error


def test_backward_saved_orbit_matches_the_forward_one():
    """An orbit saved backward in time (decreasing t) is sorted before interp."""
    rev = eqx.tree_at(
        lambda o: (o.q, o.p, o.t),
        ORBIT_SAVED,
        (ORBIT_SAVED.q[::-1], ORBIT_SAVED.p[::-1], ORBIT_SAVED.t[::-1]),
    )
    field = gsc.TidalPowerLawMassRate(1.0, 40.0, amplitude=AMP)
    fwd = field(300.0, M, args_for(ORBIT_SAVED, MW))
    bwd = field(300.0, M, args_for(rev, MW))
    assert close(fwd, bwd, 1e-12)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 2.0])
def test_no_tidal_limit_is_the_floor(alpha):
    """T <= 0 (a radial orbit in a harmonic potential) gives the floor ** alpha."""
    pot = gp.HarmonicOscillatorPotential(omega=u.Q(0.03, "1/Myr"), units="galactic")
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q([4.0, 0.0, 0.0], "kpc"),
        p=u.Q([0.0, 0.0, 0.0], "kpc/Myr"),
        t=u.Q(0.0, "Myr"),
    )
    orbit = go.integrate.evaluate_orbit(pot, w0, u.Q([0.0, 500.0], "Myr"), dense=True)
    args = args_for(orbit, pot)

    field = gsc.TidalPowerLawMassRate(alpha, 20.0, amplitude=AMP)
    assert close(field(100.0, M, args), -AMP * FLOOR**alpha, 1e-12)

    def rate(a, tau):
        return gsc.TidalPowerLawMassRate(a, tau, amplitude=AMP)(100.0, M, args)

    grads = jax.grad(rate, (0, 1))(alpha, 20.0)
    assert all(jnp.isfinite(g) for g in grads)


@pytest.mark.parametrize(
    ("t", "ramp", "step"),
    [
        (250.0, jax.nn.sigmoid((250.0 - 200.0) / 20.0), 1.0),
        (500.0, jax.nn.sigmoid((500.0 - 200.0) / 20.0), 2.0),
    ],
)
def test_envelope_multiplies_the_rate_at_the_unshifted_time(t, ramp, step):
    """The envelope values multiply the rate and are not shifted by tau."""
    field = gsc.TidalPowerLawMassRate(0.0, 100.0, amplitude=AMP, envelope=(RAMP, STEPS))
    rate = field(t, M, args_for(ORBIT_DENSE, MW))
    assert close(rate, -AMP * ramp * step, 1e-12)


@pytest.mark.parametrize("orbit", [ORBIT_DENSE, ORBIT_SAVED], ids=["dense", "saved"])
def test_gradients_are_finite_and_reach_every_parameter(orbit):
    """Gradients are finite, and alpha, tau, amplitude and the envelope feed in."""
    field = gsc.TidalPowerLawMassRate(1.2, 40.0, amplitude=AMP, envelope=(RAMP, STEPS))
    args = args_for(orbit, MW)

    grad = eqx.filter_grad(lambda f: f(250.0, M, args))(field)
    leaves = jax.tree.leaves(eqx.filter(grad, eqx.is_inexact_array))
    assert leaves
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)
    assert float(grad.alpha) != 0.0
    assert float(grad.tau) != 0.0
    assert float(grad.amplitude) != 0.0
    t_mid, values = grad.envelope[0].t_mid, grad.envelope[1].values
    assert float(u.ustrip(AllowValue, t_mid.unit, t_mid)) != 0.0
    assert bool(jnp.any(u.ustrip(AllowValue, values.unit, values) != 0.0))


def test_fields_vmap():
    """A batch of fields, one per stream, vmaps and matches a loop."""
    args = args_for(ORBIT_DENSE, MW)
    alphas, taus = jnp.asarray([0.0, 1.0, 2.0]), jnp.asarray([0.0, 10.0, 20.0])

    def one(alpha, tau):
        return gsc.TidalPowerLawMassRate(alpha, tau, amplitude=AMP)(250.0, M, args)

    batched = jax.vmap(one)(alphas, taus)
    looped = jnp.stack([one(a, t) for a, t in zip(alphas, taus, strict=True)])
    assert close(batched, looped, 1e-12)


def test_dimension_checks():
    """Quantities of the wrong dimensions are rejected."""
    with pytest.raises(ValueError, match="`tau` must have dimensions"):
        gsc.TidalPowerLawMassRate(1.0, u.Q(1.0, "kpc"))
    with pytest.raises(ValueError, match="`amplitude` must have dimensions"):
        gsc.TidalPowerLawMassRate(1.0, 0.0, amplitude=u.Q(1.0, "kpc"))
    with pytest.raises(ValueError, match="`tidal_ref` must have dimensions"):
        gsc.TidalPowerLawMassRate(1.0, 0.0, tidal_ref=u.Q(1.0, "Myr"))
