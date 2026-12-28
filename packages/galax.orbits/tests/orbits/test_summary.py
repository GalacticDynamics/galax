"""Tests for the orbit summaries in `galax.orbits`."""

import jax
import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.coordinates as gc
import galax.orbits as go
import galax.potential as gp


def samples(amp=2.0):
    """Return a closed-form rosette with a vertical oscillation (Myr, kpc)."""
    t = jnp.linspace(0.0, 100.0, 1001)
    R = 8 + amp * jnp.cos(1.3 * t)
    phi = 0.7 * t
    z = 1.5 * jnp.sin(2.1 * t + 0.3)
    return t, jnp.stack([R * jnp.cos(phi), R * jnp.sin(phi), z], axis=-1)


def make_orbit(t, q):
    """Make an orbit from t (T,) in Myr and q (..., T, 3) in kpc."""
    return go.Orbit(
        q=u.Q(q, "kpc"),
        p=u.Q(jnp.zeros_like(q), "kpc/Myr"),
        t=u.Q(t, "Myr"),
        frame=gc.frames.simulation_frame,
    )


ROSETTE = make_orbit(*samples())

# Kepler: m = 1e11 Msun, started at apocenter r = 10 kpc with v = 160 km/s.
KEPLER = gp.KeplerPotential(m_tot=u.Q(1e11, "Msun"), units="galactic")
GM = KEPLER.constants["G"] * u.Q(1e11, "Msun")


def kepler_orbit(r, v):
    ts = u.Q(jnp.linspace(0, 2, 2001), "Gyr")
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q([r, 0, 0], "kpc"), p=u.Q([0, v, 0], "km/s"), t=u.Q(0.0, "Gyr")
    )
    return go.compute_orbit(KEPLER, w0, ts)


def close(x, y, rtol):
    """Compare ``x`` and ``y``, in the unit of ``x`` if it is a Quantity."""
    unit = u.unit_of(x)
    if unit is not None:
        x, y = u.ustrip(unit, x), u.ustrip(unit, y)
    np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=rtol)


# ===================================================================
# gala and drift

# gala fits each parabola with polyfit in absolute time, and galax uses divided
# differences about the middle sample, so they agree to round-off, not bitwise.
RTOL_GALA = 1e-10


def summaries(*, approximate):
    """Peri, apo and zmax of the rosette in kpc, and its eccentricity."""
    got = [
        u.ustrip("kpc", getattr(go, name)(ROSETTE, approximate=approximate))
        for name in ("pericenter", "apocenter", "zmax")
    ]
    return np.array([*got, go.eccentricity(ROSETTE, approximate=approximate)])


def pericenters():
    """Every pericenter of the rosette and its time, as (n, 2) in kpc and Myr."""
    peris, times = go.pericenter(ROSETTE, reduce=None)
    peris, times = u.ustrip("kpc", peris), u.ustrip("Myr", times)
    keep = ~np.isnan(times)
    return np.stack([peris[keep], times[keep]], axis=-1)


@pytest.fixture(scope="module")
def gala_orbit():
    """Return the rosette as a gala orbit; gala is optional (reference/README.md)."""
    pytest.importorskip("gala")
    import astropy.units as apyu
    import gala.dynamics as gad

    t, q = (np.asarray(x) for x in samples())
    p = np.gradient(q, t, axis=0)
    return gad.Orbit(pos=q.T * apyu.kpc, vel=p.T * apyu.kpc / apyu.Myr, t=t * apyu.Myr)


@pytest.mark.parametrize("approximate", [False, True])
def test_matches_gala(gala_orbit, approximate):
    exp = [
        getattr(gala_orbit, name)(approximate=approximate).to_value("kpc")
        for name in ("pericenter", "apocenter", "zmax")
    ]
    exp.append(gala_orbit.eccentricity(approximate=approximate))
    close(summaries(approximate=approximate), np.array(exp), rtol=RTOL_GALA)


def test_matches_gala_all_pericenters_and_period(gala_orbit):
    peris, times = gala_orbit.pericenter(func=None, return_times=True)
    exp = np.stack([peris.to_value("kpc"), times.to_value("Myr")], axis=-1)
    close(pericenters(), exp, rtol=RTOL_GALA)
    period = gala_orbit.estimate_period()
    exp = [period[c][0].to_value("Myr") for c in ("x", "y", "z")]
    close(u.ustrip("Myr", go.estimate_period(ROSETTE)), np.array(exp), rtol=RTOL_GALA)


# The reference files hold galax's own output at 6 significant figures; they
# catch drift on every PR, and the gala tests above check the values.
_REF = {"file_format": "text", "reference_dir": "reference/summary", "rtol": 1e-5}


@pytest.mark.array_compare(**_REF)
def test_summaries_reference():
    """Peri, apo, zmax (kpc) and eccentricity, refined then approximate."""
    return np.concat([summaries(approximate=False), summaries(approximate=True)])


@pytest.mark.array_compare(**_REF)
def test_pericenters_reference():
    """Every pericenter and its time (kpc, Myr)."""
    return pericenters()


@pytest.mark.array_compare(**_REF)
def test_period_reference():
    """The x, y and z periods (Myr)."""
    return np.asarray(u.ustrip("Myr", go.estimate_period(ROSETTE)))


# ===================================================================
# Analytic


def test_kepler_ellipse():
    orbit = kepler_orbit(10.0, 160.0)
    # Vis-viva: a = GM / (2 GM / r - v^2).
    r, v = u.Q(10.0, "kpc"), u.Q(160.0, "km/s")
    a = (GM / (2 * GM / r - v**2)).uconvert("kpc")
    e = r / a - 1  # started at apocenter
    t_r = (2 * jnp.pi * jnp.sqrt(a**3 / GM)).uconvert("Myr")

    close(go.pericenter(orbit), a * (1 - e), 1e-6)
    close(go.apocenter(orbit), a * (1 + e), 1e-6)
    close(go.eccentricity(orbit), e, 1e-6)
    close(go.estimate_period(orbit.t, orbit.q.norm()), t_r, 1e-3)
    # A Kepler orbit closes, so x and y share the radial period.
    close(go.estimate_period(orbit)[:2], t_r, 1e-3)
    assert jnp.isnan(go.estimate_period(orbit)[2])  # no z motion


def test_circular():
    vc = u.ustrip("km/s", jnp.sqrt(GM / u.Q(8.0, "kpc")))
    orbit = kepler_orbit(8.0, vc)
    # The default solver keeps r within about 1e-7 of 8 kpc.
    close(u.ustrip("kpc", go.pericenter(orbit)), 8.0, 1e-6)
    close(u.ustrip("kpc", go.apocenter(orbit)), 8.0, 1e-6)
    assert abs(go.eccentricity(orbit)) < 1e-6
    assert u.ustrip("kpc", go.zmax(orbit)) == 0


def test_exactly_flat_radius():
    """An exactly constant r counts every interior sample as an extremum."""
    t = jnp.linspace(0.0, 10.0, 50)
    orbit = make_orbit(t, jnp.broadcast_to(jnp.array([8.0, 0, 0]), (50, 3)))
    assert u.ustrip("kpc", go.pericenter(orbit)) == 8
    assert u.ustrip("kpc", go.apocenter(orbit)) == 8
    assert go.eccentricity(orbit) == 0


def test_shoulder_is_not_an_extremum():
    """Two equal samples on a rising stretch are neither a peri nor an apo."""
    t = jnp.linspace(0.0, 1.0, 5)
    x = jnp.array([1.0, 2.0, 2.0, 3.0, 4.0])
    orbit = make_orbit(t, jnp.stack([x, 0 * t, 0 * t], axis=-1))
    assert jnp.isnan(go.pericenter(orbit))
    assert jnp.isnan(go.apocenter(orbit))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_too_few_samples_is_nan(n):
    t, q = samples()
    orbit = make_orbit(t[:n], q[:n])
    vals, times = go.pericenter(orbit, reduce=None)
    assert vals.shape == times.shape == (n,)
    assert jnp.isnan(go.eccentricity(orbit))
    assert np.isnan(u.ustrip("Myr", go.estimate_period(orbit))).all()


def test_unbound_is_nan():
    orbit = kepler_orbit(10.0, 500.0)  # above the escape speed
    assert jnp.isnan(go.pericenter(orbit))
    assert jnp.isnan(go.apocenter(orbit))
    assert jnp.isnan(go.eccentricity(orbit))


def test_parabola_vertex_on_uneven_grid():
    """The refinement is exact for a parabola, however the samples are spaced."""
    t = jnp.array([0.0, 0.1, 0.25, 0.5, 0.8, 1.0])
    x = 5 - 3 * (t - 0.37) ** 2
    orbit = make_orbit(t, jnp.stack([x, 0 * t, 0 * t], axis=-1))
    vals, times = go.apocenter(orbit, reduce=None)
    keep = ~np.isnan(u.ustrip("Myr", times))
    close(u.ustrip("kpc", vals)[keep], [5.0], 1e-14)
    close(u.ustrip("Myr", times)[keep], [0.37], 1e-14)
    assert vals.shape == times.shape == (6,)


def test_reversed_time():
    t, q = samples()
    back = make_orbit(t[::-1], q[::-1])
    for name in ("pericenter", "apocenter", "zmax"):
        close(getattr(go, name)(back), getattr(go, name)(ROSETTE), 1e-12)
    close(go.estimate_period(back), go.estimate_period(ROSETTE), 1e-12)


def test_phase_space_coordinate():
    """A plain phase-space coordinate gives the same as the orbit."""
    w = gc.PhaseSpaceCoordinate(
        q=ROSETTE.q, p=ROSETTE.p, t=ROSETTE.t, frame=ROSETTE.frame
    )
    for name in ("pericenter", "apocenter", "zmax", "eccentricity", "estimate_period"):
        close(getattr(go, name)(w), getattr(go, name)(ROSETTE), 0)


def test_nan_sample_or_repeated_time():
    """A NaN sample or a repeated time leaves the value and gradient finite."""
    t = samples()[0]

    def peri(amp, t=t, bad=500):
        q = samples(amp)[1].at[bad].set(jnp.nan)
        return u.ustrip("kpc", go.pericenter(make_orbit(t, q)))

    assert jnp.isfinite(peri(2.0))
    assert jnp.isfinite(
        go.eccentricity(make_orbit(t, samples()[1].at[500].set(jnp.nan)))
    )
    assert jnp.isfinite(jax.grad(peri)(2.0))
    # Repeat a time far from any extremum, then right next to the first
    # pericenter (sample 25): it is kept unrefined, not dropped.
    for i in (10, 24):
        t_rep = t.at[i].set(t[i + 1])
        assert jnp.isfinite(jax.grad(lambda a, t_rep=t_rep: peri(a, t_rep, 0))(2.0))
    vals, _ = go.pericenter(make_orbit(t_rep, samples()[1]), reduce=None)
    assert jnp.isfinite(u.ustrip("kpc", vals)[25])


# ===================================================================
# Batches, transforms


def test_batch_matches_loop():
    t, q1 = samples()
    _, q2 = samples(amp=1.0)
    orbit = make_orbit(t, jnp.stack([q1, q2]))
    for name in ("pericenter", "apocenter", "zmax", "eccentricity", "estimate_period"):
        got = getattr(go, name)(orbit)
        each = [getattr(go, name)(make_orbit(t, qi)) for qi in (q1, q2)]
        close(got, jnp.stack(each), 1e-12)


def test_jit_vmap_grad():
    t = samples()[0]

    def peri(amp):
        return u.ustrip("kpc", go.pericenter(make_orbit(t, samples(amp)[1])))

    close(jax.jit(peri)(2.0), peri(2.0), 1e-12)
    close(jax.vmap(peri)(jnp.array([1.0, 2.0])), [peri(1.0), peri(2.0)], 1e-12)
    h = 1e-5
    close(jax.grad(peri)(2.0), (peri(2.0 + h) - peri(2.0 - h)) / (2 * h), 1e-6)


# ===================================================================
# estimate_period arguments


def test_estimate_period_plain_arrays():
    t, q = samples()
    r = jnp.linalg.norm(q, axis=-1)
    got = go.estimate_period(t, r, amplitude_threshold=0.01)
    close(got, u.ustrip("Myr", go.estimate_period(u.Q(t, "Myr"), u.Q(r, "kpc"))), 1e-12)
    with pytest.raises(TypeError, match="plain amplitude_threshold"):
        go.estimate_period(t, r)
    # The threshold is converted to the unit of f: r swings by about 4 kpc.
    r_pc = u.Q(1000 * r, "pc")
    assert jnp.isfinite(go.estimate_period(t, r_pc, amplitude_threshold=u.Q(3, "kpc")))
    assert jnp.isnan(go.estimate_period(t, r_pc, amplitude_threshold=u.Q(5, "kpc")))


def test_estimate_period_no_samples():
    """An orbit with no samples has no peaks, so its period is NaN."""
    empty = jnp.zeros((0,))
    assert jnp.isnan(go.estimate_period(empty, empty, amplitude_threshold=0.0))


def test_reduce():
    """A custom reduce reaches the extrema, also through the method."""
    exp = u.Q(pericenters()[:, 0].min(), "kpc")
    close(ROSETTE.pericenter(reduce=jnp.nanmin), exp, 1e-14)


@pytest.mark.parametrize("t", [jnp.zeros(()), jnp.zeros(4), jnp.zeros((2, 4))])
def test_bad_time_shape(t):
    """``t`` needs the T of ``f``: a scalar or another length raises."""
    with pytest.raises(ValueError, match="with the T"):
        go.estimate_period(t, jnp.zeros((2, 3)), amplitude_threshold=0)
