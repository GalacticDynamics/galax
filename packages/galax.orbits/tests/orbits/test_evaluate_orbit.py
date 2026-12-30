"""`galax.orbits.integrate.evaluate_orbit` over a range of potentials.

These assertions used to live on `AbstractPotential_Test`, the contract
inherited by 42 test classes across 41 files in `galax.potential`'s test tree,
where they ran 84 times -- twice for each. That made the *potential* portion's
tests require a higher portion, so the tree could not collect without the
higher portion installed. It is the inversion #937 removed from the
*coordinates* contract, which carried a `test_angular_momentum` calling
`gd.specific_angular_momentum`; that one was rewritten into this tree rather
than relocated, for the same reason.

They assert properties of the integration -- the returned type, its shape, and
that the requested times come back -- not of any particular force law, so
breadth over all 42 bought little. What it did cover is the kinds of
potential that reach the solver differently, which is what the parametrization
below keeps: a simple analytic profile, a cuspy halo, a composite of several
components, and the degenerate zero-force case.
"""

import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.coordinates as gc
import galax.integrate as gi
import galax.orbits as go
import galax.orbits.custom_types as gt
import galax.potential as gp

# One per kind that reaches the solver differently, not one per potential.
POTENTIALS = {
    "kepler": gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic"),
    "hernquist": gp.HernquistPotential(
        m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5.0, "kpc"), units="galactic"
    ),
    "nfw": gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20.0, "kpc"), units="galactic"),
    "composite": gp.MilkyWayPotential(),
    "null": gp.NullPotential(units="galactic"),
}


@pytest.fixture(params=list(POTENTIALS), ids=list(POTENTIALS))
def pot(request: pytest.FixtureRequest) -> gp.AbstractPotential:
    """Return one potential of each kind that reaches the solver differently."""
    return POTENTIALS[request.param]


@pytest.fixture
def xv(pot: gp.AbstractPotential) -> gt.Sz6:
    """Return a bare 6-vector in the potential's own unit system.

    Bare rather than a `Quantity`, which is what `evaluate_orbit` accepts here
    and what the original fixtures built with `jnp.concat([x.value, v.value])`.
    """
    x = u.Q(jnp.asarray([1.0, 2.0, 3.0]), pot.units["length"])
    v = u.Q(jnp.asarray([4.0, 5.0, 6.0]), pot.units["speed"])
    return jnp.concat([x.value, v.value])


@pytest.fixture
def ts() -> gt.QuSzTime:
    """Return the save times."""
    return u.Q(jnp.linspace(0.0, 1.0, 100), "Myr")


def test_evaluate_orbit(pot: gp.AbstractPotential, xv: gt.Sz6, ts: gt.QuSzTime) -> None:
    """A single initial condition gives one orbit over the requested times.

    `t` is the save-times array handed back, not a recomputed one, so it
    compares exactly -- for a batch too, where each orbit has its own row.
    """
    orbit = go.integrate.evaluate_orbit(pot, xv, ts)
    assert isinstance(orbit, go.Orbit)
    assert orbit.shape == (len(ts),)
    assert jnp.array_equal(orbit.t, ts)


def test_evaluate_orbit_batch(
    pot: gp.AbstractPotential, xv: gt.Sz6, ts: gt.QuSzTime
) -> None:
    """A batch of initial conditions keeps its leading shape."""
    orbits = go.integrate.evaluate_orbit(pot, xv[None, :], ts)
    assert isinstance(orbits, go.Orbit)
    assert orbits.shape == (1, len(ts))
    assert jnp.array_equal(orbits.t, ts[None])

    orbits = go.integrate.evaluate_orbit(pot, jnp.stack([xv, xv], axis=0), ts)
    assert isinstance(orbits, go.Orbit)
    assert orbits.shape == (2, len(ts))
    assert jnp.array_equal(orbits.t, jnp.stack([ts, ts]))


def test_dense_fixed_step_solver() -> None:
    """A fixed-step solver with ``dt0`` integrates densely."""
    import diffrax as dfx

    solver = go.OrbitSolver(
        solver=gi.Leapfrog(), stepsize_controller=dfx.ConstantStepSize()
    )
    pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
    w0 = gc.PhaseSpacePosition(q=u.Q([8.0, 0, 0], "kpc"), p=u.Q([0.0, 220, 0], "km/s"))
    orbit = go.integrate.evaluate_orbit(
        pot, w0, u.Q([0.0, 100.0], "Myr"), solver=solver, dt0=1.0, dense=True
    )
    assert orbit.interpolant.evaluate(u.Q(50.0, "Myr")).q.shape == ()


def test_scalar_time_gives_scalar_orbit() -> None:
    """A single scalar time gives an orbit of shape ``()``, not ``(1,)``."""
    pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
    w0 = gc.PhaseSpacePosition(q=u.Q([8.0, 0, 0], "kpc"), p=u.Q([0.0, 220, 0], "km/s"))
    orbit = go.integrate.evaluate_orbit(pot, w0, u.Q(500.0, "Myr"))
    assert orbit.shape == ()
    assert orbit.t.shape == ()


def test_dense_evaluate_orbit_is_interpolated() -> None:
    """``dense=True`` returns an orbit that carries an interpolant."""
    pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q([8.0, 0, 0], "kpc"), p=u.Q([0.0, 220, 0], "km/s"), t=u.Q(0.0, "Myr")
    )
    orbit = go.integrate.evaluate_orbit(pot, w0, u.Q([0.0, 100.0], "Myr"), dense=True)
    assert orbit.interpolant is not None
    assert orbit.interpolant.evaluate(u.Q(50.0, "Myr")).q.shape == ()


def test_length_one_time_drops_the_time_axis() -> None:
    """A time array of length 1 gives the same orbit as a scalar time."""
    pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
    w0 = gc.PhaseSpacePosition(q=u.Q([8.0, 0, 0], "kpc"), p=u.Q([0.0, 220, 0], "km/s"))
    orbit = go.integrate.evaluate_orbit(pot, w0, u.Q([500.0], "Myr"))
    assert orbit.shape == ()
    assert orbit.t.shape == ()


def test_tuple_of_arrays_w0() -> None:
    """A ``(q, p)`` tuple of arrays in the potential's units is a position at t[0]."""
    pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
    ts = u.Q([0.0, 100.0], "Myr")
    q = u.Q([8.0, 0, 0], "kpc").ustrip("kpc")
    p = u.Q([0.0, 220, 0], "km/s").ustrip(pot.units["speed"])
    from_tuple = go.integrate.evaluate_orbit(pot, (q, p), ts)
    w0 = gc.PhaseSpacePosition(q=u.Q(q, "kpc"), p=u.Q(p, pot.units["speed"]))
    from_psp = go.integrate.evaluate_orbit(pot, w0, ts)
    assert jnp.array_equal(from_tuple.q.x, from_psp.q.x)
