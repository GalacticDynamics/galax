"""The deprecated `Integrator`, `InterpolatedPhaseSpaceCoordinate` and friends."""

import diffrax as dfx
import pytest

import unxt as u

import galax.coordinates as gc
import galax.orbits as go
import galax.orbits.integrate as goi
import galax.potential as gp

POT = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
W0 = gc.PhaseSpacePosition(q=u.Q([8.0, 0, 0], "kpc"), p=u.Q([0.0, 220, 0], "km/s"))
TS = u.Q([0.0, 100.0], "Myr")


def test_integrator_warns() -> None:
    """Constructing an `Integrator` warns, pointing at the caller."""
    with pytest.warns(DeprecationWarning, match="`Integrator` is deprecated") as rec:
        goi.Integrator()
    assert rec[0].filename == __file__


def test_integrator_warning_says_how_to_match_its_tolerance() -> None:
    """The warning names the old tolerances and `compute_orbit`."""
    with pytest.warns(DeprecationWarning, match=r"rtol=1e-7, atol=1e-7.*dt0"):
        goi.Integrator()


def test_dense_integrator_warns_about_its_return_type() -> None:
    """A dense `Integrator` call builds the deprecated interpolated coordinate."""
    with pytest.warns(DeprecationWarning, match="`Integrator` is deprecated"):
        integ = goi.Integrator()
    with pytest.warns(
        DeprecationWarning, match="`InterpolatedPhaseSpaceCoordinate` is deprecated"
    ):
        integ(go.HamiltonianField(POT), W0, TS[0], TS[1], dense=True)


def test_evaluate_orbit_integrator_keyword_warns() -> None:
    """`integrator=` is deprecated; the orbit still comes back."""
    with pytest.warns(DeprecationWarning, match="`Integrator` is deprecated"):
        integ = goi.Integrator()
    with pytest.warns(DeprecationWarning, match="integrator=.*deprecated"):
        orbit = goi.evaluate_orbit(POT, W0, TS, integrator=integ)
    assert orbit.shape == (2,)


def test_default_integrator_is_a_deprecated_attribute() -> None:
    """`default_integrator` is built on access, with one warning."""
    with pytest.warns(DeprecationWarning, match="`default_integrator` is deprecated"):
        integ = goi.default_integrator
    assert isinstance(integ, goi.Integrator)


def test_unknown_attribute_still_raises() -> None:
    """The module `__getattr__` only serves the deprecated name."""
    name = "nope"
    with pytest.raises(AttributeError, match=f"no attribute {name!r}"):
        getattr(goi, name)


def test_default_solver_matches_the_old_integrator_default() -> None:
    """`evaluate_orbit` keeps the `Integrator` tolerances (1e-7, not 1e-8)."""
    ctrl = go._src.legacy.integrator.DEFAULT_SOLVER.stepsize_controller
    assert isinstance(ctrl, dfx.PIDController)
    assert (ctrl.rtol, ctrl.atol) == (1e-7, 1e-7)
