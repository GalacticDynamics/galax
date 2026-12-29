"""The deprecated `Integrator`, `InterpolatedPhaseSpaceCoordinate` and friends."""

import warnings

import diffrax as dfx
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.coordinates as gc
import galax.integrate as gi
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
    # A solver no other test uses, so the call is traced here and warns.
    with pytest.warns(DeprecationWarning, match="`Integrator` is deprecated"):
        integ = goi.Integrator(go.OrbitSolver(max_steps=12345))
    with pytest.warns(
        DeprecationWarning, match="`InterpolatedPhaseSpaceCoordinate` is deprecated"
    ):
        integ(go.HamiltonianField(POT), W0, TS[0], TS[1], dense=True)


def test_evaluate_orbit_integrator_keyword_warns() -> None:
    """`integrator=` warns at the caller; the orbit still comes back."""
    with pytest.warns(DeprecationWarning, match="`Integrator` is deprecated"):
        integ = goi.Integrator()
    with pytest.warns(DeprecationWarning, match="integrator=.*deprecated") as rec:
        orbit = goi.evaluate_orbit(POT, W0, TS, integrator=integ)
    assert rec[0].filename == __file__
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


def _integrator() -> goi.Integrator:
    """Build a default `Integrator` without the warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return goi.Integrator()


def test_evaluate_orbit_default_matches_the_integrator_path() -> None:
    """The `OrbitSolver` default gives the orbit the old `Integrator` gave."""
    with pytest.warns(DeprecationWarning, match="integrator=.*deprecated"):
        old = goi.evaluate_orbit(POT, W0, TS, integrator=_integrator())
    new = goi.evaluate_orbit(POT, W0, TS)
    assert new.shape == old.shape == (2,)
    assert jnp.array_equal(new.q.x, old.q.x)
    assert jnp.array_equal(new.p.y, old.p.y)


def test_evaluate_orbit_integrator_excludes_solver_and_dt0() -> None:
    """`integrator=` with `solver=` or `dt0=` raises rather than dropping them."""
    with pytest.raises(TypeError, match="can't be combined"):
        goi.evaluate_orbit(POT, W0, TS, integrator=_integrator(), dt0=1.0)
    with pytest.raises(TypeError, match="can't be combined"):
        goi.evaluate_orbit(
            POT, W0, TS, integrator=_integrator(), solver=go.OrbitSolver()
        )


def test_dense_result_copies_do_not_warn_again() -> None:
    """Only building the dense result warns; `.w()` and friends copy it silently."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        wd = _integrator()(go.HamiltonianField(POT), W0, TS[0], TS[1], dense=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wd.w(units=POT.units)


def test_evaluate_orbit_integrator_keyword_t_warns_at_the_caller() -> None:
    """The keyword-`t` call form attributes the warning to the caller too."""
    with pytest.warns(DeprecationWarning, match="integrator=.*deprecated") as rec:
        goi.evaluate_orbit(POT, W0, t=TS, integrator=_integrator())
    assert rec[0].filename == __file__


def test_default_solver_has_the_documented_values() -> None:
    """The documented defaults: Dopri8, rtol=atol=1e-7 and 2**16 steps."""
    solver = _integrator().dynamics_solver
    assert isinstance(solver.solver, dfx.Dopri8)
    assert solver.solver.scan_kind == "bounded"
    assert isinstance(solver.stepsize_controller, dfx.PIDController)
    assert (solver.stepsize_controller.rtol, solver.stepsize_controller.atol) == (
        1e-7,
        1e-7,
    )
    assert solver.max_steps == 2**16
    # and `evaluate_orbit` runs on that, not on the tighter `OrbitSolver()` default
    default = goi.evaluate_orbit(POT, W0, TS)
    explicit = goi.evaluate_orbit(POT, W0, TS, solver=solver)
    assert jnp.array_equal(default.q.x, explicit.q.x)


@pytest.mark.filterwarnings(
    "ignore:`Integrator` is deprecated:DeprecationWarning",
    "ignore:`evaluate_orbit.*integrator=.*` is deprecated:DeprecationWarning",
    "ignore:`InterpolatedPhaseSpaceCoordinate` is deprecated:DeprecationWarning",
)
def test_dense_integrator_without_max_steps_in_diffeq_kw() -> None:
    """A ``diffeq_kw`` with no ``max_steps`` key can still integrate densely."""
    integ = goi.Integrator(
        go.OrbitSolver(
            solver=gi.Leapfrog(), stepsize_controller=dfx.ConstantStepSize()
        ),
        diffeq_kw={"dt0": 1.0},
    )
    orbit = goi.evaluate_orbit(POT, W0, TS, integrator=integ, dense=True)
    assert orbit.interpolant.evaluate(u.Q(50.0, "Myr")).q.shape == ()
