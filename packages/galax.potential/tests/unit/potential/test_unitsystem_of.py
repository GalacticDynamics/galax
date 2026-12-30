"""`u.unitsystem_of` reports the unit system of potentials and densities."""

import unxt as u

import galax.potential as gp


def test_potential() -> None:
    pot = gp.NFWPotential(m=1e12, r_s=10, units="galactic")
    assert u.unitsystem_of(pot) == u.unitsystems.galactic


def test_composite_and_component() -> None:
    mw = gp.MilkyWayPotential2022()
    assert u.unitsystem_of(mw) == u.unitsystems.galactic
    assert u.unitsystem_of(mw["halo"]) == u.unitsystems.galactic


def test_density() -> None:
    dens = gp.NFWDensity(m=u.Q(1e12, "Msun"), r_s=u.Q(15, "kpc"), units="galactic")
    assert u.unitsystem_of(dens) == u.unitsystems.galactic


def test_dimensionless_potential() -> None:
    # A potential with dimensioned parameters can't be built from bare values or
    # quantities in the dimensionless system, and fails to evaluate when given
    # `Constant` parameters, so this uses a parameter-free one.
    # The answer equals unxt's fallback for unregistered objects, so callers
    # tell the two apart by a parameter's dimension, not by the unit system.
    pot = gp.NullPotential(units="dimensionless")
    assert u.unitsystem_of(pot) == u.unitsystems.dimensionless


def test_solarsystem() -> None:
    pot = gp.KeplerPotential(m_tot=1.0, units="solarsystem")
    assert u.unitsystem_of(pot) == u.unitsystems.solarsystem
