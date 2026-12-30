"""Unit systems along a path."""

import equinox as eqx
import jax.numpy as jnp
import pytest
from plum import dispatch

import unxt as u

import galax.potential as gp
from galax.interop.numpyro._units import (
    UnitSystemNotFoundError,
    bare_unit,
    leaf_dimension,
    path_unitsystem,
    to_leaf,
)


class Holder(eqx.Module):
    """A tree with its own unit system, like a problem."""

    units: u.AbstractUnitSystem = eqx.field(static=True)
    pot: gp.AbstractPotential


@dispatch
def unitsystem_of(obj: Holder, /) -> u.AbstractUnitSystem:
    return obj.units


class Plain(eqx.Module):
    """A tree with a dimensionless quantity and no registered unit system."""

    q: u.Q


def test_quantity_leaf_read_in_tree_units() -> None:
    tree = {"pot": gp.MilkyWayPotential2022(), "d": u.Q(8000.0, "pc")}
    assert bare_unit(tree, "d", "galactic") == u.unit("kpc")


def test_parameter_read_in_potential_units() -> None:
    assert bare_unit(gp.MilkyWayPotential2022(), "nucleus.r_s", None) == u.unit("kpc")


def test_innermost_unit_system_wins() -> None:
    inner = gp.HernquistPotential(1.0, 1.0, units="solarsystem")
    tree = Holder(units=u.unitsystems.galactic, pot=inner)
    assert path_unitsystem(tree, "pot.r_s", None) == u.unitsystems.solarsystem
    assert bare_unit(tree, "pot.r_s", None) == u.unit("AU")


def test_dimensionless_leaf_needs_no_unit_system() -> None:
    tree = Plain(q=u.Q(2.0, ""))
    assert path_unitsystem(tree, "q", None) is None
    assert bare_unit(tree, "q", None) == u.unit("")


def test_bare_leaf_stays_bare() -> None:
    pot = gp.NFWPotential(m=1e12, r_s=10.0, units="galactic")
    tree = {"pot": pot, "scale": jnp.asarray(2.0)}
    assert leaf_dimension(tree["scale"]) is None
    assert bare_unit(tree, "scale", None) is None
    assert bare_unit(tree, "pot.m", None) == u.unit("Msun")


def test_no_unit_system_raises() -> None:
    tree = {"r": u.Q(1.0, "kpc")}
    with pytest.raises(UnitSystemNotFoundError, match=r"'r'.*units=") as exc:
        bare_unit(tree, "r", None)
    assert isinstance(exc.value, ValueError)
    assert bare_unit(tree, "r", "galactic") == u.unit("kpc")


def test_leaf_dimension_of_parameter() -> None:
    pot = gp.NFWPotential(m=1e12, r_s=10.0, units="galactic")
    assert leaf_dimension(pot.r_s) == u.dimension("length")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_to_leaf(dtype: type) -> None:
    unit = u.unit("kpc")
    param = gp.params.Constant(u.Q(jnp.asarray(1.0, dtype), "kpc"))
    new = to_leaf(jnp.asarray(2.0), param, unit)
    assert isinstance(new, gp.params.Constant)
    assert u.ustrip("kpc", new(u.Q(0.0, "Myr"))) == 2.0
    assert new.value.dtype == dtype

    q = to_leaf(jnp.asarray(3.0), u.Q(jnp.asarray(1.0, dtype), "pc"), unit)
    assert q.unit == unit
    assert q.dtype == dtype

    bare = to_leaf(jnp.asarray(4.0), jnp.asarray(1.0, dtype), None)
    assert bare == 4.0
    assert bare.dtype == dtype


def test_unit_for_unnamed_dimension() -> None:
    # Mass per time has no named physical type, so the unit is built from the
    # unit system's base units.
    m = gp.params.Linear(slope=u.Q(1e9, "Msun/Gyr"), point_value=u.Q(1e12, "Msun"))
    pot = gp.KeplerPotential(m_tot=m, units="galactic")
    assert bare_unit(pot, "m_tot.slope", None) == u.unit("Msun/Myr")
