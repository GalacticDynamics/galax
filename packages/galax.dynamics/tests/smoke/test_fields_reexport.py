"""`galax.dynamics` re-exports the objects `galax.integrate` owns."""

import pytest

import galax.dynamics as gd
import galax.dynamics._src.orbit as gdo
import galax.integrate as gi

NAMES = (
    "AbstractField",
    "AbstractSolver",
    "SolveState",
    "integrate_field",
    "parse_time_specification",
)

ORBIT_FIELDS = ("AbstractOrbitField", "HamiltonianField")


@pytest.mark.parametrize("name", NAMES)
def test_same_objects(name):
    assert getattr(gd, name) is getattr(gi, name)


def test_fields_module_abstract_field():
    assert gd.fields.AbstractField is gi.AbstractField


@pytest.mark.parametrize("name", ORBIT_FIELDS)
def test_orbit_fields_reexported_by_dynamics(name):
    obj = getattr(gdo, name)
    assert getattr(gd, name) is obj
    assert getattr(gd.fields, name) is obj
    assert not hasattr(gi, name)


def test_submodule_reexports():
    assert gd.orbit.AbstractSolver is gi.AbstractSolver
    assert gd.orbit.parse_time_specification is gi.parse_time_specification
    assert gd.integrate.parse_time_specification is gi.parse_time_specification
