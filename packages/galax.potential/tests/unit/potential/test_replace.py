"""Replacing parts of potentials."""

import copy
import sys

import pytest

import quaxed.numpy as jnp
import unxt as u
from dataclassish import F, get_field, replace

import galax.potential as gp

needs_copy_replace = pytest.mark.skipif(
    sys.version_info < (3, 13), reason="copy.replace is new in Python 3.13"
)

nfw = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20, "kpc"), units="galactic")
nfw2 = replace(nfw, m=u.Q(2e12, "Msun"))
disk = gp.MiyamotoNagaiPotential(
    m_tot=u.Q(1e11, "Msun"), a=u.Q(3, "kpc"), b=u.Q(0.3, "kpc"), units="galactic"
)

CASES = {
    "single": (nfw, {"m": u.Q(2e12, "Msun")}),
    "composite": (gp.CompositePotential(halo=nfw, disk=disk), {"halo": nfw2}),
    "milkyway": (gp.MilkyWayPotential(), {"halo": nfw2}),
    "tidal": (
        gp.ops.TidalExpansion(nfw, center=u.Q([8, 0, 0], "kpc"), l_max=2, l_min=0),
        {"l_max": 3},
    ),
    "translated": (
        gp.translate(nfw, translation=u.Q([1, 0, 0], "kpc")),
        {"xop": gp.ops.Translate(u.Q([2, 0, 0], "kpc"))},
    ),
}


@needs_copy_replace
@pytest.mark.parametrize(("pot", "changes"), CASES.values(), ids=CASES)
def test_copy_replace_matches_dataclassish(pot, changes):
    got, expected = copy.replace(pot, **changes), replace(pot, **changes)

    assert type(got) is type(expected)
    assert got.units == expected.units
    if isinstance(pot, gp.AbstractCompositePotential):
        assert list(got) == list(expected)

    xyz, t = u.Q([9.0, 1.0, 0.5], "kpc"), u.Q(0.0, "Myr")
    value = got.potential(xyz, t)
    assert jnp.array_equal(value, expected.potential(xyz, t))
    assert not jnp.array_equal(value, pot.potential(xyz, t))


@needs_copy_replace
@pytest.mark.parametrize(("pot", "changes"), CASES.values(), ids=CASES)
def test_copy_replace_unknown_name(pot, changes):
    with pytest.raises(Exception, match="not_a_name"):
        copy.replace(pot, not_a_name=1)


def test_subclass_keeps_its_own_replace_method():
    class Own(gp.CompositePotential):
        def __replace__(self, **changes):
            return "own"

    class Child(Own):
        pass

    assert Child(halo=nfw).__replace__(halo=nfw2) == "own"


@pytest.mark.parametrize("cls", [gp.CompositePotential, gp.MilkyWayPotential])
def test_replace_keeps_units_and_constants(cls):
    halo = replace(nfw, units="solarsystem")
    kw = {
        "halo": halo,
        "units": "solarsystem",
        "constants": {"G": u.Q(1, "m3/(kg s2)")},
    }
    pot = cls(**kw)

    # By keyword, and in both dict forms.
    for got in (
        replace(pot, halo=halo),
        replace(pot, {"halo": {"m": halo.m}}),
        replace(pot, {"halo": halo}),
    ):
        assert got.units == pot.units
        assert got.constants["G"] == pot.constants["G"]

    # On a `CompositePotential` the dict form can also set the constants.
    if cls is gp.CompositePotential:
        constants = {"G": u.Q(2, "m3/(kg s2)")}
        got = replace(pot, {"constants": F(constants)})
        assert got.constants["G"] == constants["G"]


@pytest.mark.parametrize(
    "cls",
    [
        gp.CompositePotential,
        gp.MilkyWayPotential,
        gp.MilkyWayPotential2022,
        gp.LM10Potential,
        gp.BovyMWPotential2014,
    ],
)
def test_replace_spellings_on_composites(cls):
    # With dataclassish < 0.9.3 some of these were ambiguous below Python 3.13.
    pot = cls(halo=nfw, disk=disk) if cls is gp.CompositePotential else cls()

    assert get_field(pot, "disk") is pot["disk"]

    # A new disk of the model's own type, which every model's field accepts.
    m_tot = u.Q(4e10, "Msun")
    new = replace(pot["disk"], m_tot=m_tot)

    for got in (
        pot.__replace__(disk=new),
        replace(pot, disk=new),
        replace(pot, {"disk": {"m_tot": m_tot}}),
        replace(pot, {"disk": new}),
        replace(pot, {"disk": F(new)}),
    ):
        assert type(got) is cls
        assert got["disk"].m_tot(u.Q(0, "Myr")) == m_tot


def test_replace_dict_form_rejects_unknown_names():
    pot = gp.CompositePotential(halo=nfw, disk=disk)
    with pytest.raises(ValueError, match="invalid keys"):
        replace(pot, {"hallo": nfw2})
