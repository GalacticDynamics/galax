"""`copy.replace` on potentials."""

import copy
import sys

import pytest

import quaxed.numpy as jnp
import unxt as u
from dataclassish import replace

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
        gp.TranslatedPotential(nfw, translation=u.Q([1, 0, 0], "kpc")),
        {"translation": u.Q([2, 0, 0], "kpc")},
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


@needs_copy_replace
def test_copy_replace_subclass_keeps_its_own_method():
    class Own(gp.CompositePotential):
        def __replace__(self, **changes):
            return "own"

    class Child(Own):
        pass

    assert copy.replace(Child(halo=nfw), halo=nfw2) == "own"


@pytest.mark.parametrize("cls", [gp.CompositePotential, gp.MilkyWayPotential])
def test_replace_keeps_units_and_constants(cls):
    halo = replace(nfw, units="solarsystem")
    kw = {
        "halo": halo,
        "units": "solarsystem",
        "constants": {"G": u.Q(1, "m3/(kg s2)")},
    }
    pot = cls(**kw)

    # By keyword, and as a dict of component updates.
    for got in (replace(pot, halo=halo), replace(pot, {"halo": {"m": halo.m}})):
        assert got.units == pot.units
        assert got.constants["G"] == pot.constants["G"]


def test_replace_dict_form_on_milkyway():
    # On Python 3.12, a `__replace__` on this class made the dispatch ambiguous.
    got = replace(gp.MilkyWayPotential(), {"halo": nfw2})

    assert got["halo"].m == nfw2.m
