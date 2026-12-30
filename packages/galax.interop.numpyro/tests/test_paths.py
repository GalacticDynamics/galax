"""Dot paths into galax trees."""

import jax.numpy as jnp
import pytest

import unxt as u

import galax.potential as gp
from galax.interop.numpyro._paths import (
    chain,
    check_paths,
    get_leaf,
    set_leaf,
    valid_paths,
)

T0 = u.Q(0.0, "Myr")


@pytest.fixture(scope="module")
def mw() -> gp.MilkyWayPotential2022:
    return gp.MilkyWayPotential2022()


def test_chain_through_composite(mw: gp.MilkyWayPotential2022) -> None:
    objs = chain(mw, "halo.m")
    assert objs[0] is mw
    assert objs[-2] is mw["halo"]
    assert objs[-1] is mw["halo"].m


def test_chain_through_plain_composite() -> None:
    hern = gp.HernquistPotential(1e12, 10.0, units="galactic")
    pot = gp.CompositePotential(a=hern)
    assert get_leaf(pot, "a.m_tot") is hern.m_tot


def test_leaf_is_the_parameter(mw: gp.MilkyWayPotential2022) -> None:
    assert isinstance(get_leaf(mw, "halo.m"), gp.params.AbstractParameter)


def test_flattened_potential() -> None:
    hern = gp.HernquistPotential(1e12, 10.0, units="galactic")
    pot = gp.FlattenedInThePotential(hern, q_z=0.8)
    assert get_leaf(pot, "q_z") is pot.q_z
    assert get_leaf(pot, "base_potential.m_tot") is hern.m_tot
    assert "q_z" in valid_paths(pot)


def test_through_linear_part() -> None:
    lin = gp.params.Linear(slope=u.Q(-1e3, "Msun/yr"), point_value=u.Q(1e12, "Msun"))
    pot = gp.KeplerPotential(m_tot=lin, units="galactic")
    assert get_leaf(pot, "m_tot.slope") is lin.slope
    new = set_leaf(pot, "m_tot.slope", u.Q(0.0, "Msun/yr"))
    assert u.ustrip("Msun", new.m_tot(u.Q(1.0, "Gyr"))) == pytest.approx(1e12)


def test_plain_dict() -> None:
    pot = gp.KeplerPotential(m_tot=1e12, units="galactic")
    tree = {"pot": pot, "sigma": jnp.asarray(2.0)}
    assert get_leaf(tree, "pot.m_tot") is pot.m_tot
    assert get_leaf(tree, "sigma") is tree["sigma"]
    assert set_leaf(tree, "sigma", jnp.asarray(3.0))["sigma"] == 3.0
    assert sorted(valid_paths(tree)) == ["pot.constants.G", "pot.m_tot", "sigma"]


def test_set_leaf(mw: gp.MilkyWayPotential2022) -> None:
    new = set_leaf(mw, "halo.m", gp.params.Constant(u.Q(6e11, "Msun")))
    assert u.ustrip("Msun", new["halo"].m(T0)) == pytest.approx(6e11)
    assert new["disk"].m_tot(T0) == mw["disk"].m_tot(T0)


def test_constants_on_composite_reach_components(
    mw: gp.MilkyWayPotential2022,
) -> None:
    g = mw.constants["G"] * 2
    new = set_leaf(mw, "constants.G", g)
    assert new.constants["G"] == g
    for key in mw.keys():  # noqa: SIM118
        assert new[key].constants["G"] == g


def test_constants_on_one_component(mw: gp.MilkyWayPotential2022) -> None:
    g = mw.constants["G"] * 2
    new = set_leaf(mw, "halo.constants.G", g)
    assert new["halo"].constants["G"] == g
    assert new["disk"].constants["G"] == mw.constants["G"]
    assert new.constants["G"] == mw.constants["G"]


def test_unknown_path_lists_valid_paths(mw: gp.MilkyWayPotential2022) -> None:
    assert "halo.m" in valid_paths(mw)
    with pytest.raises(KeyError, match=r"halo\.m"):
        get_leaf(mw, "halo.mass")


@pytest.mark.parametrize(
    "paths", [["halo", "halo.m"], ["halo.m", "halo.m"], ["halo.m", "halo"]]
)
def test_overlapping_paths_raise(paths: list[str]) -> None:
    with pytest.raises(ValueError, match=r"'halo'.*'halo\.m'|'halo\.m'.*'halo"):
        check_paths(paths)


def test_disjoint_paths_pass() -> None:
    check_paths(["halo.m", "halo.r_s", "halo.m_tot"])


def test_dotted_dict_key_raises() -> None:
    with pytest.raises(ValueError, match=r"'a\.b'"):
        valid_paths({"a.b": 1.0})
