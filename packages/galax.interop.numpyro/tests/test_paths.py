"""Dot paths into galax trees."""

import jax.numpy as jnp
import numpy as np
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
        check_paths(gp.MilkyWayPotential2022(), paths)


def test_disjoint_paths_pass() -> None:
    check_paths(gp.MilkyWayPotential2022(), ["halo.m", "halo.r_s", "halo.m_tot"])


def test_dotted_dict_key_cannot_be_reached() -> None:
    tree = {"a.b": 1.0, "c": 2.0}
    assert valid_paths(tree) == ["c"]
    with pytest.raises(KeyError, match=r"valid paths are \['c'\]"):
        chain(tree, "a.b")


def test_typo_with_dotted_key_elsewhere_is_a_key_error() -> None:
    tree = {"pot": gp.MilkyWayPotential2022(), "meta": {"v.los": 1.0}}
    with pytest.raises(KeyError, match="valid paths"):
        chain(tree, "pot.hallo.m")


def test_static_field_is_not_a_path() -> None:
    pot = gp.TriaxialNFWPotential(m=1e12, r_s=15.0, q1=0.9, q2=0.8, units="galactic")
    assert "integration_order" not in valid_paths(pot)
    with pytest.raises(KeyError, match="valid paths"):
        chain(pot, "integration_order")


def test_numpy_values_are_leaves() -> None:
    tree = {"s": np.asarray(1.0), "n": np.float32(2.0)}
    assert valid_paths(tree) == ["s", "n"]


@pytest.mark.parametrize(
    "paths", [["constants.G", "halo.constants.G"], ["halo.constants.G", "constants.G"]]
)
def test_constants_of_a_composite_overlap_its_components(paths: list[str]) -> None:
    with pytest.raises(ValueError, match="overlap"):
        check_paths(gp.MilkyWayPotential2022(), paths)


def test_constants_of_two_components_do_not_overlap() -> None:
    check_paths(gp.MilkyWayPotential2022(), ["halo.constants.G", "disk.constants.G"])


def test_constants_in_plain_dicts_do_not_overlap() -> None:
    # A plain dict never spreads its constants, so these are independent.
    tree = {"constants": {"G": 1.0}, "x": {"constants": {"G": 1.0}}}
    check_paths(tree, ["constants.G", "x.constants.G"])


def test_constants_reach_through_nested_and_transformed_components() -> None:
    hern = gp.HernquistPotential(m_tot=1e10, r_s=1.0, units="galactic")
    rot = gp.TransformedPotential(hern, gp.ops.ZRotation(u.Q(0.3, "rad")))
    inner = gp.CompositePotential(h=hern, r=rot)
    pot = gp.CompositePotential(
        inner=inner, nfw=gp.NFWPotential(m=1e12, r_s=15.0, units="galactic")
    )
    g = u.Q(2.0, "kpc3 / (Msun Myr2)")
    new = set_leaf(pot, "constants.G", g)
    assert new["inner"]["h"].constants["G"] == g
    assert new["inner"]["r"].base_potential.constants["G"] == g
    assert new["nfw"].constants["G"] == g


def test_constants_on_a_plain_composite_reach_components() -> None:
    hern = gp.HernquistPotential(m_tot=1e10, r_s=1.0, units="galactic")
    nfw = gp.NFWPotential(m=1e12, r_s=15.0, units="galactic")
    pot = gp.CompositePotential(a=hern, b=nfw)
    assert "constants.G" in valid_paths(pot)
    g = u.Q(2.0, "kpc3 / (Msun Myr2)")
    new = set_leaf(pot, "constants.G", g)
    assert new.constants["G"] == g
    assert new["a"].constants["G"] == g
    assert new["b"].constants["G"] == g


def test_dict_key_named_constants_does_not_spread() -> None:
    tree = {"constants": {"G": 1.0}, "x": {"constants": {"G": 1.0}}}
    new = set_leaf(tree, "constants.G", 2.0)
    assert new["x"]["constants"]["G"] == 1.0


def test_path_cannot_go_past_a_quantity() -> None:
    tree = {"d": u.Q(8000.0, "pc")}
    with pytest.raises(KeyError, match="valid paths"):
        chain(tree, "d.value")


def _rotated(pot: gp.AbstractPotential) -> gp.TransformedPotential:
    return gp.TransformedPotential(pot, gp.ops.ZRotation(u.Q(0.3, "rad")))


def _pair() -> gp.CompositePotential:
    hern = gp.HernquistPotential(m_tot=1e10, r_s=1.0, units="galactic")
    nfw = gp.NFWPotential(m=1e12, r_s=15.0, units="galactic")
    return gp.CompositePotential(a=hern, b=nfw)


def test_constants_spread_into_a_composite_behind_a_transform() -> None:
    kep = gp.KeplerPotential(m_tot=1e11, units="galactic")
    pot = gp.CompositePotential(t=_rotated(_pair()), z=kep)
    x, t = u.Q([8.0, 1.0, 0.5], "kpc"), u.Q(0.0, "Myr")
    new = set_leaf(pot, "constants.G", pot.constants["G"] * 2)
    assert new.potential(x, t) / pot.potential(x, t) == pytest.approx(2.0)


def test_constants_of_a_transformed_composite() -> None:
    pot = _rotated(_pair())
    x, t = u.Q([8.0, 1.0, 0.5], "kpc"), u.Q(0.0, "Myr")
    assert "constants.G" not in valid_paths(pot)
    g = pot.base_potential.constants["G"] * 2
    new = set_leaf(pot, "base_potential.constants.G", g)
    assert new.potential(x, t) / pot.potential(x, t) == pytest.approx(2.0)


def test_properties_are_not_paths() -> None:
    pot = _rotated(_pair())
    for path in ("base.a.m_tot", "constants.G", "xop.inverse.angle"):
        with pytest.raises(KeyError, match="valid paths"):
            chain(pot, path)
