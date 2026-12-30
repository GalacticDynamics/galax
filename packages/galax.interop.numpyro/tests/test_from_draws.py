"""`gnp.from_draws` turns posterior draws into one batched tree."""

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro.infer import Predictive

import unxt as u

import galax.coordinates as gc
import galax.interop.numpyro as gnp
import galax.orbits as go
import galax.potential as gp
from galax.interop.numpyro._paths import set_leaf
from galax.interop.numpyro._units import UnitSystemNotFoundError

T0 = u.Q(0.0, "Myr")
X = u.Q([8.0, 0.0, 0.5], "kpc")
MW = gp.MilkyWayPotential2022()
N = 5
M = jnp.linspace(4e11, 8e11, N)
R = jnp.linspace(10.0, 20.0, N)


def phi(pot: gp.AbstractPotential) -> jax.Array:
    return u.ustrip("kpc2/Myr2", pot.potential(X, T0))


def by_hand(m: float, r: float) -> gp.AbstractPotential:
    pot = set_leaf(MW, "halo.m", gp.params.Constant(u.Q(m, "Msun")))
    return set_leaf(pot, "halo.r_s", gp.params.Constant(u.Q(r, "kpc")))


def test_matches_building_each_draw() -> None:
    pots = gnp.from_draws(MW, {"mw/halo.m": M, "mw/halo.r_s": R}, name="mw")
    got = eqx.filter_vmap(phi)(pots)
    want = jnp.stack([phi(by_hand(m, r)) for m, r in zip(M, R, strict=True)])
    assert jnp.allclose(got, want, rtol=1e-12, atol=0)


def test_bare_paths_without_name() -> None:
    pots = gnp.from_draws(MW, {"halo.m": M})
    assert u.ustrip("Msun", pots["halo"].m(T0)).shape == (N,)


def test_fixed_leaves_are_broadcast() -> None:
    pots = gnp.from_draws(MW, {"halo.m": M})
    assert u.ustrip("kpc", pots["disk"].h_z(T0)).shape == (N,)


def test_unknown_key_raises() -> None:
    with pytest.raises(KeyError, match=r"halo\.mass"):
        gnp.from_draws(MW, {"halo.m": M, "halo.mass": M})


def test_other_sites_are_ignored_with_name() -> None:
    pots = gnp.from_draws(MW, {"mw/halo.m": M, "obs": jnp.zeros((N, 3))}, name="mw")
    assert u.ustrip("Msun", pots["halo"].m(T0)) == pytest.approx(M)


def test_units_error() -> None:
    with pytest.raises(UnitSystemNotFoundError, match="'r'"):
        gnp.from_draws({"r": u.Q(1.0, "kpc")}, {"r": jnp.ones(3)})


def test_predictive_round_trip() -> None:
    def model() -> None:
        gnp.sample("mw", MW, {"halo.m": dist.LogNormal(jnp.log(5e11), 0.3)})

    draws = Predictive(model, num_samples=8)(jax.random.PRNGKey(0))
    pots = gnp.from_draws(MW, draws, name="mw")
    assert u.ustrip("Msun", pots["halo"].m(T0)) == pytest.approx(draws["mw/halo.m"])


def test_batch_of_orbits() -> None:
    nfw = gp.NFWPotential(m=1e12, r_s=15.0, units="galactic")
    pots = gnp.from_draws(nfw, {"m": jnp.linspace(0.9e12, 1.1e12, 3)})
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q([10.0, 0, 0], "kpc"), p=u.Q([0.0, 150, 0], "km/s"), t=T0
    )
    ts = u.Q(jnp.linspace(0.0, 500.0, 6), "Myr")
    solver = go.OrbitSolver(adjoint=dfx.RecursiveCheckpointAdjoint())
    xs = eqx.filter_vmap(lambda p: go.compute_orbit(p, w0, ts, solver=solver).q.x)(pots)
    assert xs.shape == (3, 6)


def test_typo_in_component_name_raises() -> None:
    with pytest.raises(KeyError, match="hallo"):
        gnp.from_draws(MW, {"hallo.m": M})


def test_integer_leaf_keeps_float_draws() -> None:
    pot = gp.NFWPotential(m=1e12, r_s=10, units="galactic")
    pots = gnp.from_draws(pot, {"r_s": jnp.asarray([9.5, 10.5])})
    assert u.ustrip("kpc", pots.r_s.value) == pytest.approx([9.5, 10.5])


def test_callable_prior_draws() -> None:
    def model():
        def prior():
            m = numpyro.sample("m", dist.LogNormal(jnp.log(5e11), 0.3))
            return {"halo.m": m}

        return gnp.sample("mw", MW, prior)

    draws = Predictive(model, num_samples=N)(jax.random.PRNGKey(0))
    pots = gnp.from_draws(MW, draws, name="mw")
    assert u.ustrip("Msun", pots["halo"].m(T0)) == pytest.approx(draws["mw/halo.m"])


def test_name_with_no_path_raises() -> None:
    with pytest.raises(KeyError, match="no path"):
        gnp.from_draws(MW, {"mw/hallo.m": M}, name="mw")


def test_empty_draws_raise() -> None:
    with pytest.raises(ValueError, match="no draws"):
        gnp.from_draws(MW, {})


def test_overlapping_draws_raise() -> None:
    with pytest.raises(ValueError, match="overlap"):
        gnp.from_draws(MW, {"constants.G": M, "halo.constants.G": M})


def test_path_that_is_not_a_leaf_raises() -> None:
    with pytest.raises(KeyError, match="halo"):
        gnp.from_draws(MW, {"halo": M})


def test_quantity_leaf_with_units() -> None:
    pots = gnp.from_draws(
        {"d": u.Q(8000.0, "pc")}, {"d": jnp.full(2, 8.0)}, units="galactic"
    )
    assert pots["d"].unit == u.unit("kpc")
    assert u.ustrip("kpc", pots["d"]) == pytest.approx([8.0, 8.0])


def test_dotted_key_elsewhere_with_name() -> None:
    tree = {
        "pot": gp.NFWPotential(m=1e12, r_s=15.0, units="galactic"),
        "meta": {"v.los": jnp.asarray(1.0)},
    }
    out = gnp.from_draws(tree, {"t/pot.m": M, "t/c": M}, name="t")
    assert u.ustrip("Msun", out["pot"].m(T0)) == pytest.approx(M)


def test_float32() -> None:
    with jax.enable_x64(False):  # noqa: FBT003
        pot = gp.NFWPotential(m=1e12, r_s=10.0, units="galactic")
        out = gnp.from_draws(pot, {"m": jnp.asarray([1e12, 2e12])})
        assert out.m.value.dtype == jnp.float32


def test_name_under_an_outer_scope_names_the_keys() -> None:
    with pytest.raises(KeyError, match=r"outer/mw/halo\.m.*scope"):
        gnp.from_draws(MW, {"outer/mw/halo.m": M}, name="mw")
