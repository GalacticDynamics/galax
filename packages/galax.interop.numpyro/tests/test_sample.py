"""`gnp.sample` puts priors on leaves of a galax tree inside a numpyro model."""

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro import handlers
from numpyro.infer import MCMC, NUTS
from numpyro.infer.util import log_density

import unxt as u

import galax.coordinates as gc
import galax.interop.numpyro as gnp
import galax.orbits as go
import galax.potential as gp
from galax.interop.numpyro._paths import set_leaf
from galax.interop.numpyro._units import UnitSystemNotFoundError

T0 = u.Q(0.0, "Myr")
MW = gp.MilkyWayPotential2022()
HALO_M = {"halo.m": dist.LogNormal(jnp.log(5e11), 0.3)}


def halo(pot: gp.AbstractPotential, name: str = "m", unit: str = "Msun") -> jax.Array:
    return u.ustrip(unit, getattr(pot["halo"], name)(T0))


def run(model, *args):
    """Return the model's result and its trace, with seed 0."""
    with handlers.trace() as tr:
        out = handlers.seed(model, rng_seed=0)(*args)
    return out, tr


def sites(tr) -> list[str]:
    return [k for k, s in tr.items() if s["type"] in ("sample", "param")]


def mw_model() -> gp.AbstractPotential:
    return gnp.sample("mw", MW, HALO_M)


def test_mapping_prior() -> None:
    pot, tr = run(mw_model)
    assert sites(tr) == ["mw/halo.m"]
    assert halo(pot) == pytest.approx(float(tr["mw/halo.m"]["value"]))


def test_callable_prior() -> None:
    def prior() -> dict[str, jax.Array]:
        cov = jnp.diag(jnp.asarray([1e22, 1.0]))
        v = numpyro.sample(
            "mr", dist.MultivariateNormal(jnp.asarray([5e11, 15.0]), cov)
        )
        return {"halo.m": v[0], "halo.r_s": v[1]}

    pot, tr = run(lambda: gnp.sample("mw", MW, prior))
    assert sites(tr) == ["mw/mr"]
    v = tr["mw/mr"]["value"]
    assert halo(pot) == pytest.approx(float(v[0]))
    assert halo(pot, "r_s", "kpc") == pytest.approx(float(v[1]))


@pytest.mark.parametrize("unit", ["kpc", "pc"])
def test_quantity_prior_is_read_in_tree_units(unit: str) -> None:
    scale = u.ustrip(unit, u.Q(1.0, "kpc"))
    prior = {"halo.r_s": dist.Normal(u.Q(15 * scale, unit), u.Q(scale, unit))}
    pot, tr = run(lambda: gnp.sample("mw", MW, prior))
    value = tr["mw/halo.r_s"]["value"]
    assert not isinstance(value, u.AbstractQuantity)
    assert halo(pot, "r_s", "kpc") == pytest.approx(float(value))
    ref, _ = run(lambda: gnp.sample("mw", MW, {"halo.r_s": dist.Normal(15.0, 1.0)}))
    assert halo(pot, "r_s", "kpc") == pytest.approx(float(halo(ref, "r_s", "kpc")))


def test_bare_prior_on_quantity_leaf() -> None:
    tree = {"pot": MW, "d": u.Q(8000.0, "pc")}
    new, tr = run(
        lambda: gnp.sample("t", tree, {"d": dist.Normal(8.0, 0.5)}, units="galactic")
    )
    assert new["d"].unit == u.unit("kpc")
    assert u.ustrip("kpc", new["d"]) == pytest.approx(float(tr["t/d"]["value"]))


def test_condition_substitute_block() -> None:
    for handler in (handlers.condition, handlers.substitute):
        pot, _ = run(handler(mw_model, {"mw/halo.m": 6e11}))
        assert halo(pot) == pytest.approx(6e11)
    _, tr = run(handlers.block(mw_model, hide=["mw/halo.m"]))
    assert sites(tr) == []


def mass_model() -> jax.Array:
    return halo(mw_model())


def test_jit_vmap_grad() -> None:
    key = jax.random.PRNGKey(0)
    assert jnp.isfinite(jax.jit(lambda k: handlers.seed(mass_model, k)())(key))
    keys = jax.random.split(key, 3)
    assert jnp.all(
        jnp.isfinite(jax.vmap(lambda k: handlers.seed(mass_model, k)())(keys))
    )
    g = jax.grad(lambda m: log_density(mass_model, (), {}, {"mw/halo.m": m})[0])(6e11)
    assert jnp.isfinite(g)


def test_batched_leaf_takes_draw_shape() -> None:
    batched = set_leaf(MW, "halo.m", gp.params.Constant(u.Q(jnp.full(4, 5e11), "Msun")))
    pot, _ = run(lambda: gnp.sample("mw", batched, HALO_M))
    assert halo(pot).shape == ()


def test_float32() -> None:
    with jax.enable_x64(False):  # noqa: FBT003
        pot = gp.NFWPotential(m=1e12, r_s=15.0, units="galactic")
        new, tr = run(
            lambda: gnp.sample("p", pot, {"m": dist.LogNormal(jnp.log(1e12), 0.2)})
        )
        assert tr["p/m"]["value"].dtype == jnp.float32
        assert new.m(T0).dtype == jnp.float32


def test_units_error_names_path() -> None:
    with pytest.raises(UnitSystemNotFoundError, match="'r'"):
        run(
            lambda: gnp.sample(
                "t", {"r": u.Q(1.0, "kpc")}, {"r": dist.Normal(1.0, 0.1)}
            )
        )


def test_overlapping_paths_raise() -> None:
    prior = {"halo": dist.Normal(0.0, 1.0), "halo.m": dist.Normal(0.0, 1.0)}
    with pytest.raises(ValueError, match="overlap"):
        run(lambda: gnp.sample("mw", MW, prior))


# An orbit inside the model, as in the spec's 2026-12-29 gradient check.
W0 = gc.PhaseSpaceCoordinate(
    q=u.Q([10.0, 0, 0], "kpc"), p=u.Q([0.0, 150, 0], "km/s"), t=T0
)
TS = u.Q(jnp.linspace(0.0, 500.0, 6), "Myr")
SOLVER = go.OrbitSolver(adjoint=dfx.RecursiveCheckpointAdjoint())
NFW = gp.NFWPotential(m=1e12, r_s=15.0, units="galactic")


def orbit_x(pot: gp.AbstractPotential) -> jax.Array:
    return u.ustrip("kpc", go.compute_orbit(pot, W0, TS, solver=SOLVER).q.x)


def orbit_model(obs: jax.Array) -> None:
    pot = gnp.sample("pot", NFW, {"m": dist.LogNormal(jnp.log(1e12), 0.2)})
    numpyro.sample("obs", dist.Normal(orbit_x(pot), 0.1), obs=obs)


OBS = orbit_x(set_leaf(NFW, "m", gp.params.Constant(u.Q(1.1e12, "Msun"))))


def test_orbit_gradient_matches_finite_difference() -> None:
    def logp(m: jax.Array) -> jax.Array:
        return log_density(orbit_model, (OBS,), {}, {"pot/m": m})[0]

    m, h = 1.05e12, 1e8
    fd = (logp(m + h) - logp(m - h)) / (2 * h)
    assert jax.grad(logp)(m) == pytest.approx(float(fd), rel=1e-6)


def bounded_orbit_model(obs: jax.Array) -> None:
    # Bounded, so warmup cannot propose a mass that runs the solver out of steps.
    pot = gnp.sample("pot", NFW, {"m": dist.Uniform(0.5e12, 2e12)})
    numpyro.sample("obs", dist.Normal(orbit_x(pot), 0.1), obs=obs)


@pytest.mark.slow
def test_nuts_on_orbit_model() -> None:
    nuts = NUTS(bounded_orbit_model)
    mcmc = MCMC(nuts, num_warmup=100, num_samples=100, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(0), OBS)
    assert jnp.all(jnp.isfinite(mcmc.get_samples()["pot/m"]))
