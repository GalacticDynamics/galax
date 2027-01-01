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


def test_integer_leaf_gets_a_float_draw() -> None:
    # r_s=10 is stored as an integer; a draw must not be truncated to it.
    pot = gp.NFWPotential(m=1e12, r_s=10, units="galactic")
    new, _ = run(lambda: gnp.sample("p", pot, {"r_s": dist.Normal(10.0, 1.0)}))
    r_s = new.r_s(T0)
    assert jnp.issubdtype(r_s.dtype, jnp.floating)
    assert u.ustrip("kpc", r_s) != jnp.round(u.ustrip("kpc", r_s))


def test_typo_in_component_name_raises_key_error() -> None:
    with pytest.raises(KeyError, match="valid paths"):
        run(lambda: gnp.sample("mw", MW, {"hallo.m": dist.Normal(1e12, 1e11)}))


def test_quantity_prior_with_wrong_dimension_raises() -> None:
    prior = {"halo.m": dist.Normal(u.Q(15.0, "kpc"), u.Q(1.0, "kpc"))}
    with pytest.raises(ValueError, match="kpc"):
        run(lambda: gnp.sample("mw", MW, prior))


def test_callable_prior_records_each_path() -> None:
    def prior():
        m = numpyro.sample("m", dist.LogNormal(jnp.log(5e11), 0.3))
        return {"halo.m": m}

    pot, tr = run(lambda: gnp.sample("mw", MW, prior))
    assert tr["mw/halo.m"]["type"] == "deterministic"
    assert tr["mw/halo.m"]["value"] == pytest.approx(halo(pot))


def test_outer_unitful_changes_nothing() -> None:
    from unxts.interop.numpyro import unitful

    prior = {"halo.r_s": dist.Normal(u.Q(15.0, "kpc"), u.Q(1.0, "kpc"))}
    model = lambda: gnp.sample("mw", MW, prior)
    plain, _ = run(model)
    wrapped, _ = run(unitful(model, "solarsystem"))
    assert halo(wrapped, "r_s", "kpc") == halo(plain, "r_s", "kpc")


def test_angle_of_a_rotation() -> None:
    base = gp.HernquistPotential(m_tot=1e10, r_s=1.0, units="galactic")
    pot = gp.TransformedPotential(base, gp.ops.ZRotation(u.Q(0.3, "rad")))
    prior = {"xop.angle": dist.Uniform(u.Q(0.0, "deg"), u.Q(90.0, "deg"))}
    new, tr = run(lambda: gnp.sample("bar", pot, prior))
    angle = u.ustrip("rad", new.xop.angle(T0))
    assert 0 <= tr["bar/xop.angle"]["value"] <= jnp.pi / 2
    assert angle == pytest.approx(tr["bar/xop.angle"]["value"])


def test_prior_function_site_named_like_a_path_raises() -> None:
    # The site holds log10(m), not m, so it must not stand in for the path.
    pot = gp.NFWPotential(m=1e12, r_s=15.0, units="galactic")

    def prior():
        lm = numpyro.sample("m", dist.Normal(12.0, 0.1))
        return {"m": 10**lm}

    with pytest.raises(ValueError, match="'m'"):
        run(lambda: gnp.sample("p", pot, prior))


def test_prior_function_under_an_outer_scope() -> None:
    def prior():
        return {"halo.r_s": numpyro.sample("rs", dist.Normal(15.0, 1.0))}

    def model():
        with handlers.scope(prefix="outer", divider="/"):
            return gnp.sample("mw", MW, prior)

    pot, tr = run(model)
    assert tr["outer/mw/halo.r_s"]["value"] == pytest.approx(halo(pot, "r_s", "kpc"))


def test_quantity_prior_with_no_unit_system_raises() -> None:
    # Reading the draw in the stored unit (pc) would make it depend on how the
    # value happened to be written.
    tree = {"d": u.Q(8000.0, "pc")}
    prior = {"d": dist.Normal(u.Q(8.0, "kpc"), u.Q(0.5, "kpc"))}
    with pytest.raises(UnitSystemNotFoundError, match="'d'"):
        run(lambda: gnp.sample("t", tree, prior))
    new, tr = run(lambda: gnp.sample("t", tree, prior, units="galactic"))
    assert new["d"].unit == u.unit("kpc")
    assert u.ustrip("kpc", new["d"]) == pytest.approx(tr["t/d"]["value"])


def test_prior_function_site_that_is_a_path_raises() -> None:
    # A hyper-scale site named "sigma" would be read back as the tree's sigma.
    tree = {
        "pot": gp.NFWPotential(m=1e12, r_s=15.0, units="galactic"),
        "sigma": jnp.asarray(0.1),
    }

    def prior():
        sigma = numpyro.sample("sigma", dist.HalfNormal(1e11))
        return {"pot.m": numpyro.sample("m", dist.Normal(1e12, sigma))}

    with pytest.raises(ValueError, match="'sigma'"):
        run(lambda: gnp.sample("t", tree, prior))


def test_substitute_on_a_prior_function_path() -> None:
    def prior():
        return {"halo.r_s": numpyro.sample("rs", dist.Normal(15.0, 1.0))}

    model = handlers.substitute(
        lambda: gnp.sample("mw", MW, prior), {"mw/halo.r_s": 11.0}
    )
    pot, tr = run(model)
    assert halo(pot, "r_s", "kpc") == pytest.approx(11.0)
    assert tr["mw/halo.r_s"]["value"] == pytest.approx(11.0)


@pytest.mark.parametrize("path", ["halo", "halo.potential"])
def test_path_that_is_not_a_leaf_raises(path: str) -> None:
    with pytest.raises(KeyError, match="valid paths"):
        run(lambda: gnp.sample("mw", MW, {path: dist.Normal(1.0, 0.1)}))


def test_prior_function_quantity_on_a_bare_leaf_raises() -> None:
    tree = {"s": jnp.asarray(1.0)}
    with pytest.raises(TypeError, match="bare number"):
        run(lambda: gnp.sample("t", tree, lambda: {"s": u.Q(2.0, "kpc")}))


def test_prior_function_with_dotted_key_elsewhere_in_the_tree() -> None:
    tree = {
        "pot": gp.NFWPotential(m=1e12, r_s=15.0, units="galactic"),
        "meta": {"v.los": jnp.asarray(1.0)},
    }

    def prior():
        return {"pot.m": numpyro.sample("m", dist.Normal(1e12, 1e11))}

    new, _ = run(lambda: gnp.sample("t", tree, prior))
    assert new["meta"]["v.los"] == 1.0


def test_prior_function_overlapping_paths_raise() -> None:
    def prior():
        m = numpyro.sample("m", dist.Normal(1e12, 1e11))
        return {"halo": MW["halo"], "halo.m": m}

    with pytest.raises(ValueError, match="overlap"):
        run(lambda: gnp.sample("mw", MW, prior))


def test_prior_function_with_quantity_sites_under_unitful() -> None:
    from unxts.interop.numpyro import unitful

    def prior():
        rs = numpyro.sample("rs", dist.Normal(u.Q(15.0, "kpc"), u.Q(1.0, "kpc")))
        return {"halo.r_s": rs}

    def model():
        return gnp.sample("mw", MW, unitful(prior, "galactic"))

    logp, _ = log_density(model, (), {}, {"mw/rs": 14.0})
    assert logp == pytest.approx(dist.Normal(15.0, 1.0).log_prob(14.0))


def test_prior_function_must_return_a_mapping() -> None:
    def prior():
        m = numpyro.sample("m", dist.Normal(1e12, 1e11))
        return [("halo.m", m), ("halo.m", 2 * m)]

    with pytest.raises(TypeError, match="mapping"):
        run(lambda: gnp.sample("mw", MW, prior))


def test_under_a_plate() -> None:
    def model():
        with numpyro.plate("n", 3):
            return gnp.sample("mw", MW, {"halo.r_s": dist.Normal(15.0, 1.0)})

    pot, tr = run(model)
    assert tr["mw/halo.r_s"]["value"].shape == (3,)
    assert halo(pot, "r_s", "kpc").shape == (3,)


def test_under_reparam() -> None:
    from numpyro.infer.reparam import LocScaleReparam

    def model():
        return gnp.sample("mw", MW, {"halo.r_s": dist.Normal(15.0, 1.0)})

    reparam = handlers.reparam(model, config={"mw/halo.r_s": LocScaleReparam(0)})
    pot, tr = run(reparam)
    assert tr["mw/halo.r_s"]["type"] == "deterministic"
    assert halo(pot, "r_s", "kpc") == pytest.approx(tr["mw/halo.r_s"]["value"])


def test_prior_function_deterministic_site_that_is_a_path_raises() -> None:
    tree = {
        "pot": gp.NFWPotential(m=1e12, r_s=15.0, units="galactic"),
        "sigma": jnp.asarray(0.1),
    }

    def prior():
        s = numpyro.sample("s", dist.HalfNormal(1.0))
        numpyro.deterministic("sigma", s * 1e11)
        return {"pot.m": numpyro.sample("m", dist.Normal(1e12, 1e11))}

    with pytest.raises(ValueError, match="'sigma'"):
        run(lambda: gnp.sample("t", tree, prior))


def test_quantity_prior_on_a_bare_leaf_raises() -> None:
    prior = {"s": dist.Normal(u.Q(1.0, "kpc"), u.Q(1.0, "kpc"))}
    with pytest.raises(TypeError, match="bare number"):
        run(lambda: gnp.sample("t", {"s": jnp.asarray(1.0)}, prior))


def test_prior_function_quantity_for_an_unnamed_dimension() -> None:
    def prior():
        s = numpyro.sample("s", dist.Uniform(0.5, 2.0))
        return {"constants.G": s * MW.constants["G"]}

    pot, tr = run(
        handlers.substitute(lambda: gnp.sample("mw", MW, prior), {"mw/s": 2.0})
    )
    assert pot.constants["G"].value == pytest.approx(2 * MW.constants["G"].value)


def test_path_past_a_bare_leaf_raises() -> None:
    with pytest.raises(KeyError, match="valid paths"):
        run(
            lambda: gnp.sample(
                "t", {"sigma": jnp.asarray(0.1)}, {"sigma.real": dist.Normal(0.0, 1.0)}
            )
        )
