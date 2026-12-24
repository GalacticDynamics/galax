"""`galax.df.anisotropy`: the models, `beta` and `log_jeans_factor`."""

import jax
import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.df as gdf

an = gdf.anisotropy
R = jnp.logspace(-2, 2, 17)

MODELS = [
    an.Constant(-0.5),
    an.Constant(0.7),
    an.OsipkovMerritt(1.5),
    an.Cuddeford(beta_0=-0.5, r_a=2.0),
    an.BaesVanHese(beta_0=-0.3, beta_inf=0.5, r_a=1.0, delta=0.75),
]


@pytest.mark.parametrize("model", MODELS)
def test_log_jeans_factor_derivative(model: an.AbstractAnisotropy) -> None:
    """D ln g / dr = 2 beta / r, the definition of the integrating factor."""
    dlng = jax.vmap(jax.grad(lambda r: an.log_jeans_factor(model, r)))(R)
    np.testing.assert_allclose(dlng, 2 * an.beta(model, R) / R, rtol=1e-13)


def test_special_cases() -> None:
    """The special cases: OM, Cuddeford and Constant within the larger models.

    OM is Cuddeford with beta_0 = 0, Cuddeford is BvH with beta_inf = delta = 1,
    and Constant is the large-r_a limit of Cuddeford.
    """
    pairs = [
        (an.OsipkovMerritt(1.5), an.Cuddeford(beta_0=0.0, r_a=1.5)),
        (
            an.Cuddeford(beta_0=-0.5, r_a=2.0),
            an.BaesVanHese(beta_0=-0.5, beta_inf=1.0, r_a=2.0, delta=1.0),
        ),
    ]
    for a, b in pairs:
        np.testing.assert_allclose(an.beta(a, R), an.beta(b, R), rtol=1e-14)
        np.testing.assert_allclose(
            jnp.diff(an.log_jeans_factor(a, R)),
            jnp.diff(an.log_jeans_factor(b, R)),
            rtol=1e-13,
        )
    big = an.Cuddeford(beta_0=0.3, r_a=1e10)
    np.testing.assert_allclose(an.beta(big, R), 0.3, rtol=1e-12)
    np.testing.assert_allclose(
        jnp.diff(an.log_jeans_factor(big, R)),
        jnp.diff(an.log_jeans_factor(an.Constant(0.3), R)),
        rtol=1e-10,
    )


def test_limits() -> None:
    """Each model's inner and outer anisotropy."""
    small, large = jnp.asarray(1e-6), jnp.asarray(1e6)
    bvh = an.BaesVanHese(beta_0=-0.3, beta_inf=0.5, r_a=1.0, delta=0.75)
    for model, inner, outer in [
        (an.Constant(0.2), 0.2, 0.2),
        (an.OsipkovMerritt(1.0), 0.0, 1.0),
        (an.Cuddeford(beta_0=-0.5, r_a=1.0), -0.5, 1.0),
        (bvh, -0.3, 0.5),
    ]:
        assert an.beta(model, small) == pytest.approx(inner, abs=1e-8)
        assert an.beta(model, large) == pytest.approx(outer, abs=1e-8)
    assert an.beta(bvh, jnp.asarray(1.0)) == pytest.approx(0.1, rel=1e-14)


def test_quantities() -> None:
    """Radii in any length unit, and a dimensionless beta Quantity."""
    om = an.OsipkovMerritt(u.Q(2.0, "kpc"))
    assert an.beta(om, u.Q(2000.0, "pc")) == pytest.approx(0.5, rel=1e-14)
    np.testing.assert_allclose(
        an.beta(om, u.Q(R, "kpc")), an.beta(an.OsipkovMerritt(2.0), R), rtol=1e-14
    )
    lng = an.log_jeans_factor(om, u.Q(R, "kpc"))
    assert not u.quantity.is_any_quantity(lng)
    assert an.Constant(u.Q(0.3, "")).beta == 0.3
    assert not u.quantity.is_any_quantity(an.Constant(u.Q(0.3, "")).beta)
    assert isinstance(an.Constant(0.5).beta, jax.Array)
    for model in (
        an.Cuddeford(beta_0=u.Q(-0.5, ""), r_a=1.0),
        an.BaesVanHese(u.Q(-0.3, ""), u.Q(0.5, ""), 1.0, u.Q(0.75, "")),
    ):
        leaves = jax.tree.leaves(model, is_leaf=u.quantity.is_any_quantity)
        assert not any(u.quantity.is_any_quantity(x) for x in leaves)
    got = an.beta(an.Constant(0.3), u.Q(R, "kpc"))
    assert not u.quantity.is_any_quantity(got)
    assert got.shape == R.shape
    np.testing.assert_allclose(got, 0.3)
    np.testing.assert_allclose(
        jnp.diff(an.log_jeans_factor(an.Constant(0.3), u.Q(R, "kpc"))),
        jnp.diff(an.log_jeans_factor(an.Constant(0.3), R)),
        rtol=1e-14,
    )
    with pytest.raises(ValueError, match="radii bare"):
        an.beta(om, R)  # a bare r with a Quantity r_a
    with pytest.raises(ValueError, match="radii as Quantities"):
        an.beta(an.OsipkovMerritt(2.0), u.Q(2000.0, "pc"))  # and the reverse


def test_shape() -> None:
    """Beta has the shape and precision of r for every model, Constant included."""
    r32 = R.astype(jnp.float32)
    for model in MODELS:
        assert an.beta(model, R).shape == R.shape
        assert an.log_jeans_factor(model, R).shape == R.shape
        assert an.beta(model, r32).dtype == jnp.float32
        assert an.log_jeans_factor(model, r32).dtype == jnp.float32


def test_batched_parameters_broadcast() -> None:
    """Array parameters broadcast against r the same way for every model."""
    r = jnp.ones((3, 1))
    assert an.beta(an.Constant(jnp.array([0.1, 0.2])), r).shape == (3, 2)
    assert an.beta(an.OsipkovMerritt(jnp.array([1.0, 2.0])), r).shape == (3, 2)


def test_no_overflow() -> None:
    """Large radii and a sharp transition stay finite, in float32 too."""
    r32 = jnp.asarray([1e-3, 1.0, 1e4, 1e15], dtype=jnp.float32)
    for model in [
        an.OsipkovMerritt(1.0),
        an.Cuddeford(beta_0=-0.5, r_a=1.0),
        an.BaesVanHese(beta_0=-0.3, beta_inf=0.5, r_a=1.0, delta=30.0),
    ]:
        dlng = jax.vmap(jax.grad(lambda r, m=model: an.log_jeans_factor(m, r)))
        for r in (r32, r32.astype(jnp.float64)):
            assert jnp.isfinite(an.beta(model, r)).all()
            assert jnp.isfinite(an.log_jeans_factor(model, r)).all()
            assert jnp.isfinite(dlng(r)).all()


@pytest.mark.parametrize(
    "build",
    [
        lambda: an.Constant(1.5),
        lambda: an.OsipkovMerritt(0.0),
        lambda: an.OsipkovMerritt(u.Q(-1.0, "kpc")),
        lambda: an.Cuddeford(beta_0=1.2, r_a=1.0),
        lambda: an.Cuddeford(beta_0=0.0, r_a=0.0),
        lambda: an.BaesVanHese(beta_0=1.2, beta_inf=0.0, r_a=1.0, delta=1.0),
        lambda: an.BaesVanHese(beta_0=0.0, beta_inf=1.2, r_a=1.0, delta=1.0),
        lambda: an.BaesVanHese(beta_0=0.0, beta_inf=0.0, r_a=0.0, delta=1.0),
        lambda: an.BaesVanHese(beta_0=0.0, beta_inf=0.0, r_a=1.0, delta=0.0),
    ],
)
def test_invalid_parameters(build) -> None:
    with pytest.raises(ValueError, match="needs"):
        build()


def test_boundary_and_array_parameters() -> None:
    """Beta = 1 is allowed; an array parameter must hold everywhere."""
    an.Constant(1.0)
    an.Cuddeford(beta_0=1.0, r_a=1.0)
    an.BaesVanHese(beta_0=1.0, beta_inf=1.0, r_a=1.0, delta=1.0)
    with pytest.raises(ValueError, match="needs"):
        an.OsipkovMerritt(jnp.array([1.0, -1.0]))


def test_checks_skip_traced_values() -> None:
    """Under jit and vmap the parameters are traced, so they can't be checked."""
    assert jax.jit(lambda b: an.Constant(b).beta)(1.5) == 1.5
    betas = jax.vmap(lambda ra: an.beta(an.OsipkovMerritt(ra), 1.0))(R)
    np.testing.assert_allclose(betas, 1 / (1 + R**2), rtol=1e-14)
