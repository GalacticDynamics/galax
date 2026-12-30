"""`galax.df.AxisymmetricTracer`, and the functions that take one."""

import jax
import jax.numpy as jnp
import pytest

import galax.df as gdf
import galax.potential as gp

DISC = gp.MiyamotoNagaiPotential(m_tot=1e11, a=3.0, b=0.3, units="galactic")


# ===================================================================
# The tracer


def test_tracer_fields() -> None:
    stars = gdf.AxisymmetricTracer(DISC, beta_z=0.2, kappa=-1.0)
    assert (stars.density, stars.beta_z, stars.kappa) == (DISC, 0.2, -1.0)
    own = gdf.AxisymmetricTracer()
    assert (own.density, own.beta_z, own.kappa) == (None, 0.0, 0.0)


def test_tracer_fields_can_be_traced() -> None:
    beta_z = jax.vmap(lambda b: gdf.AxisymmetricTracer(beta_z=b).beta_z)(jnp.ones(2))
    assert beta_z.shape == (2,)


@pytest.mark.parametrize("beta_z", [1.0, 1.5])
def test_beta_z_range(beta_z) -> None:
    with pytest.raises(ValueError, match="beta_z < 1"):
        gdf.AxisymmetricTracer(beta_z=beta_z)


def test_beta_z_in_place_of_the_density() -> None:
    with pytest.raises(TypeError, match="density"):
        gdf.AxisymmetricTracer(0.2)
