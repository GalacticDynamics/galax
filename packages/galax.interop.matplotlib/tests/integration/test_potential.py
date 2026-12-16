"""Test the `galax.potential` package contents."""

import jax.numpy as jnp
import pytest
from matplotlib.figure import Figure

import unxt as u

import galax.potential as gp


@pytest.mark.mpl_image_compare(deterministic=True)
def test_kepler_potential_contours() -> Figure:
    """Test plotting Kepler potential contours."""
    pot = gp.KeplerPotential(
        m_tot=u.Q(1e11, "Msun"),
        units="galactic",
    )

    grid = u.Q(jnp.linspace(-7, 7, 64), "kpc")

    fig = pot.plot.potential_contours(grid=(grid, grid, 0), cmap="Blues")

    return fig


@pytest.mark.mpl_image_compare(deterministic=True)
def test_kernel_density_contours() -> Figure:
    """Test plotting kernel density contours."""
    pot = gp.KeplerPotential(
        m_tot=u.Q(1e11, "Msun"),
        units="galactic",
    )

    grid = u.Q(jnp.linspace(-7, 7, 64), "kpc")

    fig = pot.plot.density_contours(grid=(grid, grid, 0), cmap="Blues")

    return fig


def test_time_dependent_potential_needs_a_time() -> None:
    """Plotting a time-dependent potential without a time raises."""
    m = gp.params.Linear(slope=u.Q(1e9, "Msun/Gyr"), point_value=u.Q(1e11, "Msun"))
    pot = gp.KeplerPotential(m_tot=m, units="galactic")
    grid = u.Q(jnp.linspace(-7, 7, 8), "kpc")
    with pytest.raises(TypeError, match="Pass the time t"):
        pot.plot.potential_contours(grid=(grid, grid, 0))
    with pytest.raises(TypeError, match="Pass the time t"):
        pot.plot.density_contours(grid=(grid, grid, 0))
