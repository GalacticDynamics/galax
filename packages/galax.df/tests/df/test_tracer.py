"""`galax.df.SphericalTracer`, and how `galax.df`'s functions dispatch on it."""

import pytest
from plum import NotFoundLookupError

import galax.df as gdf
import galax.potential as gp
from galax.df._src.eddington import _invert

HALO = gp.NFWPotential(m=1e12, r_s=20.0, units="galactic")
DENSITY = gp.HernquistDensity(m_tot=5e10, r_s=3.0, units="galactic")
STARS = gdf.SphericalTracer(DENSITY, beta=0.3)
METHOD = gdf.Eddington(r_min=1e-2, r_max=1e3, n_grid=9)


def test_beta() -> None:
    """A number becomes a model, and its range is checked."""
    assert isinstance(gdf.SphericalTracer().beta, gdf.anisotropy.Constant)
    model = gdf.anisotropy.OsipkovMerritt(2.0)
    assert gdf.SphericalTracer(beta=model).beta is model
    with pytest.raises(ValueError, match="beta <= 1"):
        gdf.SphericalTracer(beta=1.5)


@pytest.mark.parametrize("wrong", [0.3, gdf.anisotropy.OsipkovMerritt(2.0)])
def test_beta_in_place_of_the_density(wrong) -> None:
    with pytest.raises(TypeError, match="density"):
        gdf.SphericalTracer(wrong)


def test_solve_is_shared() -> None:
    assert gdf.solve is gp.solve


@pytest.mark.parametrize(
    "args",
    [
        (DENSITY, STARS, 0.0, METHOD),
        (STARS, HALO, 0.0, METHOD),
        (HALO, DENSITY, 0.0, METHOD),
        (HALO, STARS, METHOD),
        (HALO, STARS, 0.0, gdf.Eddington),
    ],
    ids=["density first", "swapped", "bare density", "no time", "class"],
)
def test_solve_wrong_inputs(args) -> None:
    """The error shows the method of `solve` that was meant.

    `stars` is the name of its second parameter, and of nothing else there. The
    text around it depends on the terminal: plum colours and wraps it.
    """
    with pytest.raises(NotFoundLookupError, match="stars"):
        gdf.solve(*args)


@pytest.mark.parametrize(
    "func",
    [
        gdf.radial_velocity_dispersion,
        gdf.tangential_velocity_dispersion,
        gdf.line_of_sight_velocity_dispersion,
        gdf.aperture_velocity_dispersion,
        gdf.solve,
    ],
    ids=lambda f: f.__name__,
)
def test_new_values_do_not_recompile(func) -> None:
    last = METHOD if func is gdf.solve else 0.0

    def run(r_s: float, beta: float) -> int:
        density = gp.HernquistDensity(m_tot=5e10, r_s=r_s, units="galactic")
        args = (HALO, gdf.SphericalTracer(density, beta=beta), 0.5, last)
        func(*args)
        jitted = _invert if func is gdf.solve else func.resolve_method(args)[0]
        return jitted._cache_size()

    assert run(3.0, 0.1) == run(4.0, 0.2) > 0
