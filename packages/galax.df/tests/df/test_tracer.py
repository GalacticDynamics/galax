"""`galax.df.SphericalTracer`, and how `galax.df`'s functions dispatch on it."""

import pytest
from plum import NotFoundLookupError

import galax.df as gdf
import galax.potential as gp

HALO = gp.NFWPotential(m=1e12, r_s=20.0, units="galactic")
DENSITY = gp.HernquistDensity(m_tot=5e10, r_s=3.0, units="galactic")
STARS = gdf.SphericalTracer(DENSITY, beta=0.3)
PROBLEM = gdf.CuddefordProblem(HALO, STARS, 0.0)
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
        (STARS, METHOD),
        (PROBLEM,),
        (PROBLEM, gdf.Eddington),
    ],
    ids=["tracer", "no method", "class"],
)
def test_solve_wrong_inputs(args) -> None:
    """The error shows the method of `solve` that was meant.

    `problem` is the name of its first parameter, and of nothing else there. The
    text around it depends on the terminal: plum colours and wraps it.
    """
    with pytest.raises(NotFoundLookupError, match="problem"):
        gdf.solve(*args)


@pytest.mark.parametrize(
    "func",
    [
        gdf.radial_velocity_dispersion,
        gdf.tangential_velocity_dispersion,
        gdf.projected_velocity_dispersion,
        gdf.aperture_velocity_dispersion,
    ],
    ids=lambda f: f.__name__,
)
def test_new_values_do_not_recompile(func) -> None:
    def run(m: float, r_s: float, beta: float, t: float) -> int:
        halo = gp.NFWPotential(m=m, r_s=20.0, units="galactic")
        density = gp.HernquistDensity(m_tot=5e10, r_s=r_s, units="galactic")
        stars = gdf.SphericalTracer(density, beta=beta)
        args = (halo, stars, 0.5, t)
        func(*args)
        return func.resolve_method(args)[0]._cache_size()

    assert run(1e12, 3.0, 0.1, 0.0) == run(2e12, 4.0, 0.2, 1.0) > 0
