"""`galax.df.Eddington` against galpy's `eddingtondf` and its relatives.

The halos, the tracer and galpy's units are those of
`test_spherical_jeans_vs_galpy.py`, which also says why this file skips without
galpy and where it runs. galpy's distribution functions integrate to the mass of
the tracer in its natural units. The two codes are compared at the nodes of
galax's table, so its interpolation doesn't enter.

The constant anisotropies are half-integers, given as an integer `twobeta`, for
which galpy differentiates the density. Otherwise it uses an adaptive integral
that doesn't reach the tolerance here; `tests/df/test_eddington.py` compares those
anisotropies with mpmath.
"""

import numpy as np
import pytest

import unxt as u

import galax.df as gdf
from ...df.test_reference import HALOS as GALAX_HALOS, TRACERS as GALAX_TRACERS

# This module skips without galpy
from .test_spherical_jeans_vs_galpy import AMP, HALOS, RO, VO, G, galpy_potential

galpy_df = pytest.importorskip("galpy.df")

STARS = galpy_potential.HernquistPotential(amp=2e-3 * AMP, a=2 / RO)  # 1e9 Msun
RMAX = 1e5 / RO  # galpy truncates the tracer there


@pytest.mark.parametrize("halo", ["hernquist", "nfw"])
@pytest.mark.parametrize("beta", ["isotropic", "OsipkovMerritt", "0.5", "-0.5"])
def test_distribution_function_matches_galpy(halo, beta):
    pot, kw = HALOS[halo], {"denspot": STARS, "rmax": RMAX}
    if beta == "isotropic":
        model, beta_0 = 0.0, 0.0
        f_galpy = galpy_df.eddingtondf(pot=pot, **kw).fE
    elif beta == "OsipkovMerritt":
        model, beta_0 = gdf.anisotropy.OsipkovMerritt(u.Q(2.0, "kpc")), 0.0
        osipkov = galpy_df.osipkovmerrittdf(pot=pot, ra=2 / RO, **kw)

        def f_galpy(E):
            return osipkov.fQ(-E)
    else:
        model = beta_0 = float(beta)
        f_galpy = galpy_df.constantbetadf(pot=pot, twobeta=int(2 * beta_0), **kw).fE

    stars = gdf.SphericalTracer(GALAX_TRACERS["hernquist"], beta=model)
    df = gdf.solve(
        gdf.CuddefordProblem(GALAX_HALOS[halo], stars, u.Q(0.0, "Gyr")),
        gdf.Eddington(r_min=u.Q(0.5, "kpc"), r_max=u.Q(30.0, "kpc"), n_grid=3),
    )
    # to galpy's units: speeds in VO, lengths in RO, masses in RO VO^2 / G
    speed = u.Q(1.0, df.units["speed"]).ustrip("km/s") / VO
    f_unit = G * RO**2 / VO**2 / speed**3 / (speed / RO) ** (-2 * beta_0)
    E = -np.asarray(df.psi) * speed**2
    expected = [float(np.squeeze(f_galpy(np.atleast_1d(x)))) for x in E]
    np.testing.assert_allclose(np.asarray(df.f) * f_unit, expected, rtol=1e-6)
