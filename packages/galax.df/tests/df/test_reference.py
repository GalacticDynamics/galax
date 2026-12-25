"""Drift check of `radial_velocity_dispersion` for a tracer in a halo.

`CASES` are the halo, tracer and anisotropy combinations that
`tests/integration/galpy/test_sigma_r_vs_galpy.py` compares with galpy.
`test_sigma_r_reference` diffs galax's own sigma_r for them against
`reference/test_sigma_r_reference.txt`, so a change in the output shows up on
every PR, galpy or not.

To regenerate the reference file, from the repository root (`-o
filterwarnings=` because generating skips the test, which raises a warning
the suite turns into an error):

    uv run --frozen pytest packages/galax.df/tests/df/test_reference.py \
      -p no:xdist -o filterwarnings= \
      --arraydiff-generate-path=packages/galax.df/tests/df/reference
"""

import itertools

import numpy as np
import pytest

import unxt as u

import galax.df as gdf
import galax.potential as gp

R_A = u.Q(2.0, "kpc")
HALOS = {
    "hernquist": gp.HernquistPotential(
        m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"), units="galactic"
    ),
    "nfw": gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20, "kpc"), units="galactic"),
}
TRACERS = {
    "self": None,
    "hernquist": gp.HernquistDensity(
        m_tot=u.Q(1e9, "Msun"), r_s=u.Q(2, "kpc"), units="galactic"
    ),
}
BETAS = {
    "0": 0.0,
    "-0.5": -0.5,
    "0.3": 0.3,
    "OsipkovMerritt": gdf.anisotropy.OsipkovMerritt(R_A),
    "Cuddeford": gdf.anisotropy.Cuddeford(beta_0=-0.3, r_a=R_A),
    "BaesVanHese": gdf.anisotropy.BaesVanHese(
        beta_0=-0.3, beta_inf=0.5, r_a=R_A, delta=2.0
    ),
}
CASES = list(itertools.product(HALOS, TRACERS, BETAS))
R = u.Q(np.array([0.5, 2.0, 8.0, 30.0]), "kpc")


def sigma_r(halo: str, tracer: str, beta: str) -> np.ndarray:
    """Return sigma_r in km/s at `R` for one case."""
    sigma = gdf.spherical_jeans.radial_velocity_dispersion(
        HALOS[halo], R, u.Q(0.0, "Gyr"), beta=BETAS[beta], density=TRACERS[tracer]
    )
    return np.asarray(u.ustrip("km/s", sigma))


# The text format keeps 6 significant figures (`%g`), hence rtol=1e-5.
@pytest.mark.array_compare(file_format="text", reference_dir="reference", rtol=1e-5)
def test_sigma_r_reference():
    """sigma_r (km/s) at `R`, one row per case in `CASES`."""
    return np.stack([sigma_r(*case) for case in CASES])
