"""Drift checks of `galax.df` for a tracer in a halo.

`CASES` are the halo, tracer and anisotropy combinations that
`tests/integration/galpy/test_spherical_jeans_vs_galpy.py` compares with galpy.
The tests here diff galax's own dispersions for them, and the inversion's $f_Q$
for those that `invert` takes, against the files in `reference/`, so a change in
the output shows up on every PR, galpy or not.

To regenerate the reference files, from the repository root (`-o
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


def dispersion(func: str, halo: str, tracer: str, beta: str) -> np.ndarray:
    """Return a `spherical_jeans` function in km/s at `R` for one case."""
    sigma = getattr(gdf.spherical_jeans, func)(
        HALOS[halo], R, u.Q(0.0, "Gyr"), beta=BETAS[beta], density=TRACERS[tracer]
    )
    return np.asarray(u.ustrip("km/s", sigma))


# The text format keeps 6 significant figures (`%g`), hence rtol=1e-5.
array_compare = pytest.mark.array_compare(
    file_format="text", reference_dir="reference", rtol=1e-5
)


@array_compare
def test_sigma_r_reference():
    """sigma_r (km/s) at `R`, one row per case in `CASES`."""
    return np.stack([dispersion("radial_velocity_dispersion", *c) for c in CASES])


@array_compare
def test_sigma_los_reference():
    """sigma_los (km/s) at `R`, one row per case in `CASES`."""
    func = "line_of_sight_velocity_dispersion"
    return np.stack([dispersion(func, *c) for c in CASES])


@array_compare
def test_sigma_ap_reference():
    """sigma_ap (km/s) in apertures of radius `R`, one row per case in `CASES`."""
    return np.stack([dispersion("aperture_velocity_dispersion", *c) for c in CASES])


@array_compare
def test_eddington_reference():
    """f_Q at 4 radii from 0.5 to 30 kpc, one row per case but BaesVanHese."""
    return np.stack(
        [
            np.asarray(
                gdf.eddington.invert(
                    HALOS[halo],
                    u.Q(0.0, "Gyr"),
                    density=TRACERS[tracer],
                    beta=BETAS[beta],
                    r_min=R[0],
                    r_max=R[-1],
                    n_grid=4,
                ).f
            )
            for halo, tracer, beta in CASES
            if beta != "BaesVanHese"
        ]
    )
