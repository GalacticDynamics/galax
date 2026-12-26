"""sigma_r and sigma_los against galpy's `jeans.sigmar` and `jeans.sigmalos`.

galpy integrates the spherical Jeans equation with `scipy.integrate.quad`,
whose actual error here is far below its default requested tolerance. galax
matches the Hernquist and Plummer closed forms in `tests/df/test_spherical_jeans.py`
to 1e-10 over a range of r/r_s that includes the radii in `R`.

The sigma_r cases are `CASES` in `tests/df/test_reference.py`. galpy's
`sigmalos` nests its adaptive integrals and takes seconds per radius, so
sigma_los is compared for a few of them. galpy builds the same halos from its
own classes, in natural units with galax's G, and gets the tracer density and
each beta(r) written out here in plain Python, so neither depends on galax's
code.

galpy calls pass `quantity=False`, since a local galpyrc can turn on astropy
output. galpy is not a test dependency of galax.df: this file skips without it
and runs in CI's "Check Interoperability" job, which installs galpy through the
`all` extra.
"""

import numpy as np
import pytest

from ...df.test_reference import CASES, HALOS as GALAX_HALOS, R, dispersion

# `importorskip` imports with warnings ignored. galpy warns on import that its
# torus C extension is missing, which the suite's `filterwarnings = error`
# would turn into an error under a plain import.
galpy_potential = pytest.importorskip("galpy.potential")
galpy_jeans = pytest.importorskip("galpy.df.jeans")

RTOL = 1e-9
"""Bound on the relative difference from galpy."""

RO, VO = 8.0, 220.0  # kpc, km/s: galpy's natural units
G = float(GALAX_HALOS["nfw"].constants["G"].ustrip("kpc km2 / (s2 Msun)"))
AMP = G * 1e12 / (RO * VO**2)  # galpy's amplitude for 1e12 Msun

HALOS = {  # galpy's Hernquist amp is twice the total mass
    "hernquist": galpy_potential.HernquistPotential(amp=2 * AMP, a=10 / RO),
    "nfw": galpy_potential.NFWPotential(amp=AMP, a=20 / RO),
}
TRACERS = {
    "self": None,
    # The amplitude cancels in sigma_r. 1e6 keeps the Jeans integral far out well
    # above scipy's absolute tolerance, which would otherwise limit galpy.
    "hernquist": lambda x, a=2.0 / RO: 1e6 / ((x / a) * (1 + x / a) ** 3),
}


def _baes_van_hese(beta_0: float, beta_inf: float, delta: float):
    r_a = 2.0 / RO

    def beta(x: float) -> float:
        y = (x / r_a) ** (2 * delta)
        return (beta_0 + beta_inf * y) / (1 + y)

    return beta


BETAS = {
    "0": 0.0,
    "-0.5": -0.5,
    "0.3": 0.3,
    "OsipkovMerritt": _baes_van_hese(0.0, 1.0, 1.0),
    "Cuddeford": _baes_van_hese(-0.3, 1.0, 1.0),
    "BaesVanHese": _baes_van_hese(-0.3, 0.5, 2.0),
}


@pytest.mark.parametrize(("halo", "tracer", "beta"), CASES)
def test_sigma_r_matches_galpy(halo, tracer, beta):
    expected = VO * np.array(
        [
            galpy_jeans.sigmar(
                HALOS[halo],
                r / RO,
                dens=TRACERS[tracer],
                beta=BETAS[beta],
                quantity=False,
            )
            for r in np.asarray(R.ustrip("kpc"))
        ]
    )
    got = dispersion("radial_velocity_dispersion", halo, tracer, beta)
    np.testing.assert_allclose(got, expected, rtol=RTOL)


@pytest.mark.parametrize(
    ("halo", "tracer", "beta"),
    [
        ("nfw", "hernquist", "0.3"),
        ("hernquist", "hernquist", "-0.5"),
        ("nfw", "hernquist", "OsipkovMerritt"),
    ],
)
def test_sigma_los_matches_galpy(halo, tracer, beta):
    idx = [1, 2]  # 2 and 8 kpc
    expected = VO * np.array(
        [
            galpy_jeans.sigmalos(
                HALOS[halo],
                r / RO,
                dens=TRACERS[tracer],
                beta=BETAS[beta],
                quantity=False,
            )
            for r in np.asarray(R.ustrip("kpc"))[idx]
        ]
    )
    got = dispersion("line_of_sight_velocity_dispersion", halo, tracer, beta)[idx]
    np.testing.assert_allclose(got, expected, rtol=RTOL)
