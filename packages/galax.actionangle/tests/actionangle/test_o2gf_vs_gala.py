"""Compare O2GF with gala's ``find_actions_o2gf`` on stored reference orbits.

The orbits and gala's outputs are in ``data/o2gf_gala_refs.npz``, made by
``data/make_o2gf_gala_refs.py`` with gala 1.12.0 (commit bebac7d72). gala is not
needed to run these tests. Each orbit was integrated by gala, so both sides
see the same samples. gala's G and galax's G in "galactic" units are the same
float64 (both come from astropy's CODATA 2022 value), so the isochrone toy
mass needs no conversion.
"""

import pathlib

import numpy as np
import pytest

import unxt as u

import galax.potential as gp
from ._helpers import angle_diff, lmj09, o2gf

DATA = np.load(pathlib.Path(__file__).parent / "data" / "o2gf_gala_refs.npz")
CASES = tuple(str(c) for c in DATA["cases"])

# The galax potential for each case. With a fixed toy it only supplies the
# units of the samples. Without one it seeds the isochrone fit. galax has no NFW with
# gala's flattened potential (a, b, c), so the NFW cases seed from the
# spherical NFW with the same m and r_s.
_NFW = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20.0, "kpc"), units="galactic")
POTS = {
    "mw2022_loop": gp.MilkyWayPotential2022(),
    "flat_nfw_loop": _NFW,
    "mn_loop": gp.MiyamotoNagaiPotential(
        m_tot=u.Q(1e11, "Msun"), a=u.Q(3.0, "kpc"), b=u.Q(0.3, "kpc"), units="galactic"
    ),
    "triaxial_nfw_xtube": _NFW,
    "log_box": lmj09(0.9, 0.8),
}

# Tolerances (rtol on actions, rtol on freqs, atol on angles) for the own-fit
# comparison. gala fits the toy with Powell and galax with Levenberg-Marquardt.
# Powell stops early in the flat valley of (m, b), and galax's toy always has
# the lower energy scatter. The O2GF results move with the toy by the
# truncation error of the generating function at this n_max. Measured
# differences (actions, freqs, angles in rad):
#   mw2022_loop          3.0e-5   6.7e-9   6.8e-6
#   flat_nfw_loop        4.7e-11  1.6e-12  1.1e-10
#   mn_loop              3.4e-4   1.5e-7   2.9e-5
#   triaxial_nfw_xtube   3.4e-2   7.8e-2   9.0e-1
#   log_box              2.9e-6   5.9e-9   6.4e-7
# Each tolerance is 1e-4 or about 3 times the measured value, whichever is
# larger. The long-axis tube is very sensitive to the toy. In gala alone,
# scaling the fitted m by 0.8 or 1.25 (and b by the square root) moves its
# actions by up to 4%, its freqs by 8% and its angles by 2.9 rad, so its
# angles are only checked to 2 rad.
OWN_FIT_TOL = {
    "mw2022_loop": (1e-4, 1e-4, 1e-4),
    "flat_nfw_loop": (1e-4, 1e-4, 1e-4),
    "mn_loop": (1.1e-3, 1e-4, 1e-4),
    "triaxial_nfw_xtube": (0.1, 0.25, 2.0),
    "log_box": (1e-4, 1e-4, 1e-4),
}


def _case(name):
    pre = f"{name}__"
    return {k.removeprefix(pre): DATA[k] for k in DATA.files if k.startswith(pre)}


def _toy(c):
    """Gala's toy, in galactic units like every potential here."""
    if "toy_m" in c:
        return gp.IsochronePotential(
            m_tot=u.Q(c["toy_m"], "Msun"), r_s=u.Q(c["toy_b"], "kpc"), units="galactic"
        )
    return gp.HarmonicOscillatorPotential(
        omega=u.Q(c["toy_omega"], "1/Myr"), units="galactic"
    )


def _scatter(toy, q, p):
    """Return gala's fit objective, the sum of (H - mean H)^2 in the toy."""
    H = 0.5 * np.sum(p**2, axis=-1) + np.asarray(toy.potential(q, 0.0))
    return np.sum((H - H.mean()) ** 2)


def _expected_axis(circ):
    """Return the axis swapped with z, by gala's rule: z, then x before y."""
    return 2 if circ[2] or not circ.any() else int(np.argmax(circ[:2]))


def test_reference_data():
    assert str(DATA["gala_version"]) == "1.12.0"
    assert set(CASES) == set(POTS)
    # One box orbit (no circulation) and one tube about the long axis x.
    np.testing.assert_array_equal(_case("log_box")["circulation"], [0, 0, 0])
    np.testing.assert_array_equal(_case("triaxial_nfw_xtube")["circulation"], [1, 0, 0])


@pytest.mark.parametrize("name", CASES)
def test_matches_gala_fixed_toy(name):
    c = _case(name)
    res = o2gf(POTS[name], c["q"], c["p"], c["t"], n_max=int(c["n_max"]), toy=_toy(c))
    np.testing.assert_array_equal(res.info.nvecs, c["nvecs"])
    assert bool(res.info.is_loop) == bool(c["circulation"].any())
    assert int(res.info.aligned_axis) == _expected_axis(c["circulation"])
    assert not bool(res.info.flagged)
    assert int(res.info.n_resonant) == 0

    np.testing.assert_allclose(res.actions, c["actions"], rtol=1e-10)
    np.testing.assert_allclose(res.freqs, c["freqs"], rtol=1e-10)
    np.testing.assert_allclose(angle_diff(res.angles, c["angles"]), 0, atol=1e-10)
    # S_n holds entries near 0, so rtol is taken relative to the largest |S_n|.
    np.testing.assert_allclose(
        res.info.sn, c["sn"], rtol=1e-10, atol=1e-10 * np.max(np.abs(c["sn"]))
    )
    # dS_n/dJ comes from the larger, worse-conditioned angle system. The
    # largest measured difference is 4.7e-10 of max |dS_n/dJ| (the long-axis
    # tube).
    np.testing.assert_allclose(
        res.info.dsn_dj, c["dsn_dj"], rtol=0, atol=2e-9 * np.max(np.abs(c["dsn_dj"]))
    )


@pytest.mark.parametrize("name", CASES)
def test_matches_gala_own_fit(name):
    c = _case(name)
    res = o2gf(POTS[name], c["q"], c["p"], c["t"], n_max=int(c["n_max"]))
    is_loop = bool(c["circulation"].any())
    assert bool(res.info.is_loop) == is_loop
    assert bool(res.info.fit_converged)
    assert not bool(res.info.flagged)

    # galax's toy fits the orbit at least as well as gala's.
    toy = res.info.toy[0] if is_loop else res.info.toy[1]
    assert _scatter(toy, c["q"], c["p"]) <= _scatter(_toy(c), c["q"], c["p"]) * (
        1 + 1e-9
    )

    # S_n is relative to the toy, so it is not compared across toys.
    rtol_j, rtol_om, atol_th = OWN_FIT_TOL[name]
    np.testing.assert_allclose(res.actions, c["actions"], rtol=rtol_j)
    np.testing.assert_allclose(res.freqs, c["freqs"], rtol=rtol_om)
    np.testing.assert_allclose(angle_diff(res.angles, c["angles"]), 0, atol=atol_th)
