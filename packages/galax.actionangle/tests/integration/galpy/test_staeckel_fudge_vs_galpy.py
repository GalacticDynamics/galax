"""`staeckel_fudge` against galpy's ``actionAngleStaeckel`` on Kuzmin-Kutuzov.

galpy's fudge holds a different coordinate fixed than Sanders's (gala, agama
and galax), so in a non-Staeckel potential the two methods differ: by
percents on Miyamoto-Nagai. Kuzmin-Kutuzov is a Staeckel potential with
Delta = sqrt(a^2 - c^2), where every fudge is exact, so there the codes
differ only by their quadratures. galpy's actions converge slowly in its
Gauss-Legendre order (5.6e-4 at the default 10, 5.0e-6 at 50), so the test
runs at 50. The bounds are the measured worst cases over 40 disk points
(galpy 1.11), rounded up: actions 5.0e-6 and frequencies 8.3e-9 of each
column's largest value, angles 1.7e-7 rad.

galpy calls pass ``use_physical=False``, since a local galpyrc can turn on
astropy output.
"""

import numpy as np
import pytest

import unxt as u

import galax.actionangle as ga
import galax.potential as gp
from ...actionangle._helpers import angle_diff, disk_points
from ...actionangle.optional_deps import OptDeps

pytestmark = [
    pytest.mark.skipif(not OptDeps.GALPY.installed, reason="requires galpy"),
    pytest.mark.filterwarnings(
        "ignore:libgalpy_actionAngleTorus C extension module not loaded"
    ),
]

RO, VO = 8.0, 220.0  # kpc, km/s: galpy's natural units
ACTIONS_RTOL, FREQS_RTOL, ANGLES_ATOL = 2e-5, 3e-8, 1e-6


def test_matches_galpy_on_kuzmin_kutuzov():
    import astropy.units as au
    from galpy.actionAngle import actionAngleStaeckel
    from galpy.potential import KuzminKutuzovStaeckelPotential

    pot = gp.KuzminKutuzovPotential(
        m_tot=u.Q(1e11, "Msun"), a=u.Q(3.0, "kpc"), c=u.Q(1.0, "kpc"), units="galactic"
    )
    delta = np.sqrt(8.0)
    gpot = KuzminKutuzovStaeckelPotential(
        amp=1e11 * au.Msun, ac=3.0, Delta=delta * au.kpc, ro=RO, vo=VO
    )
    finder = actionAngleStaeckel(
        pot=gpot, delta=delta / RO, c=True, order=50, ro=RO, vo=VO
    )

    q, p = disk_points()
    res = ga.staeckel_fudge(pot, q, p, 0.0, delta)

    kms = float(u.ustrip("km/s", u.Q(1.0, "kpc/Myr")))
    R, phi = np.hypot(q[:, 0], q[:, 1]), np.arctan2(q[:, 1], q[:, 0])
    c, s = q[:, 0] / R, q[:, 1] / R
    vR, vT = p[:, 0] * c + p[:, 1] * s, -p[:, 0] * s + p[:, 1] * c
    x = kms / VO
    jr, lz, jz, Or, Op, Oz, tr, tp, tz = finder.actionsFreqsAngles(
        R / RO, vR * x, vT * x, q[:, 2] / RO, p[:, 2] * x, phi, use_physical=False
    )
    gJ = np.stack([jr, lz, jz], axis=1) * RO * VO / kms
    gO = np.stack([Or, Op, Oz], axis=1) * VO / RO / kms

    J, O = np.asarray(res.actions), np.asarray(res.freqs)
    np.testing.assert_array_less(
        np.abs(J - gJ), np.broadcast_to(ACTIONS_RTOL * np.abs(gJ).max(axis=0), gJ.shape)
    )
    np.testing.assert_array_less(
        np.abs(O - gO), np.broadcast_to(FREQS_RTOL * np.abs(gO).max(axis=0), gO.shape)
    )
    dth = angle_diff(np.asarray(res.angles), np.stack([tr, tp, tz], axis=1))
    np.testing.assert_array_less(np.abs(dth), ANGLES_ATOL)
