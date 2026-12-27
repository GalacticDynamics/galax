"""`staeckel_fudge` against gala's ``find_actions_staeckel_fudge`` (gala >= 1.13).

Both follow the same formulas (Sanders 2012, with agama's near-focus term) at
the same Delta, so they differ by their quadratures: gala picks 9 to 32
Gauss-Legendre points per orbit, galax always uses 32. Against an mpmath
quadrature galax's J_R is right to 1e-12 on the worst Miyamoto-Nagai lanes
here, where gala's is off by 5.2e-5. The bounds are the measured worst cases
over 40 disk points (gala 1.13.0), rounded up: actions 5.2e-5 and
frequencies 1.1e-6 of each column's largest value, angles 2.0e-6 rad.
"""

import numpy as np
import pytest

import unxt as u

import galax.actionangle as ga
import galax.potential as gp
from ._helpers import angle_diff, disk_points
from .optional_deps import GALA_STAECKEL

pytestmark = pytest.mark.skipif(
    not GALA_STAECKEL, reason="requires gala >= 1.13 built with GSL"
)

ACTIONS_RTOL, FREQS_RTOL, ANGLES_ATOL = 1e-4, 3e-6, 1e-5


def _pots(name):
    import astropy.units as au
    import gala.potential as galap
    from gala.units import galactic

    if name == "MN":
        return (
            gp.MiyamotoNagaiPotential(
                m_tot=u.Q(1e11, "Msun"),
                a=u.Q(3.0, "kpc"),
                b=u.Q(0.3, "kpc"),
                units="galactic",
            ),
            galap.MiyamotoNagaiPotential(
                m=1e11 * au.Msun, a=3 * au.kpc, b=0.3 * au.kpc, units=galactic
            ),
        )
    return gp.MilkyWayPotential2022(), galap.MilkyWayPotential2022()


@pytest.mark.parametrize(("name", "delta"), [("MN", 2.0), ("MW2022", 1.5)])
def test_matches_gala(name, delta):
    import astropy.units as au
    import gala.dynamics as gala_dyn
    from gala.dynamics.actionangle import find_actions_staeckel_fudge

    pot, gpot = _pots(name)
    q, p = disk_points()
    res = ga.staeckel_fudge(pot, q, p, 0.0, delta)
    w = gala_dyn.PhaseSpacePosition(pos=q.T * au.kpc, vel=p.T * au.kpc / au.Myr)
    ref = find_actions_staeckel_fudge(gpot, w, delta=delta * au.kpc)

    J, rJ = np.asarray(res.actions), ref["actions"].to_value(au.kpc**2 / au.Myr)
    O, rO = np.asarray(res.freqs), ref["freqs"].to_value(au.rad / au.Myr)
    assert np.isfinite(J).all()
    assert np.isfinite(rJ).all()
    np.testing.assert_array_less(
        np.abs(J - rJ), np.broadcast_to(ACTIONS_RTOL * np.abs(rJ).max(axis=0), rJ.shape)
    )
    np.testing.assert_array_less(
        np.abs(O - rO), np.broadcast_to(FREQS_RTOL * np.abs(rO).max(axis=0), rO.shape)
    )
    dth = angle_diff(np.asarray(res.angles), ref["angles"].to_value(au.rad))
    np.testing.assert_array_less(np.abs(dth), ANGLES_ATOL)
