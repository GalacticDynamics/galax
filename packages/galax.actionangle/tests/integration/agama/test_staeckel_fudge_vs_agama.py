"""`staeckel_fudge` against agama's standalone ``agama.actions(pot, xv, fd=Delta)``.

``agama.ActionFinder`` interpolates its own Delta, so only the standalone
call runs at a given one. It sends spherical and isochrone potentials to
exact finders, so the comparison uses Miyamoto-Nagai and MilkyWayPotential2022
(the three Miyamoto-Nagai disks of its MN3 fit, NFW and two Hernquist
spheres). Both codes follow the same formulas, and agama picks its
Gauss-Legendre order per orbit (10 to 40), so they differ by its quadrature.
The bounds are the measured worst cases over 40 disk points (agama 1.0),
rounded up: actions 3.7e-5 and frequencies 4.6e-6 of each column's largest
value, angles 1.1e-5 rad.

agama orders every triplet ``(r, z, phi)``; galax orders them ``(r, phi, z)``.
"""

from types import ModuleType

import numpy as np
import pytest

import unxt as u

import galax.actionangle as ga
import galax.potential as gp
from ...actionangle._helpers import angle_diff, disk_points, mw2022_parts
from ...actionangle.optional_deps import OptDeps

pytestmark = [
    pytest.mark.agama,
    pytest.mark.skipif(not OptDeps.AGAMA.installed, reason="requires agama"),
]

ACTIONS_RTOL, FREQS_RTOL, ANGLES_ATOL = 1e-4, 1e-5, 3e-5
_GALAX_ORDER = [0, 2, 1]  # agama's (r, z, phi) -> galax's (r, phi, z)
KMS = float(u.ustrip("km/s", u.Q(1.0, "kpc/Myr")))


def _agama_part(kind: str, prm: dict[str, float]) -> dict:
    if kind == "MiyamotoNagai":
        return {
            "type": kind,
            "mass": prm["m"],
            "scaleRadius": prm["a"],
            "scaleHeight": prm["b"],
        }
    if kind == "NFW":
        return {"type": kind, "mass": prm["m"], "scaleRadius": prm["r_s"]}
    return {"type": "Dehnen", "gamma": 1, "mass": prm["m"], "scaleRadius": prm["r_s"]}


def _pots(agama: ModuleType, name: str) -> tuple:
    if name == "MN":
        pot = gp.MiyamotoNagaiPotential(
            m_tot=u.Q(1e11, "Msun"),
            a=u.Q(3.0, "kpc"),
            b=u.Q(0.3, "kpc"),
            units="galactic",
        )
        return pot, agama.Potential(
            _agama_part("MiyamotoNagai", {"m": 1e11, "a": 3.0, "b": 0.3})
        )
    parts = [_agama_part(k, v) for k, v in mw2022_parts()]
    return gp.MilkyWayPotential2022(), agama.Potential(*parts)


@pytest.mark.parametrize(("name", "delta"), [("MN", 2.0), ("MW2022", 1.5)])
def test_matches_agama(agama: ModuleType, name: str, delta: float) -> None:
    pot, apot = _pots(agama, name)
    q, p = disk_points()
    res = ga.staeckel_fudge(pot, q, p, 0.0, delta)
    aJ, aT, aO = (
        a[:, _GALAX_ORDER]
        for a in agama.actions(apot, np.concat([q, p * KMS], 1), fd=delta, angles=True)
    )
    J, O = np.asarray(res.actions), np.asarray(res.freqs)
    aJ, aO = aJ / KMS, aO / KMS
    assert np.isfinite(J).all()
    assert np.isfinite(aJ).all()
    np.testing.assert_array_less(
        np.abs(J - aJ), np.broadcast_to(ACTIONS_RTOL * np.abs(aJ).max(axis=0), aJ.shape)
    )
    np.testing.assert_array_less(
        np.abs(O - aO), np.broadcast_to(FREQS_RTOL * np.abs(aO).max(axis=0), aO.shape)
    )
    np.testing.assert_array_less(
        np.abs(angle_diff(np.asarray(res.angles), aT)), ANGLES_ATOL
    )
