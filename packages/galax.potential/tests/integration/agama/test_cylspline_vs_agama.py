"""`CylindricalBasisPotential` against agama's ``CylSpline``.

agama builds a ``CylSpline`` from its own Plummer sphere off the origin and
exports its node tables. galax reads those same tables, so a disagreement
measures the two interpolation schemes on identical data: where ``Phi_0 < 0``
at every node, as here, agama splines ``log(-Phi_0)`` and ``Phi_m / Phi_0``
with quintic splines, while galax splines each harmonic as it is. Beyond the
grid both fit an exterior multipole to the boundary values; there galax is
compared with agama's closed-form Plummer.
"""

import re
from pathlib import Path

from types import ModuleType

import numpy as np
import pytest

import unxt as u

import galax.potential as gp
from ...unit.potential.optional_deps import OptDeps
from ._compare import POINTS, T0

pytestmark = [
    pytest.mark.agama,
    pytest.mark.skipif(not OptDeps.AGAMA.installed, reason="requires agama"),
]

M_MAX = 4
FAR = np.array([[150.0, 20.0, 10.0], [0.0, 0.0, -400.0], [300.0, -300.0, 200.0]])


def _read_cylspline(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Grid and tables of an exported ``CylSpline``, each ``(2 mmax + 1, R, z)``."""
    R: list[float] = []
    z: np.ndarray | None = None
    tables: dict[str, list[list[list[float]]]] = {}
    section = ""
    for line in path.read_text().splitlines():
        if line in ("#Phi", "#dPhi/dR", "#dPhi/dz"):
            section = line[1:]
            tables[section] = []
        elif re.fullmatch(r"-?\d+\t#m", line):
            tables[section].append([])
            R = []
        elif line.startswith("#R(row)"):
            z = np.array(line.split("\t")[1:], dtype=float)
        elif section and line and not line.startswith(("#", "[")):
            row = np.array(line.split("\t"), dtype=float)
            R.append(row[0])
            tables[section][-1].append(list(row[1:]))
    assert z is not None
    return np.array(R), z, {k: np.array(v) for k, v in tables.items()}


def _galax_layout(t: np.ndarray) -> np.ndarray:
    """Put agama's ``m = -mmax..mmax`` blocks in ``(R, z, 2, mmax + 1)``: cos, sin."""
    m_max = (t.shape[0] - 1) // 2
    cos = t[m_max:]
    sin = np.concat([np.zeros_like(t[:1]), t[:m_max][::-1]])
    return np.moveaxis(np.stack([cos, sin]), (0, 1), (2, 3))


@pytest.fixture(scope="module")
def pair(agama: ModuleType, tmp_path_factory) -> tuple:
    plummer = agama.Potential(
        type="Plummer", mass=1e10, scaleRadius=1.0, center=[1.5, 0.8, 0.4]
    )
    cyl = agama.Potential(
        type="CylSpline",
        potential=plummer,
        mmax=M_MAX,
        gridSizeR=40,
        gridSizez=40,
        Rmin=0.05,
        Rmax=100.0,
        zmin=0.05,
        zmax=100.0,
    )
    path = tmp_path_factory.mktemp("cylspline") / "cyl.ini"
    cyl.export(str(path))
    R, z, t = _read_cylspline(path)
    common = {
        "R_scale": u.Q(1.0, "kpc"),
        "z_scale": u.Q(1.0, "kpc"),
        "units": "galactic",
    }
    args = (u.Q(R, "kpc"), u.Q(z, "kpc"), u.Q(_galax_layout(t["Phi"]), "km2/s2"))
    values = gp.CylindricalBasisPotential.from_grid(*args, **common)
    derivs = gp.CylindricalBasisPotential.from_grid(
        *args,
        dPhi_dR=u.Q(_galax_layout(t["dPhi/dR"]), "km2/(s2 kpc)"),
        dPhi_dz=u.Q(_galax_layout(t["dPhi/dz"]), "km2/(s2 kpc)"),
        **common,
    )
    return plummer, cyl, values, derivs


def _compare(galax_pot, agama_pot, xyz: np.ndarray) -> tuple[float, float]:
    x = u.Q(xyz, "kpc")
    pot = u.ustrip("km2/s2", galax_pot.potential(x, t=T0))
    grad = u.ustrip("km2/(s2 kpc)", galax_pot.gradient(x, t=T0))
    a_pot, a_grad = agama_pot.potential(xyz), -agama_pot.force(xyz)
    return (
        float(np.max(np.abs(pot - a_pot) / np.abs(a_pot))),
        float(
            np.max(
                np.linalg.norm(grad - a_grad, axis=1) / np.linalg.norm(a_grad, axis=1)
            )
        ),
    )


@pytest.mark.parametrize("which", ["values", "derivs"])
def test_inside_the_grid(pair, which: str) -> None:
    """Same node tables, two interpolants.

    Over `POINTS` (40 x 79 nodes, m <= 4) both fits are within 2e-4 of agama
    in the potential and 1e-2 in the force. The force bound is set by agama's
    own force error at the point nearest the axis, (0.1, 0.05, 0.02) kpc,
    where galax is much closer to the exact Plummer.
    """
    _, cyl, values, derivs = pair
    pot, grad = _compare(values if which == "values" else derivs, cyl, POINTS)
    assert pot < 2e-4
    assert grad < 1e-2


NEAR_AXIS = np.array(
    [[0.0, 0.0, 0.3], [1e-3, 0.0, 0.3], [0.02, 0.0, 0.5], [0.04, 0.0, -1.0]]
)


@pytest.mark.parametrize(("which", "bound"), [("values", 1e-4), ("derivs", 1e-6)])
def test_near_the_axis(pair, which: str, bound: float) -> None:
    """Against agama's closed-form Plummer, at points on and next to the axis.

    At the four points of ``NEAR_AXIS``, one on the axis and three in the first
    R cell off it, the potential is within 1e-6, and the force within 1e-4 from
    the values and 1e-6 with the derivative tables. agama's exports write
    dPhi/dR = 0 on the axis for m = 1, where the true slope is not zero; used as
    given, that slope made the force error of order one.
    """
    plummer, _, values, derivs = pair
    pot, grad = _compare(values if which == "values" else derivs, plummer, NEAR_AXIS)
    assert pot < 1e-6
    assert grad < bound


def test_outside_the_grid(pair) -> None:
    """The exterior multipole against agama's closed-form Plummer.

    At the three points of ``FAR``, within 1e-4 in the potential and the
    force. The Plummer mass beyond the grid (r > 100 kpc) is a fraction 1.5e-4
    of the total, which no fit to the boundary can know about. agama's own
    ``CylSpline`` is further from its Plummer at these points.
    """
    plummer, _, values, _ = pair
    pot, grad = _compare(values, plummer, FAR)
    assert pot < 1e-4
    assert grad < 1e-4
