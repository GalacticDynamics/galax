"""Integration tests of the gala potential I/O: gala -> galax conversion."""

import astropy.units as apyu
import numpy as np
import pytest

import coordinax as cx
import unxt as u

import galax.potential as gp
from ..unit.potential.optional_deps import OptDeps


@pytest.mark.skipif(not OptDeps.GALA.installed, reason="requires gala")
def test_offset_hernquist() -> None:
    """Test gala potential with an offset Hernquist potential."""
    # Deferred: gala is optional, and this module is collected by the CI job
    # that installs no extras.
    from gala.potential import HernquistPotential as GalaHernquistPotential
    from gala.units import galactic

    gpot = GalaHernquistPotential(m=1e12, c=5, units=galactic, origin=[1.0, 2, 3])
    gxpot = gp.io.convert_potential(gp.io.GalaxLibrary, gpot)

    assert isinstance(gxpot, gp.TransformedPotential)
    assert gxpot.xop.delta_q == cx.CartesianPos3D.from_([1.0, 2, 3], "kpc")

    assert isinstance(gxpot.base_potential, gp.HernquistPotential)
    assert set(gxpot.units.base_units) == set(galactic._core_units)


@pytest.mark.skipif(not OptDeps.GALA.installed, reason="requires gala")
@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("LongMuraliBarPotential", {"m": 1e10, "a": 4, "b": 1, "c": 0.5, "alpha": 0}),
        (
            "LeeSutoTriaxialNFWPotential",
            {"v_c": 0.2, "r_s": 20, "a": 1, "b": 0.8, "c": 0.6},
        ),
    ],
)
def test_rotated_offset_potential_matches_gala(
    name: str, kwargs: dict[str, float | int]
) -> None:
    """A gala potential with R and origin evaluates the same in galax."""
    import gala.potential as galap
    from gala.units import galactic

    # Rotation by 35 degrees about the tilted axis (1, 2, 2) / 3 (Rodrigues).
    n = np.array([1.0, 2.0, 2.0]) / 3
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    theta = np.deg2rad(35)
    R = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * K @ K
    origin = [0.5, -0.3, 0.2]
    gpot = getattr(galap, name)(**kwargs, units=galactic, R=R, origin=origin)
    gxpot = gp.io.convert_potential(gp.io.GalaxLibrary, gpot)

    xyz = np.array([[3.0, 1.0, 0.2], [-1.0, 2.0, 0.7], [0.4, -2.5, -1.1]])
    expected = gpot.energy(xyz.T * apyu.kpc).to_value("kpc2 / Myr2")
    got = gxpot.potential(u.Q(xyz, "kpc"), u.Q(0.0, "Myr")).ustrip("kpc2 / Myr2")
    assert np.allclose(got, expected, rtol=1e-6, atol=0)
