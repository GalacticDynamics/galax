"""Tests for `galax.potential.ScaledPotential`."""

import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp

G = "galactic"
# The mass changes too, so the base must be evaluated at the right time.
MASS = gp.params.Linear(slope=u.Q(1e9, "Msun/Gyr"), point_value=u.Q(1e10, "Msun"))
BASE = gp.TriaxialHernquistPotential(
    m_tot=MASS, r_s=u.Q(2.0, "kpc"), q1=0.6, q2=0.4, units=G
)
RAMP = gp.params.QuinticRamp(t_start=u.Q(0.0, "Gyr"), t_end=u.Q(2.0, "Gyr"))
XYZ = u.Q(np.random.default_rng(0).uniform(-8, 8, size=(5, 3)), "kpc")
T = u.Q([-1.0, 0.0, 0.5, 1.0, 3.0], "Gyr")


@pytest.mark.parametrize(
    "method", ["potential", "gradient", "density", "hessian", "laplacian"]
)
def test_scales_every_derivative_at_its_own_time(method: str) -> None:
    pot = gp.ScaledPotential(BASE, scale=RAMP)
    got, base = getattr(pot, method)(XYZ, T), getattr(BASE, method)(XYZ, T)
    s = RAMP(T).ustrip("")
    want = base.ustrip(base.unit) * s.reshape(-1, *(1,) * (base.ndim - 1))
    np.testing.assert_allclose(got.ustrip(base.unit), want, rtol=1e-15)
    assert not np.any(got[:2].ustrip(base.unit))  # nothing before it starts

    # One time for many points, and many times for one point.
    assert getattr(pot, method)(XYZ, T[2]).shape == got.shape
    assert getattr(pot, method)(XYZ[0], T).shape == got.shape


def test_base_keeps_its_own_derivatives() -> None:
    """The base's ``_gradient``, ``_hessian``, ... are what is scaled."""

    class Marked(gp.KeplerPotential):
        """A potential whose derivatives are not those of its ``_potential``."""

        def _gradient(self, xyz, t, /):
            return jnp.full(xyz.shape, 3.0)

        def _hessian(self, xyz, t, /):
            return jnp.full((*xyz.shape, 3), 5.0)

        def _laplacian(self, xyz, /, t):
            return jnp.full(xyz.shape[:-1], 7.0)

        def _density(self, xyz, t, /):
            return jnp.full(xyz.shape[:-1], 9.0)

    pot = gp.ScaledPotential(Marked(m_tot=u.Q(1e12, "Msun"), units=G), scale=0.5)
    xyz, t = XYZ.ustrip("kpc"), T.ustrip("Myr")
    assert np.all(pot._gradient(xyz, t) == 1.5)
    assert np.all(pot._hessian(xyz, t) == 2.5)
    assert np.all(pot._laplacian(xyz, t) == 3.5)
    assert np.all(pot._density(xyz, t) == 4.5)
