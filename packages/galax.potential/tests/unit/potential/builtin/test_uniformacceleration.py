"""Tests for `UniformAccelerationPotential` against its closed forms.

The module contract (class against module functions, shapes, dtypes, the
float32 note) is checked in `test_potential_modules.py`.
"""

import numpy as np

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp

A = u.Q([1e-3, -2e-3, 5e-4], "kpc/Myr2")
X = u.Q([[2.0, 0.0, 0.0], [1.0, -3.0, 4.0]], "kpc")
T = u.Q(0.0, "Gyr")


def test_closed_forms():
    """Phi = -a.x, so every point accelerates by a, and the density is zero."""
    pot = gp.UniformAccelerationPotential(a=A, units="galactic")
    a, x = A.ustrip("kpc/Myr2"), X.ustrip("kpc")

    np.testing.assert_allclose(
        pot.potential(X, T).ustrip("kpc2/Myr2"), -(x @ a), rtol=1e-15
    )
    np.testing.assert_allclose(
        pot.acceleration(X, T).ustrip("kpc/Myr2"), jnp.broadcast_to(a, x.shape)
    )
    assert not pot.hessian(X, T).ustrip("1/Myr2").any()
    assert not pot.density(X, T).ustrip("Msun/kpc3").any()
    assert pot.time_symmetry is gp.TimeSymmetry.STATIC


def test_time_dependent_acceleration():
    """`a` may be a parameter of time; the potential then is not static."""

    def ramp(t, a0):
        return a0 * u.ustrip("Gyr", t)

    pot = gp.UniformAccelerationPotential(
        a=gp.params.Custom(func=ramp, args=(A,)), units="galactic"
    )
    assert pot.time_symmetry is gp.TimeSymmetry.NONE
    got = pot.acceleration(X[0], u.Q(2.0, "Gyr")).ustrip("kpc/Myr2")
    np.testing.assert_allclose(got, 2 * A.ustrip("kpc/Myr2"), rtol=1e-15)
