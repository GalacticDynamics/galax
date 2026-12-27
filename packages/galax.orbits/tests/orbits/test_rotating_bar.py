"""An orbit in a potential turned by `galax.potential.ops.ZRotation`."""

import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.coordinates as gc
import galax.orbits as go
import galax.potential as gp


def test_jacobi_energy_is_conserved() -> None:
    """In a rigidly rotating potential, ``E - Omega L_z`` is an integral of motion.

    The host is a disk and a halo, both axisymmetric, plus a static bar turned
    by the operator, so the whole potential rotates rigidly. The energy itself
    is not conserved, which the test also checks so that it would notice an
    operator that does not rotate.
    """
    omega = u.Q(0.04, "rad/Myr")
    bar = gp.LongMuraliBarPotential(
        m_tot=u.Q(1e10, "Msun"),
        a=u.Q(3.5, "kpc"),
        b=u.Q(0.5, "kpc"),
        c=u.Q(0.5, "kpc"),
        alpha=u.Q(0.0, "deg"),
        units="galactic",
    )
    angle = gp.params.Linear(slope=omega, point_value=u.Q(25.0, "deg"))
    pot = gp.CompositePotential(
        disk=gp.MiyamotoNagaiPotential(
            m_tot=u.Q(6e10, "Msun"),
            a=u.Q(3, "kpc"),
            b=u.Q(0.28, "kpc"),
            units="galactic",
        ),
        halo=gp.NFWPotential(m=u.Q(5e11, "Msun"), r_s=u.Q(16, "kpc"), units="galactic"),
        bar=gp.TransformedPotential(bar, gp.ops.ZRotation(angle)),
    )
    assert pot.time_symmetry is gp.TimeSymmetry.ZROTATING

    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q([4.0, 0.5, 0.2], "kpc"),
        p=u.Q([30.0, 190.0, 10.0], "km/s"),
        t=u.Q(0.0, "Myr"),
    )
    orbit = go.compute_orbit(pot, w0, u.Q(jnp.linspace(0.0, 1_000.0, 101), "Myr"))

    usys = pot.units
    energy = gp.total_energy(pot, orbit).ustrip(usys["specific energy"])
    l_z = go.specific_angular_momentum(orbit).z.ustrip(usys["length"] * usys["speed"])
    e_j = energy - omega.ustrip("rad/Myr") * l_z

    assert np.ptp(energy) / np.abs(e_j[0]) > 1e-3  # the bar does work on the orbit
    np.testing.assert_allclose(e_j, e_j[0], rtol=1e-6)


def test_orbit_is_refused() -> None:
    """Rotating only the samples would leave the interpolant behind."""
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q([4.0, 0.5, 0.2], "kpc"),
        p=u.Q([30.0, 190.0, 10.0], "km/s"),
        t=u.Q(0.0, "Myr"),
    )
    pot = gp.KeplerPotential(m_tot=u.Q(1e11, "Msun"), units="galactic")
    orbit = go.compute_orbit(pot, w0, u.Q(jnp.linspace(0.0, 10.0, 3), "Myr"))
    with pytest.raises(NotImplementedError):
        gp.ops.ZRotation(u.Q(90.0, "deg"))(orbit)
