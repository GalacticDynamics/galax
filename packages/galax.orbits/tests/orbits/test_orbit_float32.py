"""An orbit from float32 initial conditions is float32, also with x64 on."""

import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.coordinates as gc
import galax.orbits as go
import galax.potential as gp

f32, f64 = jnp.float32, jnp.float64


@pytest.mark.parametrize(
    ("q_dtype", "p_dtype", "want"),
    [(f32, f32, f32), (f64, f64, f64), (f32, f64, f64)],
    ids=["float32", "float64", "mixed promotes together"],
)
def test_orbit_dtype_follows_input(q_dtype: object, p_dtype: object, want: object):
    pot = gp.HernquistPotential(
        m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"), units="galactic"
    )
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q(jnp.asarray([8.0, 0, 1], dtype=q_dtype), "kpc"),
        p=u.Q(jnp.asarray([0.0, 0.2, 0], dtype=p_dtype), "kpc/Myr"),
        t=u.Q(jnp.asarray(0.0, dtype=q_dtype), "Myr"),
    )
    orbit = go.compute_orbit(
        pot, w0, u.Q(jnp.linspace(0, 100, 5, dtype=q_dtype), "Myr")
    )
    assert orbit.q.x.dtype == want
    assert orbit.p.x.dtype == want


def test_potential_with_float64_arrays() -> None:
    """A float32 orbit also works when the potential holds float64 arrays."""
    hernquist = gp.HernquistPotential(
        m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"), units="galactic"
    )
    pot = gp.MultipoleProfilePotential.from_potential(
        hernquist,
        r_min=u.Q(1e-2, "kpc"),
        r_max=u.Q(1e4, "kpc"),
        n_r=64,
        l_max=0,
        spatial_symmetry=gp.SpatialSymmetry.SPHERICAL,
    )
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q(jnp.asarray([8.0, 0, 1], dtype=f32), "kpc"),
        p=u.Q(jnp.asarray([0.0, 0.2, 0], dtype=f32), "kpc/Myr"),
        t=u.Q(jnp.asarray(0.0, dtype=f32), "Myr"),
    )
    ts = u.Q(jnp.linspace(0, 100, 5, dtype=f32), "Myr")
    assert go.compute_orbit(pot, w0, ts).q.x.dtype == f32


def test_strong_float64_parameter() -> None:
    """The orbit field promotes the position like the API, so `Zhao` integrates."""
    pot = gp.ZhaoPotential(
        m=u.Q(1e11, "Msun"),
        r_s=u.Q(15.0, "kpc"),
        alpha=1.0,
        beta=np.float64(3.0),
        gamma=1.0,
        units="galactic",
    )
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q(jnp.asarray([8.0, 0, 1], dtype=f32), "kpc"),
        p=u.Q(jnp.asarray([0.0, 0.2, 0], dtype=f32), "kpc/Myr"),
        t=u.Q(jnp.asarray(0.0, dtype=f32), "Myr"),
    )
    ts = u.Q(jnp.linspace(0, 100, 5, dtype=f32), "Myr")
    assert go.compute_orbit(pot, w0, ts).q.x.dtype == f32


def test_half_precision_state_is_float32() -> None:
    """Half precision positions and velocities integrate in float32."""
    pot = gp.HernquistPotential(
        m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"), units="galactic"
    )
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q(jnp.asarray([8.0, 0, 1], dtype=jnp.float16), "kpc"),
        p=u.Q(jnp.asarray([0.0, 0.2, 0], dtype=jnp.float16), "kpc/Myr"),
        t=u.Q(jnp.asarray(0.0, dtype=f32), "Myr"),
    )
    ts = u.Q(jnp.linspace(0, 100, 5, dtype=f32), "Myr")
    assert go.compute_orbit(pot, w0, ts).q.x.dtype == f32
