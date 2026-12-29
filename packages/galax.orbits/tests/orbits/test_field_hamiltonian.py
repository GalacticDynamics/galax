"""Tests for `galax.orbits.HamiltonianField`."""

import jax.numpy as jnp
import pytest

import unxt as u

import galax.orbits as go
import galax.potential as gp


@pytest.mark.parametrize("batch", [(), (3,)])
def test_call_four_vector_and_velocity(batch):
    """``field(tq, p)`` is ``field((tq, p))``: the time in ``tq`` is a length."""
    m_tot = gp.params.Linear(
        slope=u.Q(1e9, "Msun/Myr"),
        point_time=u.Q(0.0, "Myr"),
        point_value=u.Q(1e12, "Msun"),
    )
    field = go.HamiltonianField(gp.KeplerPotential(m_tot=m_tot, units="galactic"))
    x, v, t = jnp.array([8.0, 0.0, 0.0]), jnp.array([0.0, 0.2, 0.0]), u.Q(500.0, "Myr")
    ct = (t * u.Q(299_792.458, "km/s")).ustrip("kpc")
    tq = jnp.broadcast_to(jnp.concat([ct[None], x]), (*batch, 4))
    p = jnp.broadcast_to(v, (*batch, 3))

    want = field(jnp.broadcast_to(t.ustrip("Myr"), batch), x + 0 * p, p)
    tq, p = u.Q(tq, "kpc"), u.Q(p, "kpc/Myr")
    for got in (field(tq, p), field((tq, p))):
        assert jnp.allclose(got[0], want[0], rtol=1e-12)
        assert jnp.allclose(got[1], want[1], rtol=1e-10)
