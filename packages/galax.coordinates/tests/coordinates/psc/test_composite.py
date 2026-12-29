"""Tests for `galax.coordinates.CompositePhaseSpaceCoordinate`."""

import jax.numpy as jnp
import numpy as np
import pytest

import unxt as u

import galax.coordinates as gc


@pytest.mark.parametrize("n_times", [4, 2])  # with 2, as many times as orbits
def test_batch_with_a_row_of_times_per_orbit(n_times):
    """Each orbit's times are joined and sorted along its own row."""
    # Two orbits; the second's times are offset by 5. Part "a" holds the first
    # orbit's early times but the second orbit's late ones, so the two rows
    # sort in different orders. x is the time, so it shows the order.
    h = n_times // 2
    t = jnp.stack([jnp.arange(n_times) * 10.0, jnp.arange(n_times) * 10.0 + 5])
    t_a = jnp.stack([t[0, :h], t[1, h:]])
    t_b = jnp.stack([t[0, h:], t[1, :h]])

    def part(ti):
        q = jnp.stack([ti, jnp.zeros_like(ti), jnp.zeros_like(ti)], axis=-1)
        return gc.PhaseSpaceCoordinate(
            q=u.Q(q, "kpc"), p=u.Q(q, "km/s"), t=u.Q(ti, "Myr")
        )

    c = gc.CompositePhaseSpaceCoordinate(b=part(t_b), a=part(t_a))
    np.testing.assert_array_equal(u.ustrip("Myr", c.t), t)
    np.testing.assert_array_equal(u.ustrip("kpc", c.q.x), t)
    np.testing.assert_array_equal(u.ustrip("km/s", c.p.x), t)
