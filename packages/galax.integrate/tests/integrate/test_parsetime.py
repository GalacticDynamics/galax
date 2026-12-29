"""Tests for `galax.integrate.parse_time_specification`."""

import plum
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.integrate as gi


def test_t0_dt_n_steps_steps_by_dt() -> None:
    """``n_steps`` steps of ``dt`` from ``t0`` give ``n_steps + 1`` times."""
    ts = gi.parse_time_specification(t0=u.Q(10, "Myr"), dt=u.Q(500, "kyr"), n_steps=3)
    assert jnp.allclose(u.ustrip("Myr", ts), jnp.asarray([10.0, 10.5, 11.0, 11.5]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"t0": u.Q(10, "Myr"), "dt": u.Q(1, "Myr")},  # no n_steps or t1
        {"t0": u.Q(10, "Myr"), "t1": u.Q(13, "Myr")},  # no dt or n_steps
    ],
)
def test_underspecified_raises(kwargs: dict[str, u.Q]) -> None:
    """Missing arguments raise instead of defaulting to ``arange``."""
    with pytest.raises(plum.NotFoundLookupError):
        gi.parse_time_specification(**kwargs)
