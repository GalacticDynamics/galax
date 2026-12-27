"""Tests of the times, results and base class of a simulation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import unxt as u

import galax.simulation as gsim


def test_span_defaults_to_ending_today() -> None:
    """`end` is `today` unless it is given."""
    s = gsim.Span(-3000.0, today=5.0)
    assert (s.start, s.today, s.end) == (-3000.0, 5.0, 5.0)


def test_span_ustrip_converts_and_keeps_bare_numbers() -> None:
    """Quantities are converted, bare numbers are already in the units."""
    s = gsim.Span(u.Q(-3, "Gyr"), end=100.0).ustrip(u.unitsystem("galactic"))
    np.testing.assert_allclose(
        [s.start, s.today, s.end], [-3000.0, 0.0, 100.0], rtol=1e-15
    )


@pytest.mark.parametrize("time", [-3, u.Q(-3, "Myr"), jnp.array(-3)])
def test_span_ustrip_gives_floating_point_arrays(time) -> None:
    """Integer times become floats, so an ODE solver can use them."""
    s = gsim.Span(time, 0, 1).ustrip(u.unitsystem("galactic"))
    for t in (s.start, s.today, s.end):
        assert isinstance(t, jax.Array)
        assert jnp.issubdtype(t.dtype, jnp.floating)


def test_span_is_traced_by_value() -> None:
    """New times do not compile a jitted function again."""
    n = 0

    @jax.jit
    def f(s: gsim.Span) -> jax.Array:
        nonlocal n
        n += 1
        return s.end - s.start

    assert f(gsim.Span(jnp.array(-2.0), jnp.array(0.0))) == 2
    assert f(gsim.Span(jnp.array(-3.0), jnp.array(0.0))) == 3
    assert n == 1


def test_result_item_access() -> None:
    """A group is looked up by name, and a wrong name lists the right ones."""
    path = gsim.Path(jnp.zeros(1), jnp.zeros((1, 3)), jnp.zeros((1, 3)))
    ok = jnp.array(True)  # noqa: FBT003
    out = gsim.Result({"gcs": path}, None, gsim.Info(ok))
    assert out["gcs"] is path
    with pytest.raises(KeyError, match="gcs"):
        out["gc"]


def test_abstract_simulation_cannot_be_built() -> None:
    """Only subclasses with all three methods can be built."""
    with pytest.raises(TypeError):
        gsim.AbstractSimulation()
