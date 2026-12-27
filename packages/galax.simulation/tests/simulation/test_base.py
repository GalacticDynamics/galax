"""Tests of the times, results and base class of a simulation."""

import astropy.units as apyu
import equinox as eqx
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
    s = gsim.Span(u.Q(-3, "Gyr"), u.Q(-1, "Gyr"), 100.0)
    s = s.ustrip(u.unitsystem("galactic"))
    np.testing.assert_allclose(
        [s.start, s.today, s.end], [-3000.0, -1000.0, 100.0], rtol=1e-15
    )


@pytest.mark.parametrize("time", [-3, u.Q(-3, "Myr"), jnp.array(-3)])
def test_span_ustrip_gives_floating_point_arrays(time) -> None:
    """Integer times become floats, so an ODE solver can use them."""
    s = gsim.Span(time, 0, 1).ustrip(u.unitsystem("galactic"))
    for t in (s.start, s.today, s.end):
        assert isinstance(t, jax.Array)
        assert jnp.issubdtype(t.dtype, jnp.floating)


@pytest.mark.parametrize("jit", [jax.jit, eqx.filter_jit])
@pytest.mark.parametrize(
    "time",
    [float, jnp.asarray, lambda t: u.Q(t, "Myr"), lambda t: t / 1e3 * apyu.Gyr],
    ids=["float", "array", "unxt", "astropy"],
)
def test_span_is_traced_by_value(jit, time) -> None:
    """New times do not compile a jitted function again, and keep their units."""
    n = 0

    @jit
    def f(s: gsim.Span) -> jax.Array:
        nonlocal n
        n += 1
        s = s.ustrip(u.unitsystem("galactic"))
        return s.end - s.start

    np.testing.assert_allclose(f(gsim.Span(time(-2.0))), 2, rtol=1e-15)
    np.testing.assert_allclose(f(gsim.Span(time(-3.0))), 3, rtol=1e-15)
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
    assert gsim.AbstractSimulation.__abstractmethods__ == {"init", "step", "run"}
