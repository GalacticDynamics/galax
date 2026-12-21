"""Tests for `galax.potential.params.PiecewiseConstant`."""

import jax
import jax.numpy as jnp
import pytest

import unxt as u

import galax.potential.params as gpp

EDGES = u.Q(jnp.asarray([0.0, 1.0, 3.0, 4.0]), "Gyr")
VALUES = u.Q(jnp.asarray([10.0, 20.0, 30.0]), "Msun")


def mk(edges=EDGES, values=VALUES) -> gpp.PiecewiseConstant:
    return gpp.PiecewiseConstant(edges=edges, values=values)


def f(t_gyr):
    return mk()(u.Q(t_gyr, "Gyr"), ustrip=u.unit("Msun"))


@pytest.mark.parametrize(
    ("t", "want"),
    [
        (0.5, 10.0),  # inside each bin
        (2.0, 20.0),
        (3.5, 30.0),
        (0.0, 10.0),  # a left edge belongs to the bin it starts
        (1.0, 20.0),
        (3.0, 30.0),
        (-5.0, 10.0),  # the end values hold outside the edges
        (4.0, 30.0),
        (100.0, 30.0),
    ],
)
def test_bin_values(t: float, want: float) -> None:
    assert f(t) == want


def test_returns_a_quantity_in_the_values_unit() -> None:
    out = mk()(u.Q(2.0, "Gyr"))
    assert out.unit == u.unit("Msun")
    assert u.ustrip("Msun", out) == 20.0


def test_edges_and_times_in_other_units() -> None:
    p = mk(edges=u.Q(jnp.asarray([0.0, 1e3, 3e3, 4e3]), "Myr"))
    assert u.ustrip("Msun", p(u.Q(2.0, "Gyr"))) == 20.0
    assert u.ustrip("Msun", p(u.Q(2.5e3, "Myr"))) == 20.0


def test_batch_and_jit() -> None:
    ts = jnp.asarray([-1.0, 0.5, 2.0, 3.5, 9.0])
    out = jax.jit(lambda t: mk()(u.Q(t, "Gyr"), ustrip=u.unit("Msun")))(ts)
    assert jnp.allclose(out, jnp.asarray([10.0, 10.0, 20.0, 30.0, 30.0]))
    assert jnp.allclose(jax.vmap(f)(ts), out)
    assert f(jnp.reshape(ts, (1, 5))).shape == (1, 5)


def test_grad_wrt_values_is_the_bin_indicator() -> None:
    def g(values, t_gyr):
        p = gpp.PiecewiseConstant(edges=EDGES, values=u.Q(values, "Msun"))
        return p(u.Q(t_gyr, "Gyr"), ustrip=u.unit("Msun"))

    v = jnp.asarray([10.0, 20.0, 30.0])
    assert jnp.array_equal(jax.grad(g)(v, 0.5), jnp.asarray([1.0, 0.0, 0.0]))
    assert jnp.array_equal(jax.grad(g)(v, 2.0), jnp.asarray([0.0, 1.0, 0.0]))
    # the end bins hold outside the edges, so they take the gradient too
    assert jnp.array_equal(jax.grad(g)(v, 50.0), jnp.asarray([0.0, 0.0, 1.0]))
    assert jnp.array_equal(jax.grad(g)(v, -50.0), jnp.asarray([1.0, 0.0, 0.0]))


def test_grad_wrt_edges_and_t_is_finite_and_zero() -> None:
    def g(edges, t_gyr):
        p = gpp.PiecewiseConstant(edges=u.Q(edges, "Gyr"), values=VALUES)
        return p(u.Q(t_gyr, "Gyr"), ustrip=u.unit("Msun"))

    e = jnp.asarray([0.0, 1.0, 3.0, 4.0])
    assert jnp.array_equal(jax.grad(g)(e, 2.0), jnp.zeros(4))
    assert jax.grad(g, argnums=1)(e, 2.0) == 0.0


@pytest.mark.parametrize(
    ("edges", "values"),
    [
        ([0.0, 1.0, 3.0], [10.0, 20.0, 30.0]),  # too few edges
        ([0.0, 1.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0]),  # too many edges
        ([0.0], []),  # nothing
    ],
)
def test_mismatched_lengths_are_an_error(edges: list, values: list) -> None:
    with pytest.raises(ValueError, match="one more edge than values"):
        mk(
            edges=u.Q(jnp.asarray(edges), "Gyr"),
            values=u.Q(jnp.asarray(values), "Msun"),
        )


def test_non_1d_is_an_error() -> None:
    with pytest.raises(ValueError, match="one more edge than values"):
        mk(edges=u.Q(jnp.zeros((2, 4)), "Gyr"), values=u.Q(jnp.zeros((2, 3)), "Msun"))


@pytest.mark.parametrize("edges", [[0.0, 3.0, 1.0, 4.0], [0.0, 1.0, 1.0, 4.0]])
def test_non_increasing_edges_are_an_error_when_called(edges: list) -> None:
    with pytest.raises(Exception, match="needs increasing edges"):
        mk(edges=u.Q(jnp.asarray(edges), "Gyr"))(u.Q(2.0, "Gyr"))


def test_non_increasing_edges_are_an_error_under_jit() -> None:
    def g(e1: float) -> float:
        edges = u.Q(jnp.asarray([0.0, e1, 4.0]), "Gyr")
        p = gpp.PiecewiseConstant(edges=edges, values=u.Q(jnp.asarray([1.0, 2.0]), ""))
        return p(u.Q(2.0, "Gyr"), ustrip=u.unit(""))

    assert jax.jit(g)(1.0) == 2.0
    with pytest.raises(Exception, match="needs increasing edges"):
        jax.jit(g)(5.0)


def test_nan_edges_are_an_error_when_called() -> None:
    edges = u.Q(jnp.asarray([0.0, jnp.nan, 3.0, 4.0]), "Gyr")
    with pytest.raises(Exception, match="needs increasing edges"):
        mk(edges=edges)(u.Q(2.0, "Gyr"))


@pytest.mark.parametrize("t", [2.0, jnp.asarray(2.0)])
def test_bare_time_is_an_error(t) -> None:
    """A time without a unit is not read as being in the edges' unit."""
    with pytest.raises(Exception):  # noqa: B017, PT011
        mk()(t)


def test_decreasing_unsigned_integer_edges_are_an_error() -> None:
    """The order check does not wrap around for unsigned integers."""
    edges = u.Q(jnp.asarray([3, 1, 2], dtype=jnp.uint32), "Gyr")
    values = u.Q(jnp.asarray([1.0, 2.0]), "Msun")
    with pytest.raises(Exception, match="needs increasing edges"):
        mk(edges=edges, values=values)(u.Q(1.5, "Gyr"))


def test_non_increasing_edges_are_an_error_in_a_jitted_values_gradient() -> None:
    """A jitted fit, which differentiates wrt the values, still checks the edges."""
    edges = u.Q(jnp.asarray([0.0, 3.0, 1.0, 4.0]), "Gyr")

    def g(v):
        p = mk(edges=edges, values=u.Q(v, "Msun"))
        return p(u.Q(2.0, "Gyr"), ustrip=u.unit("Msun"))

    with pytest.raises(Exception, match="needs increasing edges"):
        jax.jit(jax.grad(g))(jnp.asarray([1.0, 3.0, 2.0]))


def test_bad_edges_give_nan_when_equinox_is_set_to_nan(monkeypatch) -> None:
    """With ``EQX_ON_ERROR=nan`` the bad-edges error is a NaN, not a wrong bin."""
    monkeypatch.setattr("equinox._errors.EQX_ON_ERROR", "nan")
    jax.clear_caches()  # drop a `__call__` traced with the error mode "raise"
    try:
        edges = u.Q(jnp.asarray([0.0, 3.0, 1.0, 4.0]), "Gyr")
        out = mk(edges=edges)(u.Q(2.0, "Gyr"), ustrip=u.unit("Msun"))
        assert jnp.isnan(out)
    finally:
        jax.clear_caches()  # and do not leave a NaN-compiled `__call__` behind
