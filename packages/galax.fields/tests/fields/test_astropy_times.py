"""Astropy times give the same result as `unxt` times."""

import astropy.units as apyu
import diffrax as dfx
import equinox as eqx
import jax.numpy as jnp
import pytest
from astropy.table import Column

import diffraxtra as dfxtra
import unxt as u

import galax.fields as gf
from galax.fields.utils import keep_units, parse_saveat

UNITS = u.unitsystem("galactic")


def test_keep_units_converts_only_astropy_quantities():
    """Every other argument, also inside a container, passes through."""

    @keep_units
    @eqx.filter_jit
    def func(ts, *, options):
        return ts, options

    options = {"dt0": 1.0 * apyu.Gyr, "t": u.Q(2.0, "Gyr"), "x": jnp.ones(2), "n": None}
    ts, got = func([0.0 * apyu.Gyr, 1.0 * apyu.Gyr], options=options)

    assert [u.ustrip("Myr", t) for t in ts] == [0, 1000]
    assert u.ustrip("Myr", got["dt0"]) == 1000
    assert u.ustrip("Myr", got["t"]) == 2000
    assert isinstance(got["x"], jnp.ndarray)
    assert got["n"] is None


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"t": [0, 1] * apyu.Gyr}, [0, 1000]),
        ({"t0": 0 * apyu.Gyr, "t1": 1 * apyu.Gyr, "n_steps": 3}, [0, 500, 1000]),
        ({"t0": 0 * apyu.Gyr, "dt": 1 * apyu.Gyr, "n_steps": 2}, [0, 1000, 2000]),
        ({"t0": 0 * apyu.Gyr, "dt": 1 * apyu.Gyr, "t1": 2 * apyu.Gyr}, [0, 1000]),
        ({"t0": 0 * apyu.Gyr, "dt": [1, 2] * apyu.Gyr}, [0, 1000, 3000]),
    ],
    ids=["t", "t0-t1-n", "t0-dt-n", "t0-dt-t1", "t0-dts"],
)
def test_parse_time_specification(kwargs, expected):
    ts = gf.parse_time_specification(UNITS, **kwargs)
    assert jnp.allclose(u.ustrip("Myr", ts), jnp.asarray(expected))


def test_parse_saveat():
    saveat = parse_saveat(UNITS, [0.5, 1.0] * apyu.Gyr, dense=None)
    assert jnp.allclose(saveat.subs.ts, jnp.asarray([500.0, 1000.0]))


@pytest.mark.parametrize("unit", ["Gyr", "Myr"])
@pytest.mark.parametrize("Q", [apyu.Quantity, u.Q])
def test_solver_call(Q, unit):
    """A solver called on a field, with positional and keyword times."""
    field = gf.CustomField(lambda t, _y, _args: jnp.atleast_1d(t), units=UNITS)
    solver = dfxtra.DiffEqSolver(
        dfx.Dopri8(), stepsize_controller=dfx.ConstantStepSize(), max_steps=20
    )
    t0, t1, dt0 = (Q((x * apyu.Gyr).to_value(unit), unit) for x in (0.5, 1.0, 0.1))
    y0 = jnp.asarray([0.0])
    for soln in (
        solver(field, t0, t1, dt0, y0),
        solver(field, t0=t0, t1=t1, dt0=dt0, y0=y0),
    ):
        assert jnp.allclose(soln.ys, (1000.0**2 - 500.0**2) / 2)
        assert jnp.allclose(soln.ts, 1000.0)


def test_custom_field_parse_inputs():
    field = gf.CustomField(lambda _t, y, _args: y, units=UNITS)
    t, _ = field.parse_inputs(0.5 * apyu.Gyr, 1.0, ustrip=True)
    assert jnp.allclose(t, 500.0)


def test_table_column_is_unchanged():
    """A column of a table is an array with a unit too, but not a quantity."""
    col = Column([0.0, 0.5], unit="Gyr")
    assert keep_units(lambda x: x)(col) is col


@pytest.mark.parametrize(
    ("ts", "kwargs"),
    [
        ([0.0, 0.5, 1.0] * apyu.Gyr, {}),
        (
            u.Q([0.0, 500.0, 1000.0], "Myr"),
            {"t0": 0.0 * apyu.Gyr, "t1": 1.0 * apyu.Gyr},
        ),
    ],
    ids=["ts", "t0-t1"],
)
def test_integrate_field(ts, kwargs):
    field = gf.CustomField(lambda _t, y, _args: -0.003 * y, units=UNITS)
    y0 = jnp.asarray([1.0])
    soln = gf.integrate_field(field, y0, ts, **kwargs)
    assert jnp.allclose(soln.ts, jnp.asarray([0.0, 500.0, 1000.0]))
    assert jnp.allclose(soln.ys[:, 0], jnp.exp(-0.003 * soln.ts), atol=1e-5)
