"""Tests for `galax.streams.cluster.MassSolver`."""

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import unxt as u

import galax.coordinates as gc
import galax.orbits as go
import galax.potential as gp
import galax.streams.cluster as gsc


@pytest.mark.parametrize("dt0", [u.Q(0.1, "Myr"), 1e5], ids=["quantity", "float"])
def test_solve_reads_inputs_in_field_units(dt0):
    """A field in other units than the solver's gives the same mass history.

    The solver is in galactic units (Myr) and the field in solarsystem units
    (yr). A float ``dt0`` is in the field's time unit, so ``1e5`` is 0.1 Myr.
    """
    solver = gsc.MassSolver(
        dfx.Euler(), stepsize_controller=dfx.ConstantStepSize(), event=None
    )
    t0, t1, M0 = u.Q(0.0, "Myr"), u.Q(1.0, "Myr"), u.Q(1e4, "Msun")

    # The same rate, 0.1 / Myr, written in each unit system.
    field = gsc.CustomMassRateField(lambda _t, M, _args: -1e-7 * M, units="solarsystem")
    ref_field = gsc.CustomMassRateField(lambda _t, M, _args: -0.1 * M, units="galactic")

    soln = solver.solve(field, M0, t0, t1, dt0=dt0)
    ref = solver.solve(ref_field, M0, t0, t1, dt0=u.Q(0.1, "Myr"))

    assert int(soln.stats["num_steps"]) == 10
    assert jnp.allclose(soln.ys, ref.ys)
    assert jnp.allclose(ref.ys, 1e4 * 0.99**10)


def test_init_run_read_inputs_in_field_units():
    """`init` and `run` also read times and mass in the field's units."""
    solver = gsc.MassSolver(
        dfx.Euler(), stepsize_controller=dfx.ConstantStepSize(), event=None
    )
    field = gsc.CustomMassRateField(lambda _t, M, _args: -1e-7 * M, units="solarsystem")

    state = solver.init(field, u.Q(1e4, "Msun"), u.Q(0.0, "Myr"), {})
    state = solver.run(field, state, u.Q(1.0, "Myr"), {}, dt0=u.Q(0.1, "Myr"))

    assert jnp.allclose(state.t, 1e6)  # yr
    assert jnp.allclose(state.y, 1e4 * 0.99**10)


def test_step_reads_t1_in_field_units():
    """`step` reads ``t1`` in the field's units."""
    solver = gsc.MassSolver(
        dfx.Euler(), stepsize_controller=dfx.ConstantStepSize(), event=None
    )
    field = gsc.CustomMassRateField(lambda _t, M, _args: -1e-7 * M, units="solarsystem")

    state = solver.init(field, u.Q(1e4, "Msun"), u.Q(0.0, "Myr"), {})
    state = solver.step(field, state, u.Q(0.1, "Myr"), {})

    assert jnp.allclose(state.t, 1e5)  # yr
    assert jnp.allclose(state.y, 1e4 * 0.99)


def test_run_supplies_units_to_the_default_event():
    """`run` gives the default `MassBelowThreshold` event the field's units."""
    solver = gsc.MassSolver(dfx.Euler(), stepsize_controller=dfx.ConstantStepSize())
    field = gsc.CustomMassRateField(lambda _t, M, _args: -1e-7 * M, units="solarsystem")

    state = solver.init(field, u.Q(1e4, "Msun"), u.Q(0.0, "Myr"), {})
    state = solver.run(field, state, u.Q(1.0, "Myr"), {}, dt0=u.Q(0.1, "Myr"))

    assert jnp.allclose(state.y, 1e4 * 0.99**10)


def test_solve_event_reads_mass_in_field_units():
    """The event compares the mass in the field's units, whatever ``args`` says.

    The threshold is 9500 Msun. With ``args["units"]`` in kg the event would read
    the mass (in Msun) as kg and stop at once.
    """
    event = dfx.Event(gsc.MassBelowThreshold(u.Q(9500.0, "Msun")))
    solver = gsc.MassSolver(
        dfx.Euler(), stepsize_controller=dfx.ConstantStepSize(), event=event
    )
    field = gsc.CustomMassRateField(lambda _t, M, _args: -0.1 * M, units="galactic")
    args = {"units": u.unitsystems.si}

    soln = solver.solve(
        field,
        u.Q(1e4, "Msun"),
        u.Q(0.0, "Myr"),
        u.Q(1.0, "Myr"),
        dt0=u.Q(0.1, "Myr"),
        args=args,
    )

    # Stops on the step the mass drops below 9500 Msun: 1e4 * 0.99**6 < 9500.
    assert jnp.allclose(soln.ts, 0.6)
    assert args == {"units": u.unitsystems.si}  # the caller's dict is untouched


def test_baumgardt_reads_inputs_in_its_own_units():
    """`Baumgardt1998MassLossRate` uses its own units, not the potential's."""
    pot = gp.MilkyWayPotential2022()  # galactic units
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q([8, 0, 0], "kpc"), p=u.Q([0, 180, 0], "km/s"), t=u.Q(0, "Gyr")
    )
    orbit = go.integrate.evaluate_orbit(pot, w0, u.Q([0, 1], "Gyr"), dense=True)
    params = {
        "orbit": orbit,
        "potential": pot,
        "m_avg": u.Q(3, "Msun"),
        "xi0": 0.001,
        "alpha": 14.9,
        "r_hm": u.Q(1, "pc"),
    }

    gal = gsc.Baumgardt1998MassLossRate(units="galactic")  # Msun, Myr
    ss = gsc.Baumgardt1998MassLossRate(units="solarsystem")  # Msun, yr

    # The same instant, 500 Myr, in each field's time unit. The rate is per yr.
    assert jnp.allclose(ss(5e8, 1e4, params), gal(500.0, 1e4, params) / 1e6)


def test_run_and_solve_accept_args_none():
    """``args=None`` still works now that the solver adds the units to it."""
    solver = gsc.MassSolver(
        dfx.Euler(), stepsize_controller=dfx.ConstantStepSize(), event=None
    )
    field = gsc.CustomMassRateField(lambda _t, M, _args: -0.1 * M, units="galactic")
    M0, t0, t1 = u.Q(1e4, "Msun"), u.Q(0.0, "Myr"), u.Q(1.0, "Myr")

    state = solver.init(field, M0, t0, None)
    state = solver.run(field, state, t1, None, dt0=u.Q(0.1, "Myr"))
    soln = solver.solve(field, M0, t0, t1, dt0=u.Q(0.1, "Myr"), args=None)

    assert jnp.allclose(state.y, 1e4 * 0.99**10)
    assert jnp.allclose(soln.ys, 1e4 * 0.99**10)


def test_default_event_finds_the_root_for_a_field_in_kg():
    """The default event stops a field in kg where it stops one in Msun.

    The cluster loses 20 Msun / Myr from 1e4 Msun, so it is empty at 500 Myr.
    In kg the mass is ~1e34, which the root finder's absolute tolerance on the
    event value could not reach.
    """
    solver = gsc.MassSolver()
    rate = u.Q(-20.0, "Msun/Myr").ustrip("kg/Myr")
    field = gsc.CustomMassRateField(
        lambda _t, _M, _args: rate, units=u.unitsystem("kpc", "Myr", "kg", "rad")
    )

    soln = solver.solve(field, u.Q(1e4, "Msun"), u.Q(0.0, "Myr"), u.Q(1e3, "Myr"))

    assert jnp.allclose(soln.ts, 500.0)


def test_run_passes_non_dict_args_through():
    """A field (and custom event) may take non-dict ``args``, e.g. a tuple."""
    solver = gsc.MassSolver(
        dfx.Euler(), stepsize_controller=dfx.ConstantStepSize(), event=None
    )
    field = gsc.CustomMassRateField(lambda _t, M, args: -args[0] * M, units="galactic")
    M0, t0, t1 = u.Q(1e4, "Msun"), u.Q(0.0, "Myr"), u.Q(1.0, "Myr")

    state = solver.init(field, M0, t0, (0.1,))
    state = solver.run(field, state, t1, (0.1,), dt0=u.Q(0.1, "Myr"))
    soln = solver.solve(field, M0, t0, t1, dt0=u.Q(0.1, "Myr"), args=(0.1,))

    assert jnp.allclose(state.y, 1e4 * 0.99**10)
    assert jnp.allclose(soln.ys, 1e4 * 0.99**10)


def test_default_root_finder_handles_a_threshold_in_kg():
    """A nonzero threshold in kg stops a field in kg at the right time.

    The cluster loses 20 Msun / Myr from 1e4 Msun, so it reaches 5e3 Msun at
    250 Myr.
    """
    threshold = u.Q(5e3, "Msun").uconvert("kg")
    event = dfx.Event(
        gsc.MassBelowThreshold(threshold),
        root_finder=gsc.MassSolver().event.root_finder,
    )
    solver = gsc.MassSolver(event=event)
    rate = u.Q(-20.0, "Msun/Myr").ustrip("kg/Myr")
    field = gsc.CustomMassRateField(
        lambda _t, _M, _args: rate, units=u.unitsystem("kpc", "Myr", "kg", "rad")
    )

    soln = solver.solve(field, u.Q(1e4, "Msun"), u.Q(0.0, "Myr"), u.Q(1e3, "Myr"))

    assert jnp.allclose(soln.ts, 250.0)


@pytest.mark.parametrize("args", [None, {}, (), []], ids=repr)
def test_default_event_accepts_empty_args(args):
    """No args, in any of these spellings, still get the field's units."""
    field = gsc.CustomMassRateField(lambda _t, _M, _args: -20.0, units="galactic")

    soln = gsc.MassSolver().solve(
        field, u.Q(1e4, "Msun"), u.Q(0.0, "Myr"), u.Q(1e3, "Myr"), args=args
    )

    assert jnp.allclose(soln.ts, 500.0)


def test_run_reports_the_event_time():
    """After the event stops the solve, the state's time is the event time."""
    solver = gsc.MassSolver()
    field = gsc.CustomMassRateField(lambda _t, _M, _args: -20.0, units="galactic")

    state = solver.init(field, u.Q(1e4, "Msun"), u.Q(0.0, "Myr"), None)
    state = solver.run(field, state, u.Q(1e3, "Myr"), None)

    assert jnp.allclose(state.t, 500.0)


@pytest.mark.parametrize("M0", [1e-3, 1e4, 1e12, 1e15], ids=lambda m: f"{m:g}")
def test_default_event_at_any_mass_scale(M0):
    """The default root-find works whatever the cluster's mass."""
    field = gsc.CustomMassRateField(lambda _t, _M, _args: -M0 / 500, units="galactic")

    soln = gsc.MassSolver().solve(
        field, u.Q(M0, "Msun"), u.Q(0.0, "Myr"), u.Q(1e3, "Myr")
    )

    assert jnp.allclose(soln.ts, 500.0)


def test_default_event_in_float32():
    """The default root-find also works with 32-bit floats."""
    with jax.enable_x64(False):  # noqa: FBT003
        field = gsc.CustomMassRateField(lambda _t, _M, _args: -20.0, units="galactic")
        soln = gsc.MassSolver().solve(
            field, u.Q(1e4, "Msun"), u.Q(0.0, "Myr"), u.Q(1e3, "Myr")
        )

    assert soln.ts.dtype == jnp.float32
    assert jnp.allclose(soln.ts, 500.0, rtol=1e-4)


def test_run_can_be_chained():
    """`run` returns a state that can be run again."""
    solver = gsc.MassSolver()
    field = gsc.CustomMassRateField(lambda _t, _M, _args: -20.0, units="galactic")

    state = solver.init(field, u.Q(1e4, "Msun"), u.Q(0.0, "Myr"), None)
    state = solver.run(field, state, u.Q(200.0, "Myr"), None)
    assert state.y.shape == ()
    assert jnp.allclose(state.y, 6e3)

    state = solver.run(field, state, u.Q(1e3, "Myr"), None)
    assert jnp.allclose(state.t, 500.0)


@pytest.mark.parametrize(
    ("x64", "M0", "threshold"),
    [(True, 1e-6, 1e6), (False, 1e-2, 1.0)],
    ids=["float64", "float32"],
)
def test_default_root_finder_with_a_threshold_far_above_the_start(x64, M0, threshold):
    """A growing mass crosses a threshold far above where it started."""
    rate = float(np.log(threshold / M0) / 50)  # crosses at 50 Myr
    with jax.enable_x64(x64):
        event = dfx.Event(
            gsc.MassBelowThreshold(u.Q(threshold, "Msun")),
            root_finder=gsc.MassSolver().event.root_finder,
        )
        field = gsc.CustomMassRateField(lambda _t, M, _args: rate * M, units="galactic")
        soln = gsc.MassSolver(event=event).solve(
            field, u.Q(M0, "Msun"), u.Q(0.0, "Myr"), u.Q(100.0, "Myr")
        )

    assert jnp.allclose(soln.ts, 50.0, rtol=1e-3)


def test_default_root_finder_ignores_a_threshold_that_overflows():
    """A threshold too big for float32 in kg doesn't break the solve."""
    with jax.enable_x64(False):  # noqa: FBT003
        event = dfx.Event(
            gsc.MassBelowThreshold(u.Q(1e10, "Msun")),
            root_finder=gsc.MassSolver().event.root_finder,
        )
        field = gsc.CustomMassRateField(
            lambda _t, M, _args: 0 * M, units=u.unitsystem("kpc", "Myr", "kg", "rad")
        )
        soln = gsc.MassSolver(event=event).solve(
            field, u.Q(1e4, "Msun"), u.Q(0.0, "Myr"), u.Q(100.0, "Myr")
        )

    assert jnp.allclose(soln.ts, 100.0)


def test_default_controller_handles_a_tiny_mass():
    """A 1e-6 Msun cluster decaying by 10x every 50 Myr stays positive.

    With an absolute step tolerance of 1e-6 Msun the solve overshot below 0,
    and the default event's root-find then failed.
    """
    rate = float(-np.log(10) / 50)
    field = gsc.CustomMassRateField(lambda _t, M, _args: rate * M, units="galactic")

    soln = gsc.MassSolver().solve(
        field, u.Q(1e-6, "Msun"), u.Q(0.0, "Myr"), u.Q(100.0, "Myr")
    )

    assert jnp.allclose(soln.ts, 100.0)
    assert jnp.allclose(soln.ys, 1e-8, rtol=1e-4)


def test_step_after_run():
    """`run` keeps the solver state, so `step` can continue from it."""
    solver = gsc.MassSolver()
    field = gsc.CustomMassRateField(lambda _t, M, _args: -0.1 * M, units="galactic")

    state = solver.init(field, u.Q(1e4, "Msun"), u.Q(0.0, "Myr"), None)
    state = solver.run(field, state, u.Q(1.0, "Myr"), None)
    state = solver.step(field, state, u.Q(1.1, "Myr"), None)

    assert jnp.allclose(state.t, 1.1)
    assert jnp.allclose(state.y, 1e4 * np.exp(-0.11))


def test_run_explains_that_dense_needs_solve():
    """`run` returns only the final state; `dense` belongs to `solve`."""
    solver = gsc.MassSolver()
    field = gsc.CustomMassRateField(lambda _t, _M, _args: -20.0, units="galactic")
    state = solver.init(field, u.Q(1e4, "Msun"), u.Q(0.0, "Myr"), None)

    with pytest.raises(TypeError, match=r"solve\(.*dense=True"):
        solver.run(field, state, u.Q(1e3, "Myr"), None, dense=True)


def test_default_event_explains_non_dict_args():
    """The default event says it needs dict args, not just a KeyError/TypeError."""
    field = gsc.CustomMassRateField(lambda _t, M, args: -args[0] * M, units="galactic")

    with pytest.raises(TypeError, match="dict"):
        gsc.MassSolver().solve(
            field, u.Q(1e4, "Msun"), u.Q(0.0, "Myr"), u.Q(1.0, "Myr"), args=(0.1,)
        )


def test_event_accepts_integer_masses():
    """Called directly, the event works with integer masses and mass scale."""
    event = gsc.MassBelowThreshold(u.Q(5, "Msun"))
    args = {"units": u.unitsystems.galactic, "mass_scale": jnp.int32(10)}

    assert jnp.allclose(event(0.0, jnp.int32(10), args), 0.5)


def test_step_after_an_event_uses_the_state_at_the_event():
    """After the event stops `run`, `step` continues from the event time.

    diffrax saves the solver state at the end of the last step, past the event,
    which made the next `step` wrong by ~1e-4 for FSAL solvers.
    """
    event = dfx.Event(
        gsc.MassBelowThreshold(u.Q(5e3, "Msun")),
        root_finder=gsc.MassSolver().event.root_finder,
    )
    solver = gsc.MassSolver(event=event)
    field = gsc.CustomMassRateField(lambda _t, M, _args: -0.1 * M, units="galactic")

    state = solver.init(field, u.Q(1e4, "Msun"), u.Q(0.0, "Myr"), None)
    state = solver.run(field, state, u.Q(10.0, "Myr"), None)
    stepped = solver.step(field, state, state.t + 0.1, None)

    assert jnp.allclose(state.y, 5e3)
    assert jnp.allclose(stepped.y, 5e3 * np.exp(-0.01), rtol=1e-8)


def test_default_event_with_a_steep_mass_loss_law():
    """dM/dt ∝ -M**0.9 still stops at dissolution with the default solver."""
    c = 1e4**0.1 / (0.1 * 100)  # dissolves at 100 Myr
    field = gsc.CustomMassRateField(
        lambda _t, M, _args: -c * jnp.abs(M) ** 0.9, units="galactic"
    )

    soln = gsc.MassSolver().solve(
        field, u.Q(1e4, "Msun"), u.Q(0.0, "Myr"), u.Q(150.0, "Myr")
    )

    assert 90.0 < float(soln.ts[0]) <= 100.0


@pytest.mark.parametrize(
    ("jac", "adjoint"),
    [
        (jax.jacfwd, dfx.ForwardMode()),
        (jax.jacrev, dfx.RecursiveCheckpointAdjoint()),
    ],
)
def test_time_derivative_at_zero_length(jac, adjoint):
    """``dM/dt1`` is the mass rate when ``t1 == t0``, in `solve` and in `run`."""
    # `run` rebuilds the solver state outside the solve, where only a bounded
    # loop over the stages has a forward-mode derivative.
    solver = gsc.MassSolver(dfx.Dopri8(scan_kind="bounded"), adjoint=adjoint)
    field = gsc.ConstantMassRate(u.Q(-2.0, "Msun/Myr"), units="galactic")
    args = (u.Q(1e4, "Msun"), u.Q(0.0, "Myr"))
    state = solver.init(field, *args, {})

    by_solve = lambda t1: solver.solve(field, *args, t1).ys[-1]
    by_run = lambda t1: solver.run(field, state, t1, {}).y
    assert jnp.allclose(jac(by_solve)(0.0), -2.0, rtol=1e-10)
    assert jnp.allclose(jac(by_run)(0.0), -2.0, rtol=1e-10)
