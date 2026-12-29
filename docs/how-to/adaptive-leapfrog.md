---
description:
  Let the Leapfrog solver choose its own steps to meet a tolerance, and decide
  when that beats a fixed step.
---

# How to choose Leapfrog's steps adaptively

`galax.integrate.Leapfrog` can choose its own steps to meet an error tolerance,
as the Runge–Kutta solvers do. Each step estimates its own error from forces it
has already computed, so a step still costs one force evaluation. This guide
shows how to turn that on, and when it pays off: on eccentric orbits around a
point mass, where the force near pericenter changes much faster than near
apocenter. It also shows a case where a fixed step does better.

```pycon
>>> import diffrax as dfx
>>> import optimistix as optx
>>> import quaxed.numpy as jnp
>>> import unxt as u
>>> import galax.coordinates as gc
>>> import galax.integrate as gi
>>> import galax.orbits as go
>>> import galax.potential as gp
```

## Make an adaptive Leapfrog solver

Build the solver with `gi.Leapfrog(error_estimate=True)`, and pass a
`diffrax.PIDController` as the step-size controller of a
`galax.orbits.OrbitSolver`. Its `rtol` and `atol` bound the estimated error of
each step, relative to the state and absolute, in the potential's units. They do
not bound the error at the end of the orbit, which grows as the errors of many
steps add up. An adaptive solve stops after `max_steps` steps, so we raise it
for long integrations:

```pycon
>>> pid = dfx.PIDController(rtol=1e-8, atol=1e-8)
>>> leapfrog = gi.Leapfrog(error_estimate=True)
>>> solver = go.OrbitSolver(leapfrog, stepsize_controller=pid, max_steps=100_000)
```

The estimate is off by default, because it needs one more force in the solver
state and a fixed step never reads it. Without it, an adaptive controller raises
`RuntimeError: Cannot use adaptive step sizes with a solver that does not provide error estimates.`
For fixed steps, keep the default `gi.Leapfrog()`.

## Integrate an eccentric orbit

We put a star on an orbit around a point mass of $10^{11}\,M_\odot$, starting 20
kpc out with a tangential speed of 0.04 kpc/Myr. Its pericenter is 0.74 kpc, so
the orbit has an eccentricity of 0.93. `compute_orbit` takes the initial
conditions as arrays in the potential's units, as quantities, or as a
`PhaseSpacePosition`:

```pycon
>>> pot = gp.KeplerPotential(m_tot=1e11, units="galactic")
>>> ts = u.Q(jnp.linspace(0.0, 4000.0, 401), "Myr")
```

=== "Arrays"

    ```pycon
    >>> w0 = jnp.array([20.0, 0, 0, 0, 0.04, 0])  # kpc, kpc/Myr
    >>> orbit = go.compute_orbit(pot, w0, ts, solver=solver)
    >>> orbit.shape
    (401,)
    ```

=== "Quantities"

    ```pycon
    >>> w0 = (u.Q([20.0, 0, 0], "kpc"), u.Q([0, 0.04, 0], "kpc/Myr"))
    >>> orbit = go.compute_orbit(pot, w0, ts, solver=solver)
    >>> orbit.shape
    (401,)
    ```

=== "Coordinates"

    ```pycon
    >>> w0 = gc.PhaseSpacePosition(q=u.Q([20.0, 0, 0], "kpc"), p=u.Q([0, 0.04, 0], "kpc/Myr"))
    >>> orbit = go.compute_orbit(pot, w0, ts, solver=solver)
    >>> orbit.shape
    (401,)
    ```

## Compare with a fixed step

`OrbitSolver.solve` returns the `diffrax.Solution`, whose `stats` count the
accepted and rejected steps. Each costs one force evaluation, so a fixed step
with the same number of steps costs about the same. We compare both with a
`diffrax.Dopri8` solve at a tolerance of $10^{-13}$:

```pycon
>>> field = go.HamiltonianField(pot)
>>> w0 = (jnp.array([20.0, 0, 0]), jnp.array([0, 0.04, 0]))
>>> sol = solver.solve(field, w0, 0.0, 4000.0)
>>> n = int(sol.stats["num_accepted_steps"] + sol.stats["num_rejected_steps"])

>>> fixed = go.OrbitSolver(
...     gi.Leapfrog(), stepsize_controller=dfx.ConstantStepSize(), max_steps=n + 1
... )
>>> sol_fixed = fixed.solve(field, w0, 0.0, 4000.0, dt0=4000.0 / n)

>>> exact = go.OrbitSolver(
...     dfx.Dopri8(),
...     stepsize_controller=dfx.PIDController(rtol=1e-13, atol=1e-13),
...     max_steps=100_000,
... )
>>> sol_exact = exact.solve(field, w0, 0.0, 4000.0)

>>> def error(s):
...     return jnp.linalg.norm(s.ys[0][-1] - sol_exact.ys[0][-1])
...
>>> bool(error(sol) < error(sol_fixed) / 10)
True
```

After 4 Gyr, about 13 orbits, the adaptive solve ends more than ten times closer
to the exact orbit. A fixed step has to be short enough for the pericenter
passages, so it is shorter than it needs to be everywhere else. The adaptive
solve takes long steps near apocenter and short ones near pericenter. The figure
shows the position error and the relative energy error of both solves along the
way. Its adaptive solve also puts a step on each save time (see
[Save between steps](#save-between-steps)), and its fixed step is rounded up to
a whole number of steps between saves.

```python exec="on" html="on" session="adaptive-leapfrog"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import io
    import math

    import matplotlib

    matplotlib.use("agg")

    import diffrax as dfx
    import jax.numpy as jnp
    import matplotlib.pyplot as plt

    import galax.integrate as gi
    import galax.orbits as go
    import galax.potential as gp

    def compare(pot, w0, t1, rtol):
        """Position and relative energy errors of adaptive and fixed Leapfrog."""
        field = go.HamiltonianField(pot)
        ts = jnp.linspace(0.0, t1, 401)
        saveat = dfx.SaveAt(ts=ts)
        pid = dfx.PIDController(rtol=rtol, atol=rtol)
        # A step on every save time, so no save is interpolated.
        adaptive = go.OrbitSolver(
            gi.Leapfrog(error_estimate=True),
            stepsize_controller=dfx.ClipStepSizeController(pid, step_ts=ts),
            max_steps=1_000_000,
        ).solve(field, w0, 0.0, t1, saveat=saveat)
        n = adaptive.stats["num_accepted_steps"] + adaptive.stats["num_rejected_steps"]
        n = 400 * math.ceil(int(n) / 400)  # a fixed step that lands on the saves
        fixed = go.OrbitSolver(
            gi.Leapfrog(), stepsize_controller=dfx.ConstantStepSize(), max_steps=n + 1
        ).solve(field, w0, 0.0, t1, dt0=t1 / n, saveat=saveat)
        exact = go.OrbitSolver(
            dfx.Dopri8(),
            stepsize_controller=dfx.PIDController(rtol=1e-13, atol=1e-13),
            max_steps=1_000_000,
        ).solve(field, w0, 0.0, t1, saveat=saveat)

        def energy(q, p):
            return 0.5 * jnp.sum(p**2, axis=-1) + pot.potential(q, 0.0)

        e0 = energy(*w0)
        return ts, {
            name: (
                jnp.linalg.norm(sol.ys[0] - exact.ys[0], axis=-1),
                jnp.abs(energy(*sol.ys) / e0 - 1),
            )
            for name, sol in (("adaptive", adaptive), ("fixed", fixed))
        }

    def plot(ts, errors):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
        for name, (dq, de) in errors.items():
            axes[0].semilogy(ts[1:], dq[1:], label=name)
            axes[1].semilogy(ts[1:], de[1:], lw=0.8, label=name)
        axes[0].set(xlabel="$t$ [Myr]", ylabel="position error [kpc]")
        axes[1].set(xlabel="$t$ [Myr]", ylabel="relative energy error")
        axes[0].legend()
        buffer = io.StringIO()
        fig.savefig(buffer, format="svg", bbox_inches="tight")
        print(buffer.getvalue())

    kepler = gp.KeplerPotential(m_tot=1e11, units="galactic")
    w0 = (jnp.array([20.0, 0, 0]), jnp.array([0, 0.04, 0]))
    plot(*compare(kepler, w0, 4000.0, 1e-8))
```

## Save between steps

Between steps Leapfrog interpolates linearly, which adds an error of order $h^2$
in the step size $h$ to any save that falls between steps. With long steps near
apocenter that error can be larger than the tolerance. To save exactly, put a
step on each save time with `diffrax.ClipStepSizeController`:

```pycon
>>> clip = dfx.ClipStepSizeController(pid, step_ts=u.ustrip("Myr", ts))
>>> solver_on_ts = go.OrbitSolver(leapfrog, stepsize_controller=clip, max_steps=100_000)
>>> orbit = go.compute_orbit(pot, jnp.concat(w0), ts, solver=solver_on_ts)
>>> orbit.shape
(401,)
```

The times `step_ts` are in the potential's time unit, here Myr.

## Keep the energy bounded over long integrations

With a fixed step, Leapfrog is symplectic: its energy error swings up and down
over each orbit but does not grow. In the right panel it jumps at each
pericenter passage and comes back down to a low, flat level. With adaptive steps
the step size depends on the state, which breaks that property, and the energy
error drifts with time. The adaptive solve's peaks at pericenter are much lower
than the fixed step's, but between them its error is higher, and it grows over
the 4 Gyr. We can check this with the energy at the save times, from solves set
up as in the figure, the adaptive one with `solver_on_ts`:

```pycon
>>> t = u.ustrip("Myr", ts)
>>> sol = solver_on_ts.solve(field, w0, 0.0, 4000.0, saveat=dfx.SaveAt(ts=t))
>>> n = int(sol.stats["num_accepted_steps"] + sol.stats["num_rejected_steps"])
>>> m = 400 * -(-n // 400)  # a whole number of steps between saves
>>> fixed = go.OrbitSolver(
...     gi.Leapfrog(), stepsize_controller=dfx.ConstantStepSize(), max_steps=m + 1
... )
>>> sol_fixed = fixed.solve(field, w0, 0.0, 4000.0, dt0=4000.0 / m, saveat=dfx.SaveAt(ts=t))

>>> def energy_error(s):
...     q, p = s.ys
...     e = 0.5 * jnp.sum(p**2, axis=-1) + pot.potential(q, 0.0)
...     return jnp.abs(e / e[0] - 1)[1:]
...
>>> de, de_fixed = energy_error(sol), energy_error(sol_fixed)
>>> bool(de.max() < de_fixed.max() / 10)  # lower peaks
True
>>> bool(jnp.median(de_fixed) < jnp.median(de) / 10)  # higher between peaks
True
>>> bool(jnp.median(de[-50:]) > 2 * jnp.median(de[:50]))  # drifts upward
True
```

The last line compares the typical error over the last 500 Myr with that over
the first 500 Myr. Use a fixed step when you need the energy error to stay
bounded however long you integrate.

## Use a fixed step when the force changes slowly

In a dark matter halo like an NFW profile, the force changes much less between
pericenter and apocenter than it does around a point mass, so a fixed step
wastes few force evaluations. Here we repeat the comparison for an orbit in an
NFW halo, from 40 kpc to a pericenter of 4 kpc:

```pycon
>>> nfw = gp.NFWPotential(m=1e12, r_s=15, units="galactic")
>>> field = go.HamiltonianField(nfw)
>>> w0 = (jnp.array([40.0, 0, 0]), jnp.array([0, 0.05, 0]))
>>> sol = solver.solve(field, w0, 0.0, 4000.0)
>>> n = int(sol.stats["num_accepted_steps"] + sol.stats["num_rejected_steps"])
>>> fixed = go.OrbitSolver(
...     gi.Leapfrog(), stepsize_controller=dfx.ConstantStepSize(), max_steps=n + 1
... )
>>> sol_fixed = fixed.solve(field, w0, 0.0, 4000.0, dt0=4000.0 / n)
>>> sol_exact = exact.solve(field, w0, 0.0, 4000.0)
>>> bool(error(sol_fixed) < error(sol))
True
```

At the same cost the fixed step ends closer to the exact orbit. In the right
panel the adaptive solve's energy error again peaks lower and sits higher
between the peaks than the fixed step's. The adaptive solve still saves you from
choosing a step size: you give a tolerance, and it finds the steps.

```python exec="on" html="on" session="adaptive-leapfrog"
with jax.enable_x64(True):
    nfw = gp.NFWPotential(m=1e12, r_s=15, units="galactic")
    w0 = (jnp.array([40.0, 0, 0]), jnp.array([0, 0.05, 0]))
    plot(*compare(nfw, w0, 4000.0, 1e-8))
```

## Integrate a batch of orbits

`compute_orbit` integrates a batch of initial conditions in one solve, so the
orbits share their steps. The controller's default error norm is the root mean
square over the whole state, so one orbit's error can reach about $\sqrt{N}$
times the tolerance for $N$ orbits. To hold the tolerance for every orbit, pass
the maximum norm, `optimistix.max_norm`:

```pycon
>>> pid_max = dfx.PIDController(rtol=1e-8, atol=1e-8, norm=optx.max_norm)
>>> batch = go.OrbitSolver(leapfrog, stepsize_controller=pid_max, max_steps=100_000)
>>> w0s = jnp.array([[20.0, 0, 0, 0, 0.04, 0], [20.0, 0, 0, 0, 0.08, 0]])
>>> orbits = go.compute_orbit(pot, w0s, ts, solver=batch)
>>> orbits.shape
(2, 401)
```

[Batches of orbits](../explanation/batches-of-orbits.md) compares this with
giving each orbit its own controller.

The same applies to `galax.streams.spray.WholeStream`, whose adaptive solves
hold the progenitor and every star in one state.

## Take gradients through adaptive steps

With adaptive steps, diffrax does not differentiate how the step-size controller
chooses the steps, so a gradient can be much less accurate than the result
itself, for example with respect to a stream's age, a mass or the initial
conditions. For such gradients, prefer a high-order adaptive solver such as
`diffrax.Dopri8`, where this error is much smaller.
