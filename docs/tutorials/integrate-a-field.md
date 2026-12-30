# Integrating fields

A field in `galax` is a vector field $dy/dt = f(t, y, \mathrm{args})$ on any
PyTree state $y$. The state does not have to be a phase-space position.
`galax.integrate.integrate_field` integrates it with
[diffrax](https://docs.kidger.site/diffrax/). The design follows the `fields.py`
of
[streamsculptor](https://github.com/jnibauer/streamsculptor/blob/main/streamsculptor/fields.py),
where a field is any class with a `term(t, coords, args)` method.

For these examples:

```pycon
>>> import diffrax as dfx
>>> import diffraxtra as dfxtra
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import galax.integrate as gi
```

The default unit system of a `CustomField` is "galactic", so times are in Myr
and lengths in kpc.

## Exponential decay

`galax.integrate.CustomField` makes a field from a function `func(t, y, args)`
that returns $dy/dt$. Here is $dy/dt = -k y$ with $k = 0.003$ per Myr:

```pycon
>>> field = gi.CustomField(lambda t, y, args: -0.003 * y)
>>> ts = jnp.linspace(0, 1_000, 5)
>>> soln = gi.integrate_field(field, jnp.array([1.0]), 0, 1_000, saveat=ts)
>>> soln.ys.round(4)
Array([[1.    ],
       [0.4724],
       [0.2231],
       [0.1054],
       [0.0498]], dtype=float64)
```

After the field and the start come the start time and the end time. `saveat`
gives the times to save at; without it you get the end only.

The exact solution is $y_0 e^{-kt}$:

```pycon
>>> bool(jnp.allclose(soln.ys[:, 0], jnp.exp(-0.003 * ts), rtol=1e-5))
True
```

## A PyTree state

The state can be any PyTree. Here the state of a harmonic oscillator is the
tuple `(x, v)`, with $\dot x = v$ and $\dot v = -\omega^2 x$, where
$\omega^2 = 0.001$ per Myr squared. The period is about 199 Myr, and the times
below cover five periods:

```pycon
>>> osc = gi.CustomField(lambda t, y, args: (y[1], -0.001 * y[0]))
>>> y0 = (jnp.array(1.0), jnp.array(0.0))
>>> ts = jnp.linspace(0, 1_000, 11)
>>> soln = gi.integrate_field(osc, y0, 0, 1_000, saveat=ts)
>>> x, v = soln.ys
>>> x.round(4)
Array([ 1.    , -0.9998,  0.9991, -0.9981,  0.9966, -0.9947,  0.9923,
       -0.9895,  0.9863, -0.9827,  0.9787], dtype=float64)
```

The solution is $x = \cos(\omega t)$:

```pycon
>>> bool(jnp.allclose(x, jnp.cos(jnp.sqrt(0.001) * ts), atol=1e-4))
True
```

The energy $E = (v^2 + \omega^2 x^2) / 2$ is conserved by the exact flow. It
starts at 0.0005 and the integration keeps it there:

```pycon
>>> E = 0.5 * v**2 + 0.5 * 0.001 * x**2
>>> bool(jnp.allclose(E, 0.0005, rtol=1e-5))
True
```

## Passing `args`

Parameters of the field go in `args`, which can be any PyTree. It is passed as
the third argument of `func`, so one field covers many parameter values. This is
the same oscillator with the squared frequency $\omega^2$, which was 0.001
above, taken from the dictionary entry `k`, here 0.004:

```pycon
>>> osc = gi.CustomField(lambda t, y, args: (y[1], -args["k"] * y[0]))
>>> soln = gi.integrate_field(osc, y0, 0, 1_000, saveat=ts, args={"k": 0.004})
>>> soln.ys[0].round(4)
Array([1.    , 0.9991, 0.9966, 0.9923, 0.9863, 0.9787, 0.9694, 0.9584,
       0.9457, 0.9315, 0.9156], dtype=float64)
```

With $k = 0.004$ the period is about 99 Myr, so these samples, 100 Myr apart,
fall close to a full period each time.

## Quantities and units

Initial conditions and times can be [`unxt.Quantity`][unxt.quantity.Quantity]
objects. Each Quantity leaf is converted to the field's unit for its dimension
and stripped before the integration:

```pycon
>>> field = gi.CustomField(lambda t, y, args: -0.003 * y)
>>> y0 = u.Q([1.0], "kpc")
>>> ts = u.Q(jnp.linspace(0, 1, 5), "Gyr")
>>> soln = gi.integrate_field(field, y0, ts[0], ts[-1], saveat=ts)
>>> soln.ts
Array([   0.,  250.,  500.,  750., 1000.], dtype=float64)
>>> soln.ys.round(4)
Array([[1.    ],
       [0.4724],
       [0.2231],
       [0.1054],
       [0.0498]], dtype=float64)
```

The solution is a plain array in the field's units, so `soln.ts` is in Myr and
`soln.ys` is in kpc. Wrap the array to get a Quantity back:

```pycon
>>> u.Q(soln.ys, "kpc")[-1]
Q([0.04978707], 'kpc')
```

The `units` keyword picks another unit system. In "solarsystem" units, time is
in years and length in AU, so the decay rate of 0.003 is now per year. Here the
initial condition is given in km (about 1 AU) and the times in kyr, and both are
converted to AU and years before the integration:

```pycon
>>> field = gi.CustomField(lambda t, y, args: -0.003 * y, units="solarsystem")
>>> ts = u.Q(jnp.linspace(0, 1, 5), "kyr")
>>> y0 = u.Q([1.496e8], "km")
>>> soln = gi.integrate_field(field, y0, ts[0], ts[-1], saveat=ts)
>>> soln.ts
Array([   0.,  250.,  500.,  750., 1000.], dtype=float64)
>>> soln.ys.round(4)
Array([[1.    ],
       [0.4724],
       [0.2231],
       [0.1054],
       [0.0498]], dtype=float64)
```

`soln.ts` is in years and `soln.ys` in AU, and they match the Myr and kpc
numbers above.

## Choosing the solver

Without a `solver` you get `galax.integrate.default_solver`: Dopri8 with
adaptive steps and a tolerance of 1e-8. A diffrax scheme such as
`solver=dfx.Tsit5()` replaces Dopri8 and keeps the other settings.

To set everything yourself, pass a `diffraxtra.DiffEqSolver`, which bundles a
diffrax solver, a step size controller and the other options of
[`diffrax.diffeqsolve`][diffrax.diffeqsolve]. It is used exactly as you give it.
For fixed steps, see
[How to choose a solver](../how-to/choose-a-solver.md#integrate-a-field). This
solver is Tsit5 with a tighter tolerance:

```pycon
>>> solver = dfxtra.DiffEqSolver(
...     dfx.Tsit5(), stepsize_controller=dfx.PIDController(rtol=1e-10, atol=1e-10)
... )
>>> osc = gi.CustomField(lambda t, y, args: (y[1], -0.001 * y[0]))
>>> y0 = (jnp.array(1.0), jnp.array(0.0))
>>> ts = jnp.linspace(0, 1_000, 5)
>>> soln = gi.integrate_field(osc, y0, 0, 1_000, saveat=ts, solver=solver)
>>> soln.ys[0].round(4)
Array([ 1.    , -0.0517, -0.9947,  0.1545,  0.9787], dtype=float64)
```

With `dense=True` the solution also carries an interpolation between the first
and last time, which [`diffrax.Solution.evaluate`][diffrax.Solution.evaluate]
evaluates at any $t$ in between:

```pycon
>>> soln = gi.integrate_field(osc, y0, 0, 1_000, solver=solver, dense=True)
>>> x, v = soln.evaluate(250.0)
>>> bool(jnp.isclose(x, jnp.cos(jnp.sqrt(0.001) * 250.0), atol=1e-5))
True
```

## Times from a specification

`galax.integrate.parse_time_specification` builds `ts` from a start time, an end
time and a number of times, or from other combinations that its docstring lists.
The result is a Quantity, and when its values are floats it goes straight into
`galax.integrate.integrate_field`. Integer times from a `dt` specification raise
a `TypeError` in the integration, so this example uses floats throughout:

```pycon
>>> ts = gi.parse_time_specification(
...     units="galactic", t0=u.Q(0.0, "Myr"), t1=u.Q(500.0, "Myr"), n_steps=5
... )
>>> ts
Q([  0., 125., 250., 375., 500.], 'Myr')
>>> field = gi.CustomField(lambda t, y, args: -0.003 * y)
>>> soln = gi.integrate_field(field, u.Q([1.0], "kpc"), ts[0], ts[-1], saveat=ts)
>>> soln.ys.round(4)
Array([[1.    ],
       [0.6873],
       [0.4724],
       [0.3247],
       [0.2231]], dtype=float64)
```

## Orbits

An orbit is the same kind of integration. The orbit field
`galax.orbits.HamiltonianField` takes a potential and has the state `(q, p)`. It
lives in `galax.orbits`, and `galax.integrate.integrate_field` takes it like any
other field. This is an orbit in a Kepler potential:

```pycon
>>> import galax.dynamics as gd
>>> import galax.potential as gp
>>> pot = gp.KeplerPotential(m_tot=1e11, units="galactic")
>>> field = gd.HamiltonianField(pot)
>>> y0 = (u.Q([8.0, 0, 0], "kpc"), u.Q([0, 150, 0], "km/s"))
>>> ts = u.Q(jnp.linspace(0, 1_000, 5), "Myr")
>>> soln = gi.integrate_field(field, y0, ts[0], ts[-1], saveat=ts)
>>> q, p = soln.ys
>>> q.shape, p.shape
((5, 3), (5, 3))
```

The energy is conserved, because the potential does not depend on time:

```pycon
>>> E = 0.5 * jnp.sum(p**2, axis=-1) + pot.potential(u.Q(q, "kpc"), u.Q(0, "Myr")).ustrip(
...     "kpc2/Myr2"
... )
>>> bool(jnp.allclose(E, E[0], rtol=1e-5))
True
```
