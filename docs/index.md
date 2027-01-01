---
description: galax is a JAX library for galactic dynamics.
---

# galax

`galax` is a library for galactic dynamics: gravitational potentials, and the
orbits of stars, star clusters and galaxies in them. It is written in
[JAX](https://docs.jax.dev), so its potentials and orbit integrators can be
differentiated, compiled, batched, and run on a GPU. Potentials and orbits take
and return quantities with units, through [unxt](https://unxt.readthedocs.io).
And the models are built from parts you can combine, give time-dependent
parameters, or write yourself. `galax` is planned as the successor to
[gala](https://gala.adrian.pw/en/latest/).

[Install galax](how-to/install.md), then try the examples below, or pick a place
to start:

<div class="grid cards" markdown>

- **[Tutorials](tutorials/index.md)**<br> Lessons that take you from nothing to
  a working orbit.

- **[How-to guides](how-to/index.md)**<br> Steps for a task you already have in
  mind.

- **[Explanation](explanation/index.md)**<br> Why `galax` works the way it does.

- **[Reference](reference/index.md)**<br> The details of every function and
  class.

</div>

## An orbit in the Milky Way

The examples turn on 64-bit floats, which [Precision](explanation/precision.md)
explains. Here is the orbit of a star near the Sun, integrated for 2 Gyr in a
model of the Milky Way:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import jax.random as jr
>>> import unxt as u
>>> import galax.coordinates as gc
>>> import galax.orbits as go
>>> import galax.potential as gp

>>> mw = gp.MilkyWayPotential()
>>> w0 = gc.PhaseSpacePosition(q=u.Q([-8.1, 0, 0.02], "kpc"), p=u.Q([13, 245, 8.0], "km/s"))
>>> t = u.Q(jnp.linspace(0, 2_000, 2_001), "Myr")
>>> orbit = go.compute_orbit(mw, w0, t)
>>> orbit.q.x[-1].round(2)
Q(5.29, 'kpc')
```

```python exec="on" html="on" session="index"
import io

import jax.numpy as jnp
import matplotlib

matplotlib.use("agg")

import unxt as u
import galax.coordinates as gc
import galax.orbits as go
import galax.potential as gp

mw = gp.MilkyWayPotential()
w0 = gc.PhaseSpacePosition(q=u.Q([-8.1, 0, 0.02], "kpc"), p=u.Q([13, 245, 8.0], "km/s"))
t = u.Q(jnp.linspace(0, 2_000, 2_001), "Myr")
orbit = go.compute_orbit(mw, w0, t)

ax = orbit.plot(x="x", y="y")
ax.set_aspect("equal")
buffer = io.StringIO()
ax.figure.savefig(buffer, format="svg", bbox_inches="tight")
print(buffer.getvalue())
```

The figure is `orbit.plot(x="x", y="y")`. Plotting needs the `plot-matplotlib`
extra from [How to install galax](how-to/install.md). `MilkyWayPotential` is a
disk, a bulge, a nucleus and a dark matter halo, added together.

## A thousand orbits in one call

Give `compute_orbit` a batch of starting points and it integrates all of them at
once. Here are 1,000 stars scattered around the Sun's position and velocity:

```pycon
>>> key1, key2 = jr.split(jr.key(0))
>>> q = u.Q([-8.1, 0, 0.02], "kpc") + u.Q(jr.normal(key1, (1_000, 3)), "kpc") * 0.5
>>> p = u.Q([13, 245, 8.0], "km/s") + u.Q(jr.normal(key2, (1_000, 3)), "km/s") * 20
>>> w0s = gc.PhaseSpacePosition(q=q, p=p)
>>> t = u.Q(jnp.linspace(0, 1_000, 1_001), "Myr")
>>> orbits = go.compute_orbit(mw, w0s, t)
>>> orbits.shape
(1000, 1001)
```

```python exec="on" html="on" session="index"
import jax.random as jr

key1, key2 = jr.split(jr.key(0))
q = u.Q([-8.1, 0, 0.02], "kpc") + u.Q(jr.normal(key1, (1_000, 3)), "kpc") * 0.5
p = u.Q([13, 245, 8.0], "km/s") + u.Q(jr.normal(key2, (1_000, 3)), "km/s") * 20
w0s = gc.PhaseSpacePosition(q=q, p=p)
t = u.Q(jnp.linspace(0, 1_000, 1_001), "Myr")
orbits = go.compute_orbit(mw, w0s, t)

final = orbits[:, -1:]
ax = final.plot(
    x="x",
    y="y",
    plot_function="scatter",
    s=2,
    alpha=0.5,
    subplots_kw={"figsize": (5, 5)},
)
ax.set_aspect("equal")
ax.set_title("1,000 stars after 1 Gyr")
buffer = io.StringIO()
ax.figure.savefig(buffer, format="svg", bbox_inches="tight")
print(buffer.getvalue())
```

The integration is compiled the first time it runs, and later calls reuse the
compiled code. On an Apple M2 Pro CPU in float64, the batch above takes under
1.5 s once compiled; we measured it over five repeated calls.

## Derivatives through potentials and orbits

Because `galax` is written in JAX, you can take derivatives of what it computes
with `jax.grad`. Here is how the circular velocity at 8 kpc changes with the log
of an NFW halo's mass parameter `m`, in km/s per dex:

```pycon
>>> x = u.Q([8.0, 0, 0], "kpc")
>>> def v_circ(log10_mass):
...     halo = gp.NFWPotential(
...         m=u.Q(10**log10_mass, "Msun"), r_s=u.Q(15, "kpc"), units="galactic"
...     )
...     return u.ustrip("km/s", halo.local_circular_velocity(x))
...

>>> round(float(v_circ(12.0)), 1)
206.9
>>> round(float(jax.grad(v_circ)(12.0)), 1)
238.2
```

`jax.vmap` evaluates the same function for many values of log10 `m` at once:

```pycon
>>> jax.vmap(v_circ)(jnp.array([11.5, 12.0, 12.5])).round(1)
Array([116.3, 206.9, 367.9], dtype=float64)
```

The derivative also goes through an orbit integration. Here is how the star's
distance from the Galactic center after 1 Gyr depends on its starting velocity
in y, `v_y`. The default solver differentiates in forward mode, which is what
`jax.jacfwd` uses:

```pycon
>>> def final_radius(v_y):
...     start = gc.PhaseSpacePosition(q=w0.q, p=u.Q([13.0, v_y, 8.0], "km/s"))
...     orbit = go.compute_orbit(mw, start, t)
...     return u.ustrip("kpc", orbit.q[-1].norm())
...

>>> round(float(final_radius(245.0)), 3)
8.478
>>> round(float(jax.jacfwd(final_radius)(245.0)), 3)
0.144
```

For small changes, each extra km/s in `v_y` moves the star about 0.14 kpc
farther out after 1 Gyr. With many parameters, reverse mode (`jax.grad`) is
cheaper. It needs a solver that keeps checkpoints: `import diffrax` and pass
`solver=go.OrbitSolver(adjoint=diffrax.RecursiveCheckpointAdjoint())` to
`compute_orbit`. Derivatives like these are what you need to fit a model to data
with gradient-based optimizers or Hamiltonian Monte Carlo.

## Models built from parts

Potentials add together, and any parameter can change with time. Here the Milky
Way gets a bar that turns at a fixed pattern speed:

```pycon
>>> bar = gp.LongMuraliBarPotential(
...     m_tot=u.Q(1e10, "Msun"),
...     a=u.Q(4, "kpc"),
...     b=u.Q(1, "kpc"),
...     c=u.Q(1, "kpc"),
...     alpha=gp.params.Linear(slope=u.Q(-2.3, "deg/Myr"), point_value=u.Q(25.0, "deg")),
...     units="galactic",
... )
>>> orbit = go.compute_orbit(mw + bar, w0, t)
>>> orbit.q.x[-1].round(2)
Q(-2.35, 'kpc')
```

`galax.potential` has more than 30 analytic potentials, multipole and SCF
expansions, and potentials published in papers. You can shift and rotate any of
them. Most built-in potentials also come as
[plain functions](how-to/call-potential-functions.md) that you can call inside
your own JAX code. Every potential also gives its mass
[density](tutorials/density-of-a-potential.md), and you can
[write densities of your own](how-to/define-a-density.md).

## What else is in galax

- Orbits: adaptive [diffrax](https://docs.kidger.site/diffrax/) solvers by
  default, and any vector field you write yourself
  ([Integrating fields](tutorials/integrate-a-field.md)).
- Chaos indicators:
  [variational equations and Lyapunov exponents](how-to/variational-equations.md).
- Actions, angles and frequencies, from isochrone and harmonic-oscillator toy
  models and with the O2GF method and the Staeckel fudge, in
  `galax.actionangle`.
- Mock stellar streams from a progenitor cluster, in `galax.streams`.
- Direct N-body integration with softening, in `galax.nbody`
  ([How to run an N-body integration](how-to/run-an-n-body-integration.md)).
- Rigid galaxies such as the Milky Way and the LMC moving under each other's
  gravity with dynamical friction, in `galax.nbody`
  ([How to evolve rigid bodies with dynamical friction](how-to/evolve-rigid-bodies-with-dynamical-friction.md)).
- Radial, tangential, line-of-sight and aperture velocity dispersions from the
  spherical Jeans equation, with constant or radially varying anisotropy, in
  [`galax.df`](reference/api/df/index.md)
  ([The velocity dispersion of a tracer in a halo](tutorials/velocity-dispersion-of-a-tracer.md)).
- Mean velocities and velocity dispersions of flattened, rotating populations,
  at a point and on the sky, from the axisymmetric Jeans equations
  ([How to predict the kinematics of an inclined disc](how-to/predict-the-kinematics-of-an-inclined-disc.md)).
- Distribution functions of spherical tracers by Eddington inversion, with
  constant, Osipkov-Merritt or Cuddeford anisotropy
  ([Jeans models and distribution functions](explanation/jeans-models-and-distribution-functions.md)).
- Conversion to and from [gala](https://gala.adrian.pw/en/latest/) and
  [galpy](https://docs.galpy.org) potentials, and from astropy coordinates.

## Where to start

- If you are new to galactic dynamics or to `galax`, start with the
  [tutorials](tutorials/index.md), beginning with
  [Your first orbit](tutorials/first-orbit.md).
- If you have a task in mind, the [how-to guides](how-to/index.md) give the
  steps for one task each, such as giving a potential
  [time-dependent parameters](how-to/time-dependent-parameters.md).
- If you want to know why `galax` works the way it does, read the
  [explanation](explanation/index.md) pages.
- If you are looking up a term, or the contracts and tables `galax` follows,
  they are in the [reference](reference/index.md).

If you have used gala, the [tutorials](tutorials/index.md) page lists the gala
lessons still to come.

## Contributing

`galax` is developed in
[a public repository on GitHub](https://github.com/GalacticDynamics/galax). If
you find a bug or a typo, or want a tutorial or a feature that is not here,
please [open an issue](https://github.com/GalacticDynamics/galax/issues). The
[contributing guide](https://github.com/GalacticDynamics/galax/blob/main/.github/CONTRIBUTING.md)
says how to work on `galax`, and [About](about/index.md) has the citation and
the authors.
