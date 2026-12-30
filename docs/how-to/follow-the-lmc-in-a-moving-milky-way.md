---
description:
  Move the potentials of the Milky Way and the LMC along their solved paths with
  moving_potential, and integrate a tracer in them, in the frame of the paths or
  centred on the Milky Way.
---

# How to follow the LMC in a moving Milky Way

`galax.nbody.moving_potential` turns the paths of a `galax.nbody.RigidBodyField`
into a potential whose bodies move along those paths. A tracer integrated in it
feels the Milky Way and the LMC where they are at each time, including the Milky
Way's reflex motion. This page builds the same kind of potential as
`galax.dynamics.examples.make_mw_lmc_potential` from the pieces of
`galax.nbody`. How to set up the field, its friction and its coupling is in
[how to evolve rigid bodies with dynamical friction](evolve-rigid-bodies-with-dynamical-friction.md).

For these examples:

```pycon
>>> import equinox as eqx
>>> import jax.numpy as jnp
>>> import unxt as u
>>> from plum import convert
>>> import galax.coordinates as gc
>>> import galax.integrate as gi
>>> import galax.nbody as gn
>>> import galax.orbits as go
>>> import galax.orbits.dynamical_friction as df
>>> import galax.potential as gp
```

## Solve the paths

The field is the one of `make_mw_lmc_potential`: the Milky Way, an NFW LMC, and
friction on the LMC. The Coulomb logarithm has the form of Agama's
`example_lmc_mw_interaction.py`, with `make_mw_lmc_potential`'s default
$b_\mathrm{min} = 1$ kpc. The velocity dispersion is `make_mw_lmc_potential`'s
default $\sigma = 130$ km/s. The LMC's mass in the friction is its mass inside
100 kpc.

```pycon
>>> mw = gp.MilkyWayPotential(units="galactic")
>>> lmc = gp.NFWPotential(m=u.Q(1e11, "Msun"), r_s=u.Q(5, "kpc"), units="galactic")
>>> fric = gn.ChandrasekharFriction(
...     "lmc",
...     "mw",
...     mass=gp.spherical_mass_enclosed(lmc, u.Q([100.0, 0, 0], "kpc"), u.Q(0, "Gyr")),
...     coulomb_log=eqx.Partial(df.sqrt_log_ratio, b_min=jnp.asarray(1.0)),
...     velocity_dispersion=u.Q(130, "km/s"),
... )
>>> field = gn.RigidBodyField({"mw": mw, "lmc": lmc}, forces=(fric,))
```

Save the paths on a grid of times, here every 10 Myr for 3 Gyr back:

```pycon
>>> w0 = {
...     "mw": (u.Q([0.0, 0, 0], "kpc"), u.Q([0.0, 0, 0], "km/s")),
...     "lmc": (u.Q([-0.8, -41.5, -26.8], "kpc"), u.Q([-56.0, -219, 186], "km/s")),
... }
>>> ts = jnp.linspace(0.0, -3000.0, 301)
>>> paths = gi.solve(gi.IVP(field, w0, ts[0], ts[-1]), saveat=ts)
>>> paths.ys[0].shape  # (body, time, 3)
(2, 301, 3)
```

## Build the moving potential

Pass the times, positions and velocities to `moving_potential`:

```pycon
>>> pot = gn.moving_potential(field, paths.ts, *paths.ys)
>>> list(pot.keys())
['mw', 'lmc']
```

Each component is a body's potential translated along a cubic spline of its
positions. In galax's tests of two NFW bodies, with points 10 Myr apart, the
force on a tracer between the points differs, in each of x, y and z, from the
force computed from the solved positions by at most 2e-6 times the largest of
that force's x, y and z. The splines do not extrapolate, so outside the solved
times the potential is NaN:

```pycon
>>> pot.acceleration(u.Q([30.0, 0, 40], "kpc"), u.Q(1, "Gyr"))
Q([nan, nan, nan], 'kpc / Myr2')
```

## Integrate a tracer

Integrate a tracer with `galax.orbits.compute_orbit`, over times inside the
table. Here it is a halo star 50 kpc from the centre.

=== "Arrays"

    The initial conditions are one array of position and velocity, in the
    potential's units (kpc and kpc/Myr), and the times are in Myr:

    ```pycon
    >>> w = jnp.array([30.0, 0, 40, 0, 0.1022712, 0])
    >>> orbit = go.compute_orbit(pot, w, jnp.linspace(0.0, -3000.0, 301))
    >>> convert(orbit.q, u.Q)[-1].round(1)
    Q([  74.3,  153.3, -175.7], 'kpc')
    ```

=== "Quantities"

    ```pycon
    >>> w = (u.Q([30.0, 0, 40], "kpc"), u.Q([0.0, 100, 0], "km/s"))
    >>> orbit = go.compute_orbit(pot, w, u.Q(jnp.linspace(0, -3, 301), "Gyr"))
    >>> convert(orbit.q, u.Q)[-1].round(1)
    Q([  74.3,  153.3, -175.7], 'kpc')
    ```

=== "Coordinates"

    ```pycon
    >>> w = gc.PhaseSpacePosition(q=u.Q([30.0, 0, 40], "kpc"), p=u.Q([0.0, 100, 0], "km/s"))
    >>> orbit = go.compute_orbit(pot, w, u.Q(jnp.linspace(0, -3, 301), "Gyr"))
    >>> convert(orbit.q, u.Q)[-1].round(1)
    Q([  74.3,  153.3, -175.7], 'kpc')
    ```

The positions are in the frame of the paths, where the Milky Way's centre moves
too. Subtract its path to get the distance from the centre:

```pycon
>>> xyz = convert(orbit.q, u.Q).ustrip("kpc")
>>> jnp.linalg.vector_norm(xyz[-1] - paths.ys[0][0, -1]).round(1)
Array(42.7, dtype=float64)
```

## Work in the Milky Way's frame

With `frame="mw"` the potential is centred on the Milky Way. The LMC moves
relative to it, and a component `"frame"` holds minus the Milky Way's
acceleration, the fictitious force of the accelerating frame:

```pycon
>>> pot_mw = gn.moving_potential(field, paths.ts, *paths.ys, frame="mw")
>>> list(pot_mw.keys())
['mw', 'lmc', 'frame']
```

Positions are then relative to the Milky Way's centre. The Milky Way starts at
rest at the origin here, so the tracer's initial conditions are the same. Its
orbit is the one above minus the Milky Way's path, up to the error of the
splines and the solver:

```pycon
>>> orbit_mw = go.compute_orbit(pot_mw, w, u.Q(jnp.linspace(0, -3, 301), "Gyr"))
>>> xyz_mw = convert(orbit_mw.q, u.Q).ustrip("kpc")
>>> bool(jnp.abs(xyz - paths.ys[0][0] - xyz_mw).max() < 1e-4)
True
```

`frame=` can name any body, so `frame="lmc"` gives the potential centred on the
LMC.

The figure shows the star's distance from the Milky Way's centre in both frames
of the moving potential and in the Milky Way alone. It also shows the LMC's
distance.

```python exec="on" html="on" session="moving-potential"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import io

    import equinox as eqx
    import jax.numpy as jnp
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    from plum import convert

    import unxt as u
    import galax.coordinates as gc
    import galax.integrate as gi
    import galax.nbody as gn
    import galax.orbits as go
    import galax.orbits.dynamical_friction as df
    import galax.potential as gp

    mw = gp.MilkyWayPotential(units="galactic")
    lmc = gp.NFWPotential(m=u.Q(1e11, "Msun"), r_s=u.Q(5, "kpc"), units="galactic")
    fric = gn.ChandrasekharFriction(
        "lmc",
        "mw",
        mass=gp.spherical_mass_enclosed(lmc, u.Q([100.0, 0, 0], "kpc"), u.Q(0, "Gyr")),
        coulomb_log=eqx.Partial(df.sqrt_log_ratio, b_min=jnp.asarray(1.0)),
        velocity_dispersion=u.Q(130, "km/s"),
    )
    field = gn.RigidBodyField({"mw": mw, "lmc": lmc}, forces=(fric,))
    w0 = {
        "mw": (u.Q([0.0, 0, 0], "kpc"), u.Q([0.0, 0, 0], "km/s")),
        "lmc": (u.Q([-0.8, -41.5, -26.8], "kpc"), u.Q([-56.0, -219, 186], "km/s")),
    }
    ts = jnp.linspace(0.0, -3000.0, 301)
    paths = gi.solve(gi.IVP(field, w0, ts[0], ts[-1]), saveat=ts)
    mw_path = paths.ys[0][0]

    w = gc.PhaseSpacePosition(q=u.Q([30.0, 0, 40], "kpc"), p=u.Q([0.0, 100, 0], "km/s"))
    tq = u.Q(ts, "Myr")

    def xyz(pot):
        return convert(go.compute_orbit(pot, w, tq).q, u.Q).ustrip("kpc")

    inertial = xyz(gn.moving_potential(field, paths.ts, *paths.ys)) - mw_path
    centred = xyz(gn.moving_potential(field, paths.ts, *paths.ys, frame="mw"))
    alone = xyz(mw)
    lmc_r = jnp.linalg.vector_norm(paths.ys[0][1] - mw_path, axis=-1)

    fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
    t_gyr = ts / 1e3
    ax.plot(
        t_gyr,
        jnp.linalg.vector_norm(alone, axis=-1),
        color="0.6",
        label="Milky Way alone",
    )
    ax.plot(
        t_gyr,
        jnp.linalg.vector_norm(inertial, axis=-1),
        color="C0",
        lw=2.5,
        label="moving, frame of the paths",
    )
    ax.plot(
        t_gyr,
        jnp.linalg.vector_norm(centred, axis=-1),
        color="C1",
        ls="--",
        label='moving, frame="mw"',
    )
    ax.plot(t_gyr, lmc_r, color="C2", lw=1, label="the LMC")
    ax.set(
        xlabel="time [Gyr]", ylabel="distance from the Milky Way [kpc]", ylim=(0, 150)
    )
    ax.legend(fontsize="small")

    buffer = io.StringIO()
    fig.savefig(buffer, format="svg")
    plt.close(fig)
    print(buffer.getvalue())
```

The two moving curves lie on top of each other. The LMC's pull and the Milky
Way's reflex move the star away from the orbit it would have in the Milky Way
alone.
