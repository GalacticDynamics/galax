---
description:
  Integrate the centres of rigid galaxies, such as the Milky Way and the LMC,
  under each other's gravity with RigidBodyField, and choose the dynamical
  friction, the coupling and a mass that changes with time.
---

# How to evolve rigid bodies with dynamical friction

`galax.nbody.RigidBodyField` moves the centres of a few massive bodies, each a
rigid potential, under each other's gravity. A
`galax.nbody.ChandrasekharFriction` term slows a satellite as it moves through a
host. This is the model of the papers that rewind the LMC and Sgr through the
Milky Way. Use it to get the bodies' paths, and `galax.nbody.moving_potential`
to move their potentials along them, as in
[how to follow the LMC in a moving Milky Way](follow-the-lmc-in-a-moving-milky-way.md).
The friction formula and the Coulomb logarithms are described in the
[dynamical friction reference](../reference/api/orbits/dynamical-friction.md).

For these examples:

```pycon
>>> import diffrax as dfx
>>> import equinox as eqx
>>> import jax
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import galax.coordinates as gc
>>> import galax.integrate as gi
>>> import galax.nbody as gn
>>> import galax.orbits.dynamical_friction as df
>>> import galax.potential as gp
```

## Describe the bodies

Each body is a potential centred on its own origin. Here the Milky Way is
`MilkyWayPotential` and the LMC is an NFW halo. They stand in for the models of
any one paper. All bodies must use the same unit system.

```pycon
>>> mw = gp.MilkyWayPotential(units="galactic")
>>> lmc = gp.NFWPotential(m=u.Q(1e11, "Msun"), r_s=u.Q(10, "kpc"), units="galactic")
```

The friction term names the satellite, its `target`, and the host, its `source`.
It also gives the satellite's mass, the Coulomb logarithm and the host's
velocity dispersion, and it goes in the field's `forces`. These are the values
of Vasiliev, Belokurov & Erkal (2021, Eq. 2), $\ln\Lambda = 3$ and
$\sigma = 120$ km/s. Their $\rho$ is the density of the Milky Way's halo, while
`ChandrasekharFriction` uses the host's whole potential:

```pycon
>>> fric = gn.ChandrasekharFriction(
...     "lmc",
...     "mw",
...     mass=u.Q(1.5e11, "Msun"),
...     coulomb_log=3.0,
...     velocity_dispersion=u.Q(120, "km/s"),
... )
>>> field = gn.RigidBodyField({"mw": mw, "lmc": lmc}, forces=(fric,))
```

The mass in the friction term is not read from the LMC's potential, because the
papers do not agree on which mass goes into Chandrasekhar's formula. Pass the
one your model uses.

## Integrate

Give each body's present position and velocity, and integrate back in time. The
positions are those of the LMC in Vasiliev, Belokurov & Erkal (2021), with the
Milky Way at rest at the origin. The solution is laid out body first, with
positions of shape `(N, time, 3)`, so `soln.ys[0][:, -1]` is every body at the
last time.

=== "Arrays"

    The state is two arrays of shape `(N, 3)`, with rows in the order of the
    bodies, in the field's units (here kpc and kpc/Myr):

    ```pycon
    >>> q0 = jnp.array([[0.0, 0, 0], [-0.6, -41.3, -27.1]])
    >>> p0 = jnp.array([[0.0, 0, 0], [-0.065351, -0.218656, 0.211292]])
    >>> soln = gi.solve(gi.IVP(field, (q0, p0), 0.0, -3000.0))
    >>> soln.ys[0][:, -1].round(1)
    Array([[  35.6,   73.3, -148.1],
           [  63. ,  436.1,  -34.5]], dtype=float64)
    ```

=== "Quantities"

    A mapping from body name to `(q, p)` can be given in any order:

    ```pycon
    >>> w0 = {
    ...     "mw": (u.Q([0.0, 0, 0], "kpc"), u.Q([0.0, 0, 0], "km/s")),
    ...     "lmc": (u.Q([-0.6, -41.3, -27.1], "kpc"), u.Q([-63.9, -213.8, 206.6], "km/s")),
    ... }
    >>> soln = gi.solve(gi.IVP(field, w0, u.Q(0, "Gyr"), u.Q(-3, "Gyr")))
    >>> soln.ys[0][:, -1].round(1)
    Array([[  35.6,   73.3, -148.1],
           [  63. ,  436.1,  -34.5]], dtype=float64)
    ```

=== "Coordinates"

    Each body can also be a `galax.coordinates.PhaseSpacePosition`:

    ```pycon
    >>> w0 = {
    ...     "mw": gc.PhaseSpacePosition(q=u.Q([0.0, 0, 0], "kpc"), p=u.Q([0.0, 0, 0], "km/s")),
    ...     "lmc": gc.PhaseSpacePosition(
    ...         q=u.Q([-0.6, -41.3, -27.1], "kpc"), p=u.Q([-63.9, -213.8, 206.6], "km/s")
    ...     ),
    ... }
    >>> soln = gi.solve(gi.IVP(field, w0, u.Q(0, "Gyr"), u.Q(-3, "Gyr")))
    >>> soln.ys[0][:, -1].round(1)
    Array([[  35.6,   73.3, -148.1],
           [  63. ,  436.1,  -34.5]], dtype=float64)
    ```

The Milky Way moves too, pulled by the LMC, so its path is part of the solution.
It starts at rest here, so its path also carries the pair's overall drift in
this frame.

The friction depends on velocity, so the field has no position-velocity split
and does not run with `galax.integrate.Leapfrog`. Use an ordinary ODE solver,
such as the default of `galax.integrate.solve`.

## Choose who feels whom

By default every body feels every other. Pass `feels` to choose. In the
restricted runs of Vasiliev, Belokurov & Erkal (2021, Section 3.3), Sgr feels
the Milky Way and the LMC, and neither of them feels Sgr:

```pycon
>>> sgr = gp.PlummerPotential(m_tot=u.Q(4e8, "Msun"), r_s=u.Q(1.5, "kpc"), units="galactic")
>>> field3 = gn.RigidBodyField(
...     {"mw": mw, "lmc": lmc, "sgr": sgr},
...     feels={"mw": ("lmc",), "lmc": ("mw",), "sgr": ("mw", "lmc")},
...     forces=(fric,),
... )
>>> field3.feels
((1,), (0,), (0, 1))
```

Every body must be in `feels`, and a body left out raises `ValueError`. Write
`"name": ()` for a body that feels no gravity.

## Choose the Coulomb logarithm

`coulomb_log` is a number or a function of the separation $r$ between the
satellite and the host, in the field's length unit.
`galax.orbits.dynamical_friction` has the forms that the LMC papers use:

| Paper                                   | `coulomb_log`                                  |
| --------------------------------------- | ---------------------------------------------- |
| Vasiliev, Belokurov & Erkal (2021)      | `3.0`                                          |
| Correa Magnus & Vasiliev (2022)         | `log_ratio` with $b_\mathrm{min} = 2 r_s$      |
| Agama's `example_lmc_mw_interaction.py` | `sqrt_log_ratio` with $b_\mathrm{min} = 2 r_s$ |
| Jethwa, Erkal & Belokurov (2016)        | `log_ratio` with `jethwa2016_b_min(r_s)`       |

Here $r_s$ is the satellite's scale radius. Bind $b_\mathrm{min}$ as an array
with `equinox.Partial`. Then it is a leaf of the field, and
`equinox.filter_grad` of a function that takes the field gives its derivative. A
Python float bound there gets no derivative.
[Take gradients and batch](#take-gradients-and-batch) says which adjoint makes a
reverse-mode gradient faster.

```pycon
>>> lnl = eqx.Partial(df.sqrt_log_ratio, b_min=jnp.asarray(20.0))  # 2 r_s, in kpc
>>> lnl(50.0)
Array(0.95723076, dtype=float64, weak_type=True)
```

## Choose the velocity dispersion

`velocity_dispersion` is a number, a Quantity, or a function of $r$ that returns
the host's one-dimensional dispersion in the field's speed unit.
`zentner_bullock2003_sigma` is the fit of Zentner & Bullock (2003) for an NFW
halo, which Jethwa, Erkal & Belokurov (2016) use. Bind its `r_s` and `v_max`
with `equinox.Partial`.

For the dispersion of a halo in its galaxy's potential, solve the spherical
Jeans equation once on a grid with `galax.df.radial_velocity_dispersion` and use
a spline. Here the tracer is the Milky Way's halo and the potential is the whole
Milky Way. The spline is in $\ln r$, and binding it with `equinox.Partial` keeps
its arrays in the field:

```pycon
>>> import interpax
>>> import galax.df as gdf
>>> r = jnp.geomspace(1.0, 1000.0, 64)
>>> halo = gdf.SphericalTracer(mw["halo"])
>>> sigma_r = gdf.radial_velocity_dispersion(mw, halo, r, 0.0)
>>> sigma = interpax.Interpolator1D(jnp.log(r), sigma_r, method="cubic2")
>>> fric_jeans = gn.ChandrasekharFriction(
...     "lmc",
...     "mw",
...     mass=u.Q(1.5e11, "Msun"),
...     coulomb_log=lnl,
...     velocity_dispersion=eqx.Partial(lambda s, r: s(jnp.log(r)), sigma),
... )
>>> u.Q(fric_jeans.velocity_dispersion(50.0), "kpc/Myr").uconvert("km/s").round(1)
Q(112.7, 'km / s')
```

This dispersion assumes an isotropic halo, and it treats the Milky Way's
potential as spherical by evaluating it along the $x$ axis. Chandrasekhar's
formula also assumes that the host's velocities are Maxwellian. Outside the grid
the spline gives NaN, so make the grid span every separation the bodies reach.

The figure compares the LMC's distance from the Milky Way's centre without
friction, with the constant choices above, and with the Jeans spline and
`sqrt_log_ratio`.

```python exec="on" html="on" session="rigid-bodies"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import io

    import equinox as eqx
    import interpax
    import jax.numpy as jnp
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    import unxt as u
    import galax.df as gdf
    import galax.integrate as gi
    import galax.nbody as gn
    import galax.orbits.dynamical_friction as df
    import galax.potential as gp

    mw = gp.MilkyWayPotential(units="galactic")
    lmc = gp.NFWPotential(m=u.Q(1e11, "Msun"), r_s=u.Q(10, "kpc"), units="galactic")
    r = jnp.geomspace(1.0, 1000.0, 64)
    halo = gdf.SphericalTracer(mw["halo"])
    sigma_r = gdf.radial_velocity_dispersion(mw, halo, r, 0.0)
    sigma = interpax.Interpolator1D(jnp.log(r), sigma_r, method="cubic2")
    mass = u.Q(1.5e11, "Msun")
    frictions = {
        "no friction": (),
        r"$\ln\Lambda = 3$, $\sigma = 120$ km/s": (
            gn.ChandrasekharFriction(
                "lmc",
                "mw",
                mass=mass,
                coulomb_log=3.0,
                velocity_dispersion=u.Q(120, "km/s"),
            ),
        ),
        r"$\sqrt{\ln(r / 20\,\mathrm{kpc})}$, Jeans $\sigma$": (
            gn.ChandrasekharFriction(
                "lmc",
                "mw",
                mass=mass,
                coulomb_log=eqx.Partial(df.sqrt_log_ratio, b_min=jnp.asarray(20.0)),
                velocity_dispersion=eqx.Partial(lambda s, r: s(jnp.log(r)), sigma),
            ),
        ),
    }
    w0 = {
        "mw": (u.Q([0.0, 0, 0], "kpc"), u.Q([0.0, 0, 0], "km/s")),
        "lmc": (u.Q([-0.6, -41.3, -27.1], "kpc"), u.Q([-63.9, -213.8, 206.6], "km/s")),
    }
    ts = u.Q(jnp.linspace(0, -4, 401), "Gyr")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for label, fric in frictions.items():
        field = gn.RigidBodyField({"mw": mw, "lmc": lmc}, forces=fric)
        soln = gi.solve(gi.IVP(field, w0, ts[0], ts[-1]), saveat=ts)
        q = soln.ys[0]
        ax.plot(
            ts.ustrip("Gyr"),
            jnp.linalg.vector_norm(q[1] - q[0], axis=-1),
            label=label,
        )
    ax.set_xlabel("time [Gyr]")
    ax.set_ylabel("LMC distance from the MW centre [kpc]")
    ax.legend(frameon=False)
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

## Let the mass change with time

The mass can be any `galax.potential.params` parameter. To make the friction
follow the same mass as the potential, pass one parameter object to both. Here a
satellite's mass drops at two times:

```pycon
>>> m_sgr = gp.params.PiecewiseConstant(
...     edges=u.Q([-3.0, -2.0, -1.0, 0.0], "Gyr"), values=u.Q([1.2e9, 8e8, 4e8], "Msun")
... )
>>> sgr = gp.PlummerPotential(m_tot=m_sgr, r_s=u.Q(1.5, "kpc"), units="galactic")
>>> fric_sgr = gn.ChandrasekharFriction(
...     "sgr", "mw", mass=m_sgr, coulomb_log=3.0, velocity_dispersion=u.Q(120, "km/s")
... )
```

An adaptive solver steps more smoothly over the jumps if you give their times to
the step-size controller, for example
`diffrax.ClipStepSizeController(diffrax.PIDController(rtol=1e-8, atol=1e-8), jump_ts=[-2000.0, -1000.0])`
in Myr. Autodiff returns zero for derivatives with respect to the times of the
jumps, but the orbit does change when a jump moves. If you need those
derivatives, build the mass from a smooth step such as
`galax.potential.params.LogisticRamp` instead.

## Add another force

`forces` takes any force, not only friction: an `equinox.Module` with static
`target` and `source` names and an `acceleration` method, called as described in
the [reference](../reference/api/nbody/rigid-body-field.md). Here is a drag on
the LMC that is proportional to its velocity relative to the Milky Way:

```pycon
>>> class Drag(eqx.Module):
...     target: str = eqx.field(static=True)
...     source: str = eqx.field(static=True)
...     rate: float  # in 1/Myr
...     def acceleration(self, t, dx, dv, potential, /):
...         return -self.rate * dv
...
>>> drag = Drag("lmc", "mw", 1e-3)
>>> with_drag = gn.RigidBodyField({"mw": mw, "lmc": lmc}, forces=(fric, drag))
>>> (with_drag.acceleration(0.0, q0, p0) - field.acceleration(0.0, q0, p0))[1]
Array([ 6.53510e-05,  2.18656e-04, -2.11292e-04], dtype=float64)
```

## Take gradients and batch

The field is differentiable with respect to the masses, the parameters bound
into the Coulomb logarithm and the dispersion, and the initial conditions.
`jax.jacfwd` and `jax.grad` both work through `galax.integrate.solve`. For
speed, pass the `adjoint` that is made for one of them: `diffrax.ForwardMode()`
for `jax.jacfwd`, or `diffrax.RecursiveCheckpointAdjoint()` for `jax.grad`:

```pycon
>>> def lmc_distance(m_lmc):
...     f = gn.ChandrasekharFriction(
...         "lmc", "mw", mass=m_lmc, coulomb_log=3.0, velocity_dispersion=u.Q(120, "km/s")
...     )
...     field = gn.RigidBodyField({"mw": mw, "lmc": lmc}, forces=(f,))
...     problem = gi.IVP(field, (q0, p0), 0.0, -3000.0)
...     q = gi.solve(problem, adjoint=dfx.ForwardMode()).ys[0][:, -1]
...     return jnp.linalg.vector_norm(q[1] - q[0])
...
>>> (jax.jacfwd(lmc_distance)(1.5e11) * 1e11).round(0)
Array(181., dtype=float64)
```

With more mass the friction is stronger. Integrated back in time it speeds the
LMC up, so 3 Gyr ago the LMC was further from the Milky Way, here by about 180
kpc per $10^{11}\,M_\odot$.

`jax.vmap` evaluates several masses in one call:

```pycon
>>> jax.vmap(lmc_distance)(jnp.array([1e11, 1.5e11, 2e11])).round(0)
Array([277., 381., 462.], dtype=float64)
```

For several initial conditions, `jax.vmap` the solve in the same way. The field
takes one state of shape `(N, 3)` at a time and raises on a batched one.
