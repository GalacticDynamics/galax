---
description:
  Build a Milky Way model with a rotating bar, integrate an orbit near
  corotation, and check its Jacobi integral.
---

# An orbit in a rotating bar

Many disk galaxies, the Milky Way among them, have a bar at their center. In
this tutorial we build a Milky Way model whose bar turns as a solid body at a
fixed angular speed, its pattern speed. We then integrate the orbit of a star
that goes around at about the bar's pattern speed. The star's energy changes as
the bar pulls on it, so we check a different quantity, the Jacobi integral,
which stays constant.

The examples switch on 64-bit floats, which
[Precision](../explanation/precision.md) explains. We start with the imports:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import coordinax as cx
>>> import dataclassish
>>> import galax.coordinates as gc
>>> import galax.orbits as go
>>> import galax.potential as gp
```

## Build a barred Milky Way

We use the bar model of [Long & Murali (1992)](https://doi.org/10.1086/171764),
`galax.potential.LongMuraliBarPotential`, with a mass of $10^{10}\,M_\odot$, a
half-length of 4 kpc, and its long axis at 25° from the $x$ axis. The rest of
the model comes from `galax.potential.MilkyWayPotential2022`: its dark-matter
halo, its nucleus, and its disk with the mass lowered to
$4.1 \times 10^{10}\,M_\odot$. The bar takes the place of the bulge. Passing
`disk={"m_tot": ...}` to `galax.potential.MilkyWayPotential2022` builds the
model with that disk parameter changed. `lighter["disk"]` picks out one part of
the model by name, and `galax.potential.CompositePotential` puts the parts
together.

```pycon
>>> mw = gp.MilkyWayPotential2022()
>>> lighter = gp.MilkyWayPotential2022(disk={"m_tot": u.Q(4.1e10, "Msun")})
>>> bar = gp.LongMuraliBarPotential(
...     m_tot=u.Q(1e10, "Msun"),
...     a=u.Q(4.0, "kpc"),
...     b=u.Q(0.8, "kpc"),
...     c=u.Q(0.25, "kpc"),
...     alpha=u.Q(25.0, "deg"),
...     units="galactic",
... )
>>> barred = gp.CompositePotential(
...     bar=bar,
...     disk=lighter["disk"],
...     halo=lighter["halo"],
...     nucleus=lighter["nucleus"],
... )
```

With the lighter disk, the circular velocity at 8 kpc is close to that of
`galax.potential.MilkyWayPotential2022`:

=== "Arrays"

    ```pycon
    >>> x = jnp.array([8.0, 0, 0])
    >>> u.Q(mw.local_circular_velocity(x, 0.0), "kpc/Myr").uconvert("km/s").round()
    Q(230., 'km / s')
    >>> u.Q(barred.local_circular_velocity(x, 0.0), "kpc/Myr").uconvert("km/s").round()
    Q(230., 'km / s')
    ```

=== "Quantities"

    ```pycon
    >>> x = u.Q([8.0, 0, 0], "kpc")
    >>> mw.local_circular_velocity(x, u.Q(0.0, "Myr")).uconvert("km/s").round()
    Q(230., 'km / s')
    >>> barred.local_circular_velocity(x, u.Q(0.0, "Myr")).uconvert("km/s").round()
    Q(230., 'km / s')
    ```

=== "Coordinates"

    ```pycon
    >>> x = cx.CartesianPos3D.from_([8.0, 0, 0], "kpc")
    >>> mw.local_circular_velocity(x, u.Q(0.0, "Myr")).uconvert("km/s").round()
    Q(230., 'km / s')
    >>> barred.local_circular_velocity(x, u.Q(0.0, "Myr")).uconvert("km/s").round()
    Q(230., 'km / s')
    ```

Here are the contours of the potential in the $z = 0$ plane. The bar stretches
them along its long axis near the center:

<!-- skip: start -->

```pycon
>>> grid = u.Q(jnp.linspace(-5, 5, 128), "kpc")
>>> fig = barred.plot.potential_contours(grid=(grid, grid, 0), levels=20, filled=False)
>>> fig.axes[0].set_aspect("equal")
```

<!-- skip: end -->

```python exec="on" html="on" session="rotating-bar"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import io

    import dataclassish
    import jax.numpy as jnp
    import matplotlib

    matplotlib.use("agg")

    import matplotlib.pyplot as plt
    import unxt as u
    import galax.orbits as go
    import galax.potential as gp

    lighter = gp.MilkyWayPotential2022(disk={"m_tot": u.Q(4.1e10, "Msun")})
    bar = gp.LongMuraliBarPotential(
        m_tot=u.Q(1e10, "Msun"),
        a=u.Q(4.0, "kpc"),
        b=u.Q(0.8, "kpc"),
        c=u.Q(0.25, "kpc"),
        alpha=u.Q(25.0, "deg"),
        units="galactic",
    )
    barred = gp.CompositePotential(
        bar=bar,
        disk=lighter["disk"],
        halo=lighter["halo"],
        nucleus=lighter["nucleus"],
    )

    grid = u.Q(jnp.linspace(-5, 5, 128), "kpc")
    fig, ax = plt.subplots(figsize=(5, 5))
    barred.plot.potential_contours(grid=(grid, grid, 0), levels=20, filled=False, ax=ax)
    ax.set(xlabel="x [kpc]", ylabel="y [kpc]", aspect="equal")
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

## Make the bar turn

The bar angle `alpha` is a parameter, and a parameter can depend on time. A bar
with pattern speed $\Omega_b$ has the angle $\alpha(t) = \alpha_0 + \Omega_b t$,
a straight line in time, so `galax.potential.params.Linear` builds it. Its slope
must be an angle per unit time. `galax.potential.params.Linear` refuses a plain
frequency such as km/s/kpc
([How to give a potential time-dependent parameters](../how-to/time-dependent-parameters.md#linear-in-time-integrated-rates-and-ramps)).
So we multiply $\Omega_b$ by one radian. The `point_value` is the angle at
$t = 0$, $\alpha_0 = 25°$. We take $\Omega_b = 30$ km/s/kpc.
`dataclassish.replace` copies an object with the fields we give changed, so it
gives the bar this angle:

```pycon
>>> Omega = u.Q(30.0, "km/(s kpc)").uconvert("1/Myr")
>>> angle = gp.params.Linear(slope=Omega * u.Q(1.0, "rad"), point_value=u.Q(25.0, "deg"))
>>> rotating = dataclassish.replace(barred, bar=dataclassish.replace(bar, alpha=angle))
>>> rotating["bar"].alpha(u.Q(20.0, "Myr")).uconvert("deg").round(1)
Q(60.2, 'deg')
```

After 20 Myr the bar has turned by 35°. The contours at three times show it
turning counterclockwise:

<!-- skip: start -->

```pycon
>>> import matplotlib.pyplot as plt
>>> fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
>>> for ax, time in zip(axes, [0.0, 10.0, 20.0]):
...     fig = rotating.plot.potential_contours(
...         grid=(grid, grid, 0), t=u.Q(time, "Myr"), levels=20, filled=False, ax=ax
...     )
...     ax.set_aspect("equal")
...
```

<!-- skip: end -->

```python exec="on" html="on" session="rotating-bar"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    Omega = u.Q(30.0, "km/(s kpc)").uconvert("1/Myr")
    angle = gp.params.Linear(
        slope=Omega * u.Q(1.0, "rad"), point_value=u.Q(25.0, "deg")
    )
    rotating = dataclassish.replace(barred, bar=dataclassish.replace(bar, alpha=angle))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    for ax, time in zip(axes, [0.0, 10.0, 20.0]):
        rotating.plot.potential_contours(
            grid=(grid, grid, 0), t=u.Q(time, "Myr"), levels=20, filled=False, ax=ax
        )
        ax.set(title=f"t = {time:.0f} Myr", xlabel="x [kpc]", aspect="equal")
    axes[0].set_ylabel("y [kpc]")
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

## Find the corotation radius

At the corotation radius, a circular orbit goes around at the bar's pattern
speed: $v_c(r) / r = \Omega_b$. We find that radius with the root finder
`scipy.optimize.brentq`, using the method
`galax.potential.AbstractPotential.local_circular_velocity` along the $x$ axis
of the barred model at $t = 0$:

=== "Arrays"

    ```pycon
    >>> def circular_angular_speed(r):
    ...     vc = barred.local_circular_velocity(jnp.array([r, 0, 0]), 0.0)
    ...     return float(vc / r)
    ...
    ```

=== "Quantities"

    ```pycon
    >>> def circular_angular_speed(r):
    ...     vc = barred.local_circular_velocity(u.Q([r, 0, 0], "kpc"), u.Q(0.0, "Myr"))
    ...     return float((vc / u.Q(r, "kpc")).ustrip("1/Myr"))
    ...
    ```

=== "Coordinates"

    ```pycon
    >>> def circular_angular_speed(r):
    ...     x = cx.CartesianPos3D.from_([r, 0, 0], "kpc")
    ...     vc = barred.local_circular_velocity(x, u.Q(0.0, "Myr"))
    ...     return float((vc / u.Q(r, "kpc")).ustrip("1/Myr"))
    ...
    ```

Each tab defines the same function. The root finder calls it, searching between
1 and 20 kpc:

```pycon
>>> from scipy.optimize import brentq
>>> r_cr = brentq(
...     lambda r: circular_angular_speed(r) - float(Omega.ustrip("1/Myr")), 1.0, 20.0
... )
>>> round(r_cr, 2)
7.69
```

## Integrate the orbit

The star starts at the corotation radius on the $x$ axis, moving in the $y$
direction at the circular velocity there, $\Omega_b\, r_{\rm cr}$. We integrate
its orbit for 5 Gyr in the `rotating` model and save its phase-space position
every Myr. The Jacobi integral below is a strict test of the integration, so we
give `galax.orbits.OrbitSolver` a `diffrax.PIDController` with tighter
tolerances than its defaults:

```pycon
>>> import diffrax as dfx
>>> solver = go.OrbitSolver(stepsize_controller=dfx.PIDController(rtol=1e-12, atol=1e-12))
```

=== "Arrays"

    ```pycon
    >>> v_cr = float(Omega.ustrip("1/Myr")) * r_cr  # kpc/Myr
    >>> w0 = (jnp.array([r_cr, 0, 0]), jnp.array([0, v_cr, 0]))
    >>> t = jnp.linspace(0.0, 5_000.0, 5_001)
    >>> orbit = go.compute_orbit(rotating, w0, t, solver=solver)
    ```

=== "Quantities"

    ```pycon
    >>> v_cr = (Omega * u.Q(r_cr, "kpc")).ustrip("km/s")
    >>> w0 = (u.Q([r_cr, 0, 0], "kpc"), u.Q([0, v_cr, 0], "km/s"))
    >>> t = u.Q(jnp.linspace(0.0, 5_000.0, 5_001), "Myr")
    >>> orbit = go.compute_orbit(rotating, w0, t, solver=solver)
    ```

=== "Coordinates"

    ```pycon
    >>> v_cr = (Omega * u.Q(r_cr, "kpc")).ustrip("km/s")
    >>> w0 = gc.PhaseSpacePosition(
    ...     q=cx.CartesianPos3D.from_([r_cr, 0, 0], "kpc"),
    ...     p=cx.CartesianVel3D.from_([0, v_cr, 0], "km/s"),
    ... )
    >>> t = u.Q(jnp.linspace(0.0, 5_000.0, 5_001), "Myr")
    >>> orbit = go.compute_orbit(rotating, w0, t, solver=solver)
    ```

The orbit holds the star's saved positions, `orbit.q`, and times, `orbit.t`.
[What an orbit holds](../explanation/what-an-orbit-holds.md#what-an-orbit-stores)
lists what else an orbit stores. The positions are in the inertial frame, the
frame in which the bar turns. There, the star goes around the center many times,
and its distance from the center wanders between about 6.4 and 8.9 kpc:

```pycon
>>> r = orbit.q.norm()
>>> r.min().round(1), r.max().round(1)
(Q(6.4, 'kpc'), Q(8.9, 'kpc'))
```

Here is the orbit seen from above:

<!-- skip: start -->

```pycon
>>> ax = orbit.plot(x="x", y="y", lw=0.3)
>>> ax.set_aspect("equal")
```

<!-- skip: end -->

```python exec="on" html="on" session="rotating-bar"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import diffrax as dfx
    from scipy.optimize import brentq

    def circular_angular_speed(r):
        vc = barred.local_circular_velocity(u.Q([r, 0, 0], "kpc"), u.Q(0.0, "Myr"))
        return float((vc / u.Q(r, "kpc")).ustrip("1/Myr"))

    r_cr = brentq(
        lambda r: circular_angular_speed(r) - float(Omega.ustrip("1/Myr")), 1.0, 20.0
    )
    v_cr = (Omega * u.Q(r_cr, "kpc")).ustrip("km/s")
    w0 = (u.Q([r_cr, 0, 0], "kpc"), u.Q([0, v_cr, 0], "km/s"))
    t = u.Q(jnp.linspace(0.0, 5_000.0, 5_001), "Myr")
    solver = go.OrbitSolver(
        stepsize_controller=dfx.PIDController(rtol=1e-12, atol=1e-12)
    )
    orbit = go.compute_orbit(rotating, w0, t, solver=solver)

    ax = orbit.plot(x="x", y="y", lw=0.3)
    ax.set_aspect("equal")
    buffer = io.StringIO()
    ax.figure.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

## Look at the orbit in the rotating frame

The rotating frame turns with the bar. A point $(x, y)$ of the inertial frame is
at $(x', y')$ in the rotating frame, where

$$
x' = x \cos\Omega_b t + y \sin\Omega_b t, \qquad
y' = -x \sin\Omega_b t + y \cos\Omega_b t .
$$

In the code, `phi` is the angle $\Omega_b t$, and `x_rot`, `y_rot` are $x'$,
$y'$:

```pycon
>>> phi = (Omega * orbit.t).ustrip("")
>>> x_rot = orbit.q.x * jnp.cos(phi) + orbit.q.y * jnp.sin(phi)
>>> y_rot = -orbit.q.x * jnp.sin(phi) + orbit.q.y * jnp.cos(phi)
```

In this frame the bar stands still, with its long axis at 25° from the $x'$
axis. The star stays on one side of the center. It moves back and forth along a
banana-shaped path around a Lagrange point. A Lagrange point is a place where
the gravity of the model and the centrifugal force of the rotating frame
balance, so a star there stays still in this frame. Two of them lie near
corotation at right angles to the bar (Binney & Tremaine 2008, section 3.3.2).
In the figure, the orange path wraps around the one below and to the right of
the center, near $(x', y') = (3.2, -6.9)$ kpc:

<!-- skip: start -->

```pycon
>>> fig, ax = plt.subplots(figsize=(5, 5))
>>> grid = u.Q(jnp.linspace(-10, 10, 128), "kpc")
>>> fig = barred.plot.potential_contours(
...     grid=(grid, grid, 0), levels=20, filled=False, ax=ax, cmap="Greys"
... )
>>> lines = ax.plot(x_rot.ustrip("kpc"), y_rot.ustrip("kpc"), lw=1, color="C1")
>>> ax.set_aspect("equal")
```

<!-- skip: end -->

```python exec="on" html="on" session="rotating-bar"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    phi = (Omega * orbit.t).ustrip("")
    x_rot = orbit.q.x * jnp.cos(phi) + orbit.q.y * jnp.sin(phi)
    y_rot = -orbit.q.x * jnp.sin(phi) + orbit.q.y * jnp.cos(phi)

    fig, ax = plt.subplots(figsize=(5, 5))
    grid = u.Q(jnp.linspace(-10, 10, 128), "kpc")
    barred.plot.potential_contours(
        grid=(grid, grid, 0), levels=20, filled=False, ax=ax, cmap="Greys"
    )
    ax.plot(x_rot.ustrip("kpc"), y_rot.ustrip("kpc"), lw=1, color="C1")
    ax.set(xlabel="x' [kpc]", ylabel="y' [kpc]", aspect="equal")
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

## Check the Jacobi integral

The bar does work on the star, so the star's energy per unit mass, $E$, changes
along the orbit. In a potential that turns at a constant pattern speed about the
$z$ axis, the Jacobi integral

$$
E_J = E - \Omega_b L_z
$$

stays constant instead, where $L_z = x v_y - y v_x$ is the star's angular
momentum per unit mass about the $z$ axis (Binney & Tremaine 2008, section
3.3.2). We compute $E$ and $L_z$ from the orbit with
`galax.potential.total_energy` and `galax.orbits.specific_angular_momentum`:

```pycon
>>> E = gp.total_energy(rotating, orbit)
>>> Lz = go.specific_angular_momentum(orbit).z
>>> E_J = E - Omega * Lz
```

The energy changes by more than 5 percent over the 5 Gyr, while the Jacobi
integral changes by less than one part in $10^{10}$:

```pycon
>>> dE = (E / E[0] - 1).ustrip("")
>>> dE_J = (E_J / E_J[0] - 1).ustrip("")
>>> bool(jnp.max(jnp.abs(dE)) > 0.05)
True
>>> bool(jnp.max(jnp.abs(dE_J)) < 1e-10)
True
```

Here are both changes over time:

<!-- skip: start -->

```pycon
>>> fig, ax = plt.subplots(figsize=(6, 4))
>>> lines = ax.semilogy(orbit.t.ustrip("Gyr")[1:], jnp.abs(dE)[1:], label="$E$")
>>> lines = ax.semilogy(orbit.t.ustrip("Gyr")[1:], jnp.abs(dE_J)[1:], label="$E_J$")
>>> legend = ax.legend()
```

<!-- skip: end -->

```python exec="on" html="on" session="rotating-bar"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    E = gp.total_energy(rotating, orbit)
    Lz = go.specific_angular_momentum(orbit).z
    E_J = E - Omega * Lz
    dE = (E / E[0] - 1).ustrip("")
    dE_J = (E_J / E_J[0] - 1).ustrip("")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(orbit.t.ustrip("Gyr")[1:], jnp.abs(dE)[1:], label="$E$")
    ax.semilogy(orbit.t.ustrip("Gyr")[1:], jnp.abs(dE_J)[1:], label="$E_J$")
    ax.set(xlabel="t [Gyr]", ylabel="fractional change")
    ax.legend()
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

## Where to go from here

- [How to give a potential time-dependent parameters](../how-to/time-dependent-parameters.md)
  covers the other ways a parameter can change with time.
- [Integrating fields](integrate-a-field.md) integrates any vector field, from
  exponential decay to an orbit.
