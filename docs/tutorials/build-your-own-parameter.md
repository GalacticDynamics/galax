---
description:
  Build a halo whose mass grows, first from a function and then as a class of
  your own, and watch a star's orbit shrink in it.
---

# Build your own parameter

Every parameter of a `galax` potential is a function of time. `galax` has
[built-in parameters](../how-to/time-dependent-parameters.md#linear-in-time-integrated-rates-and-ramps)
for a few common shapes, and for anything else you build your own. There are two
ways to do that: pass a function to `galax.potential.params.Custom`, or write a
subclass of `galax.potential.params.AbstractParameter`.

In this tutorial we do both for one story: a dark-matter halo that grows by
accretion. We put a star on a circular orbit in the halo, let the halo grow, and
watch the orbit shrink. Then we let the halo grow quickly instead of slowly, and
see what that does to the orbit.

The examples turn on 64-bit floats, which
[Precision](../explanation/precision.md) explains. We start with the imports:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import quaxed.numpy as jnp
>>> import unxt as u
>>> import coordinax as cx
>>> import galax.coordinates as gc
>>> import galax.orbits as go
>>> import galax.potential as gp
```

`quaxed.numpy` is `jax.numpy` for arrays that carry units, so `jnp.exp` works on
a dimensionless quantity such as a ratio of two times.

## The growth law

We give the halo a mass that starts at $M_\mathrm{start}$ and approaches
$M_\mathrm{end}$, with a time scale $t_\mathrm{grow}$:

$$
M(t) = M_\mathrm{end} - (M_\mathrm{end} - M_\mathrm{start})\, e^{-t / t_\mathrm{grow}}.
$$

This is a simple shape for the lesson, not a fit to simulated halos. We take
$M_\mathrm{start} = 5 \times 10^{11}\,M_\odot$,
$M_\mathrm{end} = 10^{12}\,M_\odot$ and $t_\mathrm{grow} = 2$ Gyr, so the halo
doubles its mass over several Gyr.

## A function in `Custom`

The first route is to write the law as a function. It takes the time first, and
then the data it needs:

```pycon
>>> def growing(t, m_start, m_end, t_grow):
...     return m_end - (m_end - m_start) * jnp.exp(-t / t_grow)
...
```

`galax.potential.params.Custom` turns it into a parameter. The data goes in
`args`, in the order the function takes it after `t`:

```pycon
>>> mass = gp.params.Custom(
...     func=growing, args=(u.Q(5e11, "Msun"), u.Q(1e12, "Msun"), u.Q(2.0, "Gyr"))
... )
```

The parameter is called with a time:

```pycon
>>> mass(u.Q(0.0, "Gyr"))
Q(5.e+11, 'solMass')
>>> mass(u.Q(2.0, "Gyr"))
Q(8.16060279e+11, 'solMass')
```

We could have written the three numbers into the body of `growing` and left
`args` empty, and the parameter would give the same values. We pass them in
`args` because `Custom` keeps the function as a static field and the contents of
`args` as data. JAX traces data, so you can rebuild the parameter with new
numbers without recompiling, save it with the potential, and differentiate with
respect to it. The how-to guide explains this in
[Why the data goes in `args`](../how-to/time-dependent-parameters.md#why-the-data-goes-in-args).

Here is the mass over the first 6 Gyr:

<!-- skip: start -->

```pycon
>>> import matplotlib.pyplot as plt
>>> ts = u.Q(jnp.linspace(0.0, 6.0, 301), "Gyr")
>>> fig, ax = plt.subplots(figsize=(6, 3.5))
>>> ax.plot(ts.ustrip("Gyr"), mass(ts).ustrip("Msun"))
>>> ax.set(xlabel="t [Gyr]", ylabel=r"$M$ [$M_\odot$]")
```

<!-- skip: end -->

```python exec="on" html="on" session="build-your-own-parameter"
import io

import jax
import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import equinox as eqx
    import quaxed.numpy as jnp
    import unxt as u
    from unxt.quantity import AllowValue

    import galax.orbits as go
    import galax.potential as gp
    from galax.potential.params import AbstractParameter

    def growing(t, m_start, m_end, t_grow):
        return m_end - (m_end - m_start) * jnp.exp(-t / t_grow)

    class GrowingMass(AbstractParameter):
        m_start: u.AbstractQuantity = eqx.field(converter=u.Q.from_)
        m_end: u.AbstractQuantity = eqx.field(converter=u.Q.from_)
        t_grow: u.AbstractQuantity = eqx.field(converter=u.Q.from_)

        def __call__(self, t, *, ustrip=None, **_):
            out = self.m_end - (self.m_end - self.m_start) * jnp.exp(-t / self.t_grow)
            return out if ustrip is None else u.ustrip(AllowValue, ustrip, out)

    mass = gp.params.Custom(
        func=growing,
        args=(u.Q(5e11, "Msun"), u.Q(1e12, "Msun"), u.Q(2.0, "Gyr")),
    )
    fast = GrowingMass(
        m_start=u.Q(5e11, "Msun"), m_end=u.Q(1e12, "Msun"), t_grow=u.Q(50.0, "Myr")
    )

    def hernquist(m_tot):
        return gp.HernquistPotential(
            m_tot=m_tot, r_s=u.Q(10.0, "kpc"), units="galactic"
        )

    static = hernquist(u.Q(5e11, "Msun"))
    x = u.Q([10.0, 0, 0], "kpc")
    vc = static.local_circular_velocity(x, u.Q(0.0, "Myr"))
    w0 = (x, u.Q([0, vc.ustrip("km/s"), 0], "km/s"))
    t = u.Q(jnp.linspace(0.0, 6_000.0, 3_001), "Myr")
    orbit_static = go.compute_orbit(static, w0, t)
    orbit = go.compute_orbit(hernquist(mass), w0, t)
    orbit_fast = go.compute_orbit(hernquist(fast), w0, t)

    t_gyr = np.asarray(t.ustrip("Gyr"))
    m_slow = np.asarray(mass(t).ustrip("Msun"))
    m_fast = np.asarray(fast(t).ustrip("Msun"))
    xy_static = [
        np.asarray(orbit_static.q.x.ustrip("kpc")),
        np.asarray(orbit_static.q.y.ustrip("kpc")),
    ]
    xy = [np.asarray(orbit.q.x.ustrip("kpc")), np.asarray(orbit.q.y.ustrip("kpc"))]
    r_slow = np.asarray(orbit.q.norm().ustrip("kpc"))
    r_fast = np.asarray(orbit_fast.q.norm().ustrip("kpc"))


def show(fig):
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
    plt.close(fig)


fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(t_gyr, m_slow)
ax.set(xlabel="t [Gyr]", ylabel=r"$M$ [$M_\odot$]")
show(fig)
```

## Use it in a halo

The parameter goes into a potential like a fixed mass would. We use a Hernquist
halo with a scale radius of 10 kpc, and build a second halo whose mass stays at
$5 \times 10^{11}\,M_\odot$ to compare against:

```pycon
>>> halo = gp.HernquistPotential(m_tot=mass, r_s=u.Q(10.0, "kpc"), units="galactic")
>>> static = gp.HernquistPotential(
...     m_tot=u.Q(5e11, "Msun"), r_s=u.Q(10.0, "kpc"), units="galactic"
... )
```

The `"galactic"` unit system measures lengths in kpc, times in Myr and masses in
solar masses. The halo now asks the parameter for its mass at whatever time it
is evaluated at:

```pycon
>>> halo.params(u.Q(2.0, "Gyr"), ustrip=False)["m_tot"]
Q(8.16060279e+11, 'solMass')
```

## Integrate an orbit

We start a star at 10 kpc from the center, moving at the circular velocity of
the halo there at $t = 0$, and save its position every 2 Myr for 6 Gyr. We
integrate it in the static halo and in the growing one. As in the other
tutorials, a position can be a plain array in the potential's units, a quantity,
or a `coordinax` vector:

=== "Arrays"

    ```pycon
    >>> x = jnp.array([10.0, 0, 0])
    >>> vc = static.local_circular_velocity(x, 0.0)
    >>> w0 = (x, jnp.array([0, vc, 0]))
    >>> t = jnp.linspace(0.0, 6_000.0, 3_001)
    >>> orbit_static = go.compute_orbit(static, w0, t)
    >>> orbit = go.compute_orbit(halo, w0, t)
    ```

=== "Quantities"

    ```pycon
    >>> x = u.Q([10.0, 0, 0], "kpc")
    >>> vc = static.local_circular_velocity(x, u.Q(0.0, "Myr"))
    >>> w0 = (x, u.Q([0, vc.ustrip("km/s"), 0], "km/s"))
    >>> t = u.Q(jnp.linspace(0.0, 6_000.0, 3_001), "Myr")
    >>> orbit_static = go.compute_orbit(static, w0, t)
    >>> orbit = go.compute_orbit(halo, w0, t)
    ```

=== "Coordinates"

    ```pycon
    >>> x = cx.CartesianPos3D.from_([10.0, 0, 0], "kpc")
    >>> vc = static.local_circular_velocity(x, u.Q(0.0, "Myr"))
    >>> w0 = gc.PhaseSpacePosition(
    ...     q=x, p=cx.CartesianVel3D.from_([0, vc.ustrip("km/s"), 0], "km/s")
    ... )
    >>> t = u.Q(jnp.linspace(0.0, 6_000.0, 3_001), "Myr")
    >>> orbit_static = go.compute_orbit(static, w0, t)
    >>> orbit = go.compute_orbit(halo, w0, t)
    ```

The circular velocity is about 232 km/s, so one turn around the halo takes about
265 Myr:

```pycon
>>> vc = static.local_circular_velocity(u.Q([10.0, 0, 0], "kpc"), u.Q(0.0, "Myr"))
>>> vc.uconvert("km/s").round(1)
Q(231.9, 'km / s')
>>> (2 * jnp.pi * u.Q(10.0, "kpc") / vc).uconvert("Myr").round(0)
Q(265., 'Myr')
```

In the static halo the star stays at 10 kpc. In the growing halo it ends 6 Gyr
later at about 7.2 kpc:

```pycon
>>> orbit_static.q.norm()[-1].round(2)
Q(10., 'kpc')
>>> orbit.q.norm()[-1].round(2)
Q(7.22, 'kpc')
```

The halo is spherical at every moment, so it exerts no torque on the star and
the star's angular momentum stays fixed while the mass grows. A circular orbit
with that angular momentum in a heavier halo has a smaller radius, so the star
moves inward. Seen from above, the orbit in the static halo is the grey circle,
and the orbit in the growing halo spirals in:

<!-- skip: start -->

```pycon
>>> fig, ax = plt.subplots(figsize=(5, 5))
>>> ax = orbit_static.plot(x="x", y="y", ax=ax, color="0.7")
>>> ax = orbit.plot(x="x", y="y", ax=ax, lw=0.5)
>>> ax.set_aspect("equal")
```

<!-- skip: end -->

```python exec="on" html="on" session="build-your-own-parameter"
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(*xy_static, color="0.7", lw=2, label="static halo")
ax.plot(*xy, "C0", lw=0.5, label="growing halo")
ax.set(xlabel="x [kpc]", ylabel="y [kpc]", aspect="equal")
ax.legend(fontsize="small", loc="upper right")
show(fig)
```

## Write it as a class

The second route is to write the parameter as a class. A parameter is an
[`equinox.Module`][equinox.Module] that subclasses
`galax.potential.params.AbstractParameter`. Its fields hold the data, and its
`__call__` method gives the value at a time:

```pycon
>>> import equinox as eqx
>>> from unxt.quantity import AllowValue
>>> from galax.potential.params import AbstractParameter
```

```pycon
>>> class GrowingMass(AbstractParameter):
...     """A mass growing from m_start towards m_end on the time scale t_grow."""
...     m_start: u.AbstractQuantity = eqx.field(converter=u.Q.from_)
...     m_end: u.AbstractQuantity = eqx.field(converter=u.Q.from_)
...     t_grow: u.AbstractQuantity = eqx.field(converter=u.Q.from_)
...     def __call__(self, t, *, ustrip=None, **_):
...         out = self.m_end - (self.m_end - self.m_start) * jnp.exp(-t / self.t_grow)
...         return out if ustrip is None else u.ustrip(AllowValue, ustrip, out)
...
```

The body is the same law as `growing`. The rest is what a potential expects of
any parameter. It calls the parameter with the time as a quantity, and with
`ustrip` set to the unit it wants the value in, such as `Msun` for a mass in the
`"galactic"` unit system. When `ustrip` is a unit, the method returns a plain
number in that unit, and when it is `None`, a quantity. With `AllowValue`,
`u.ustrip` accepts a plain number as well as a quantity, so the same line works
whatever `out` turns out to be. The trailing `**_` accepts any other keyword a
caller passes.

The class gives the same values as the `Custom` parameter:

```pycon
>>> mass_cls = GrowingMass(
...     m_start=u.Q(5e11, "Msun"), m_end=u.Q(1e12, "Msun"), t_grow=u.Q(2.0, "Gyr")
... )
>>> mass_cls(u.Q(2.0, "Gyr"))
Q(8.16060279e+11, 'solMass')
```

and the same orbit:

```pycon
>>> halo_cls = gp.HernquistPotential(m_tot=mass_cls, r_s=u.Q(10.0, "kpc"), units="galactic")
>>> orbit_cls = go.compute_orbit(halo_cls, w0, t)
>>> jnp.abs(orbit_cls.q.norm() - orbit.q.norm()).max()
Q(0., 'kpc')
```

What the class adds is names. The data is in fields you can read by name, where
`Custom` keeps it in a tuple:

```pycon
>>> mass_cls.t_grow
Q(2., 'Gyr')
>>> mass.args[2]
Q(2., 'Gyr')
```

## Grow the halo quickly

The names make variants easy to build and to read. The halo above grows on a
time scale of 2 Gyr, about seven and a half turns of the star's orbit. Here is
the same halo growing over 50 Myr, a fifth of a turn:

```pycon
>>> fast = GrowingMass(
...     m_start=u.Q(5e11, "Msun"), m_end=u.Q(1e12, "Msun"), t_grow=u.Q(50.0, "Myr")
... )
>>> halo_fast = gp.HernquistPotential(m_tot=fast, r_s=u.Q(10.0, "kpc"), units="galactic")
>>> orbit_fast = go.compute_orbit(halo_fast, w0, t)
```

Over the last 0.5 Gyr, the star in the slowly growing halo stays between 7.2 and
7.3 kpc from the center. In the quickly growing halo it swings between 6.2 and
8.5 kpc:

```pycon
>>> late = orbit.t >= u.Q(5.5, "Gyr")
>>> r_slow = orbit.q.norm()[late]
>>> r_slow.min().round(1), r_slow.max().round(1)
(Q(7.2, 'kpc'), Q(7.3, 'kpc'))
>>> r_fast = orbit_fast.q.norm()[late]
>>> r_fast.min().round(1), r_fast.max().round(1)
(Q(6.2, 'kpc'), Q(8.5, 'kpc'))
```

When the mass changes slowly compared with the time a turn takes, the orbit
shrinks and stays nearly circular. When the mass changes within a fraction of a
turn, the star has little time to adjust. It is left moving too slowly for a
circular orbit in the heavier halo, and falls onto an eccentric one. The top
panel shows the two masses, and the bottom panel the star's distance from the
center:

<!-- skip: start -->

```pycon
>>> fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
>>> ax0.plot(t.ustrip("Gyr"), mass_cls(t).ustrip("Msun"), label="t_grow = 2 Gyr")
>>> ax0.plot(t.ustrip("Gyr"), fast(t).ustrip("Msun"), label="t_grow = 50 Myr")
>>> ax1.plot(t.ustrip("Gyr"), orbit.q.norm().ustrip("kpc"))
>>> ax1.plot(t.ustrip("Gyr"), orbit_fast.q.norm().ustrip("kpc"))
```

<!-- skip: end -->

```python exec="on" html="on" session="build-your-own-parameter"
fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
ax0.plot(t_gyr, m_slow, label=r"$t_\mathrm{grow}$ = 2 Gyr")
ax0.plot(t_gyr, m_fast, label=r"$t_\mathrm{grow}$ = 50 Myr")
ax0.set(ylabel=r"$M$ [$M_\odot$]")
ax0.legend(fontsize="small", loc="lower right")
ax1.plot(t_gyr, r_slow, lw=0.8)
ax1.plot(t_gyr, r_fast, lw=0.8)
ax1.set(xlabel="t [Gyr]", ylabel="r [kpc]")
show(fig)
```

## Which route to take

Both routes give a parameter that works in any potential, inside
[`jax.jit`][jax.jit], and under differentiation, because in both the data is
part of the parameter's pytree. Pass a function to `Custom` for a rule you need
once: it is a few lines and needs no class. Write a subclass when the parameter
will be reused, by you or by others, and its data deserves names. A class also
gives you a type to check for with `isinstance`.

## Where to go from here

- [How to give a potential time-dependent parameters](../how-to/time-dependent-parameters.md)
  covers the built-in parameters, `kwargs` in `Custom`, and parameters
  interpolated from a table.
- [Orbits in an NFW halo](orbits-in-an-nfw-halo.md) integrates many orbits at
  once and plots them over the halo's potential.
