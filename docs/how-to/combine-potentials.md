---
description:
  Add potentials into one model, look at its components, start from a Milky Way
  model, and replace or remove one component.
---

# How to combine potentials

A model of a galaxy is usually a sum of parts, such as a disk, a bulge and a
dark matter halo. This guide adds potentials into one
[`CompositePotential`][galax.potential.CompositePotential], starts from the
Milky Way models that `galax` provides, and replaces or removes one component.
The examples switch on 64-bit floats, which
[Precision](../explanation/precision.md) explains.

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import coordinax as cx
>>> from dataclassish import replace
>>> import galax.potential as gp
```

## Combine named components

Make each component, then pass them to `CompositePotential` under the names you
want. All of them must have the same unit system, here `"galactic"`:

```pycon
>>> disk = gp.MiyamotoNagaiPotential(
...     m_tot=u.Q(6e10, "Msun"), a=u.Q(3.0, "kpc"), b=u.Q(0.3, "kpc"), units="galactic"
... )
>>> bulge = gp.HernquistPotential(
...     m_tot=u.Q(1e10, "Msun"), r_s=u.Q(0.7, "kpc"), units="galactic"
... )
>>> halo = gp.NFWPotential(m=u.Q(6e11, "Msun"), r_s=u.Q(16.0, "kpc"), units="galactic")
>>> pot = gp.CompositePotential(disk=disk, bulge=bulge, halo=halo)
```

The result is a potential like any other. Its potential, gradient, density and
Hessian are the sums over the components, and you can pass it to
`galax.orbits.compute_orbit`:

=== "Arrays"

    ```pycon
    >>> x = jnp.array([8.0, 0, 0])
    >>> pot.potential(x, 0.0).round(4)
    Array(-0.1732, dtype=float64)
    ```

    An array is read in the potential's unit system, so this is in kpc²/Myr².

=== "Quantities"

    ```pycon
    >>> x = u.Q([8.0, 0, 0], "kpc")
    >>> pot.potential(x, u.Q(0.0, "Myr")).round(4)
    Q(-0.1732, 'kpc2 / Myr2')
    ```

=== "Coordinates"

    ```pycon
    >>> x = cx.CartesianPos3D.from_([8.0, 0, 0], "kpc")
    >>> pot.potential(x, u.Q(0.0, "Myr")).round(4)
    Q(-0.1732, 'kpc2 / Myr2')
    ```

## Look at one component

A `CompositePotential` works like a dictionary, so its components have names and
you can take one out:

```pycon
>>> list(pot)
['disk', 'bulge', 'halo']
>>> pot["halo"].m
Constant(Q(6.e+11, 'solMass'))
```

Loop over `items()` to see what each component contributes. Here are the
circular velocities at 8 kpc:

```pycon
>>> x, t = u.Q([8.0, 0, 0], "kpc"), u.Q(0.0, "Myr")
>>> def vc(p):
...     return p.local_circular_velocity(x, t).uconvert("km/s").round(1)
...
>>> {name: vc(p) for name, p in pot.items()}
{'disk': Q(159.6, 'km / s'), 'bulge': Q(67.4, 'km / s'), 'halo': Q(152.5, 'km / s')}
>>> vc(pot)
Q(230.9, 'km / s')
```

The forces add, so the squares of the circular velocities add. The plot shows
the components and the total:

```python exec="on" html="on" session="how-to-combine-potentials"
import io

import jax.numpy as jnp
import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt

import unxt as u
import galax.potential as gp

disk = gp.MiyamotoNagaiPotential(
    m_tot=u.Q(6e10, "Msun"), a=u.Q(3.0, "kpc"), b=u.Q(0.3, "kpc"), units="galactic"
)
bulge = gp.HernquistPotential(
    m_tot=u.Q(1e10, "Msun"), r_s=u.Q(0.7, "kpc"), units="galactic"
)
halo = gp.NFWPotential(m=u.Q(6e11, "Msun"), r_s=u.Q(16.0, "kpc"), units="galactic")
pot = gp.CompositePotential(disk=disk, bulge=bulge, halo=halo)

R = jnp.linspace(0.1, 25, 250)
x = u.Q(jnp.stack([R, 0 * R, 0 * R], axis=-1), "kpc")


def vc(p):
    return p.local_circular_velocity(x, u.Q(0.0, "Myr")).ustrip("km/s")


fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
for name, p in pot.items():
    ax.plot(R, vc(p), label=name)
ax.plot(R, vc(pot), color="k", label="total")
ax.set(
    xlabel="R [kpc]", ylabel="circular velocity [km/s]", xlim=(0, 25), ylim=(0, None)
)
fig.legend(loc="outside upper center", ncols=4)
buffer = io.StringIO()
fig.savefig(buffer, format="svg")
plt.close(fig)
print(buffer.getvalue())
```

## Add potentials with `+`

If you do not need the names, add the potentials. Each one gets a random unique
name:

```pycon
>>> total = disk + bulge + halo
>>> type(total).__name__, len(total)
('CompositePotential', 3)
```

Adding two `CompositePotential`s keeps the names of both. If a name is in both,
the component on the right replaces the one on the left, without a warning:

```pycon
>>> one = gp.CompositePotential(halo=halo)
>>> len(one + one)
1
```

The same happens when a Milky Way model, described below, is on the left and a
`CompositePotential` is on the right. So give the components different names
before you add them. To keep a whole model as one component, pass it to
`CompositePotential` under a name of its own:

```pycon
>>> pair = gp.CompositePotential(first=one, second=one)
>>> pair.potential(x, t) / one.potential(x, t)
Q(2., '')
```

`+` raises a `TypeError` if the potential on its left is a transformed one, such
as [`TranslatedPotential`][galax.potential.TranslatedPotential], or a
`galax.potential.ops.TidalExpansion` or
[`FarField`][galax.potential.ops.FarField]. Pass those to `CompositePotential`
instead.

## Start from a Milky Way model

`galax.potential.MilkyWayPotential`, `galax.potential.MilkyWayPotential2022`,
`galax.potential.BovyMWPotential2014` and `galax.potential.LM10Potential` are
ready-made sums. The
[Milky Way models](../reference/api/potential/milky-way-models.md) page lists
them:

```pycon
>>> mw = gp.MilkyWayPotential()
>>> list(mw)
['disk', 'halo', 'bulge', 'nucleus']
```

To change some parameters of a component, pass them as a dictionary under the
component's name. The other parameters keep the model's values:

```pycon
>>> heavy = gp.MilkyWayPotential(halo={"m": u.Q(1e12, "Msun")})
>>> vc(mw), vc(heavy)
(Q(231.8, 'km / s'), Q(268.7, 'km / s'))
```

To add a component, unpack the model into a `CompositePotential` and name the
new one. Here we add a disk of gas:

```pycon
>>> gas = gp.MiyamotoNagaiPotential(
...     m_tot=u.Q(1e10, "Msun"), a=u.Q(7.0, "kpc"), b=u.Q(0.1, "kpc"), units="galactic"
... )
>>> with_gas = gp.CompositePotential({**mw, "gas": gas})
>>> list(with_gas)
['disk', 'halo', 'bulge', 'nucleus', 'gas']
```

[How the Milky Way models were fit](../explanation/how-the-milky-way-models-were-fit.md)
says what the default parameters of the first two models are based on. A model
with a changed component may no longer fit those measurements, so check it
against the data you care about.

## Change, replace or remove a component

Potentials do not change in place. `dataclassish.replace` returns a new one with
some parameters changed. It works on a `CompositePotential` and on the Milky Way
models:

```pycon
>>> light = replace(pot, {"disk": {"m_tot": u.Q(4e10, "Msun")}})
>>> vc(pot), vc(light)
(Q(230.9, 'km / s'), Q(211.7, 'km / s'))
```

On Python 3.13 or later,
[`copy.replace`](https://docs.python.org/3/library/copy.html#copy.replace) from
the standard library does the same for a single potential:

<!-- skip: start if(__import__("sys").version_info < (3, 13), reason="copy.replace needs Python 3.13") -->

```pycon
>>> import copy
>>> copy.replace(pot["halo"], m=u.Q(8e11, "Msun")).m
Constant(Q(8.e+11, 'solMass'))
```

`copy.replace` raises an error on a `CompositePotential` and on a Milky Way
model. Use `dataclassish.replace` for those, or replace the component and build
the model again:

```pycon
>>> light = gp.CompositePotential(
...     {**pot, "disk": copy.replace(pot["disk"], m_tot=u.Q(4e10, "Msun"))}
... )
>>> vc(light)
Q(211.7, 'km / s')
```

<!-- skip: end -->

To swap a component for another potential, unpack the model and give the new
component the old name. Here a
[`LogarithmicPotential`][galax.potential.LogarithmicPotential] takes the place
of the NFW halo:

```pycon
>>> log_halo = gp.LogarithmicPotential(
...     v_c=u.Q(160.0, "km/s"), r_s=u.Q(8.0, "kpc"), units="galactic"
... )
>>> swapped = gp.CompositePotential({**mw, "halo": log_halo})
>>> type(swapped["halo"]).__name__
'LogarithmicPotential'
```

The Milky Way classes themselves accept only the class they were built with, so
`gp.MilkyWayPotential(halo=log_halo)` raises a `TypeError`.

To remove a component, leave it out:

```pycon
>>> no_bulge = gp.CompositePotential({k: p for k, p in mw.items() if k != "bulge"})
>>> list(no_bulge)
['disk', 'halo', 'nucleus']
```

## Combine potentials with different unit systems

`CompositePotential` raises "all potentials must have the same unit system" if
the unit systems differ. Convert a potential with `replace` first. Its
parameters keep their physical values:

```pycon
>>> point = gp.KeplerPotential(m_tot=u.Q(4e6, "Msun"), units="solarsystem")
>>> point = replace(point, units="galactic")
>>> with_point = gp.CompositePotential({**mw, "black hole": point})
```

The forces and the density stay the same. The potential does too, except that a
logarithmic potential, such as `LogarithmicPotential` or the halo of
`LM10Potential`, shifts by a constant when the length unit changes.

`replace` with `units` raises an error on a composite, a transformed potential,
a `TidalExpansion` or a `FarField`. Convert the potentials they are made from
instead.

The Milky Way classes do not check the unit systems, and give wrong values if
they differ. Their default components are in the `"galactic"` system, so leave
out `units=` when you make one of these models, and pass it only `"galactic"`
components. For a Milky Way model in another unit system, convert every
component:

```pycon
>>> mw_solar = gp.CompositePotential(
...     {name: replace(p, units="solarsystem") for name, p in mw.items()}
... )
>>> (mw_solar.potential(x, t) / mw.potential(x, t)).uconvert("").round(6)
Q(1., '')
```

## Compare with gala

- `gala` has `CompositePotential` and `CCompositePotential`. `galax` has one
  class, and it works for every potential.
- `pot["disk"] = disk` adds a component in `gala`. In `galax`, make a new
  potential with `gp.CompositePotential({**pot, "disk": disk})`.
- `pot.replace_units(units)` in `gala` converts the unit system. In `galax`,
  convert each component with `replace(p, units=units)`.
- `+` gives a single potential a random name in both packages. The components of
  a composite on its left keep their names.
