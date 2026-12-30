---
description:
  Draw filled or line contours of a potential and of its density in a plane, on
  a new figure or on axes of your own.
---

# How to plot the contours of a potential

This guide draws contour plots of a potential and of its density with the
plotting helpers in
[`galax.potential.plot`](../reference/api/potential/plot.md). Every potential
has them as methods, `pot.plot.potential_contours(...)` and
`pot.plot.density_contours(...)`. The functions
`gp.plot.plot_potential_contours(pot, ...)` and
`gp.plot.plot_density_contours(pot, ...)` do the same thing.

The plots are drawn by the `galax.interop.matplotlib` distribution. Install it
with the `plot-matplotlib` extra, as [How to install galax](install.md) shows.
The examples switch on 64-bit floats, which
[Precision](../explanation/precision.md) explains, and use matplotlib's `agg`
backend, which draws without opening a window:

<!-- skip: start if(not __import__("importlib.metadata").metadata.entry_points(group="galax.potential.interop", name="matplotlib"), reason="needs galax.interop.matplotlib") -->

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import matplotlib
>>> matplotlib.use("agg")
>>> import matplotlib.pyplot as plt
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import galax.potential as gp
```

## Plot the potential in a plane

Pass `grid`, a tuple with one entry for each of $x$, $y$ and $z$. Give a 1D
quantity array of positions for the two axes you want to vary, and a plain
number for the axis you want to hold fixed. This draws the equipotentials of a
Miyamoto–Nagai disk in the plane $z = 0$:

```pycon
>>> pot = gp.MiyamotoNagaiPotential(
...     m_tot=u.Q(6e10, "Msun"), a=u.Q(3.0, "kpc"), b=u.Q(0.3, "kpc"), units="galactic"
... )
>>> x = u.Q(jnp.linspace(-10, 10, 101), "kpc")
>>> fig = pot.plot.potential_contours(grid=(x, x, 0), labels=("x [kpc]", "y [kpc]"))
>>> fig
<Figure size 640x480 with 1 Axes>
```

The helper returns the matplotlib `Figure`. The `labels` set the axis labels;
leave them out for unlabeled axes.

To look at the disk edge-on, vary $x$ and $z$ and hold $y$ fixed:

```pycon
>>> z = u.Q(jnp.linspace(-5, 5, 101), "kpc")
>>> fig = pot.plot.potential_contours(grid=(x, 0, z), labels=("x [kpc]", "z [kpc]"))
```

```python exec="on" html="on" session="plot-contours"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import io
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    import jax.numpy as jnp
    import unxt as u
    import galax.potential as gp

    pot = gp.MiyamotoNagaiPotential(
        m_tot=u.Q(6e10, "Msun"), a=u.Q(3.0, "kpc"), b=u.Q(0.3, "kpc"), units="galactic"
    )
    x = u.Q(jnp.linspace(-10, 10, 101), "kpc")
    z = u.Q(jnp.linspace(-5, 5, 101), "kpc")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    pot.plot.potential_contours(
        grid=(x, x, 0), ax=axes[0], labels=("x [kpc]", "y [kpc]"), levels=20
    )
    pot.plot.potential_contours(
        grid=(x, 0, z), ax=axes[1], labels=("x [kpc]", "z [kpc]"), levels=20
    )
    axes[0].set(aspect="equal", title="z = 0")
    axes[1].set(aspect="equal", title="y = 0")
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

The axes are in the potential's length unit, here kpc for `"galactic"`. The grid
can be in any length unit; it is converted to that one. A fixed value is read in
the potential's length unit too, and has to be a plain number. The contour
values are the potential in the unit system's specific-energy unit, here
kpc²/Myr².

## Plot the density

Call `density_contours` with the same `grid`. To spread the levels over the
orders of magnitude that a density covers, pass a log norm; it goes on to
matplotlib with the other extra keywords:

```pycon
>>> from matplotlib.colors import LogNorm
>>> fig = pot.plot.density_contours(
...     grid=(x, 0, z), norm=LogNorm(), labels=("x [kpc]", "z [kpc]")
... )
```

For a colorbar, take the contour set from the figure's axes:

```pycon
>>> cb = fig.colorbar(fig.axes[0].collections[0], label="density [Msun / kpc3]")
```

```python exec="on" html="on" session="plot-contours"
with jax.enable_x64(True):
    from matplotlib.colors import LogNorm

    fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
    pot.plot.density_contours(
        grid=(x, 0, z), ax=ax, norm=LogNorm(), labels=("x [kpc]", "z [kpc]")
    )
    ax.set(aspect="equal")
    fig.colorbar(ax.collections[0], ax=ax, label="density [M$_\\odot$ / kpc$^3$]")
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

The density is in the unit system's mass-density unit, M☉/kpc³ for `"galactic"`.

## Draw lines instead of filled contours

The contours are filled by default. Pass `filled=False` for lines. Any other
keyword, such as `levels` or `linewidths`, goes to matplotlib's `contour`, or
`contourf` when the contours are filled:

```pycon
>>> fig = pot.plot.potential_contours(
...     grid=(x, x, 0), filled=False, levels=15, linewidths=0.8
... )
```

The color map is `Blues` unless you pass `cmap`. For lines of one color, pass
`cmap=None` with `colors`, since matplotlib does not take both:

```pycon
>>> fig = pot.plot.potential_contours(
...     grid=(x, x, 0), filled=False, levels=15, colors="k", cmap=None
... )
```

## Draw on your own axes

To put the plot in a figure you already have, pass `ax`. The helper draws on
those axes and returns their figure:

```pycon
>>> fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
>>> pot.plot.potential_contours(grid=(x, x, 0), ax=ax1) is fig
True
>>> pot.plot.density_contours(grid=(x, x, 0), ax=ax2) is fig
True
```

Without `ax`, the helper makes a new figure. To set its size or layout, pass
`subplots_kw`, which goes to `plt.subplots`:

```pycon
>>> fig = pot.plot.potential_contours(grid=(x, x, 0), subplots_kw={"figsize": (4, 4)})
>>> fig
<Figure size 400x400 with 1 Axes>
```

## Plot a time-dependent potential

For a potential that changes with time, pass the time as `t`. This Kepler
potential grows in mass:

```pycon
>>> m = gp.params.Linear(slope=u.Q(1e9, "Msun/Gyr"), point_value=u.Q(1e11, "Msun"))
>>> growing = gp.KeplerPotential(m_tot=m, units="galactic")
>>> fig = growing.plot.potential_contours(grid=(x, x, 0), t=u.Q(2.0, "Gyr"))
```

Without `t` the call raises a `TypeError`. You can leave `t` out only for a
static potential, which is then plotted at time 0; see
[`TimeSymmetry`][galax.potential.TimeSymmetry].

## Plot a density profile along one axis

If only one entry of `grid` is an array, `density_contours` draws a line instead
of contours: the density along that axis.

```pycon
>>> fig = pot.plot.density_contours(grid=(x, 0, 0), labels=("x [kpc]",))
>>> fig.axes[0].get_ylabel()
'density [solMass / kpc3]'
```

<!-- skip: end -->

For the full signatures, see
[`plot_potential_contours`][galax.potential.plot.plot_potential_contours] and
[`plot_density_contours`][galax.potential.plot.plot_density_contours].
