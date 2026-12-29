---
description:
  Run a star in a cluster's own frame, with the host galaxy's pull reduced to
  its tide, and check it against the full calculation.
---

# A star cluster in its host's tide

A star cluster orbits a galaxy. Its stars feel the cluster's own gravity and the
galaxy's gravity. Across the cluster the galaxy's pull is almost the same
everywhere, and the cluster as a whole falls along its orbit under it. What
changes a star's motion relative to the cluster is the small difference between
the pull on the star and the pull on the cluster's centre: the tide.

In this tutorial we will build that tide with
[`galax.potential.ops.TidalExpansion`][galax.potential.ops.TidalExpansion], run
a star in the cluster's own frame, and check the result against the full
calculation in the galaxy's frame. Then we will make the tide more accurate, and
tabulate it.

We start with the imports:

```pycon
>>> import diffrax as dfx
>>> import jax.numpy as jnp
>>> import unxt as u
>>> from plum import convert
>>> import galax.coordinates as gc
>>> import galax.dynamics as gd
>>> import galax.orbits as go
>>> import galax.potential as gp
```

## The host and the cluster's orbit

For the host we use a point mass of $10^{11}\,M_\odot$, so every number below
can be checked by hand. The cluster's centre moves on a circular orbit of radius
10 kpc around it:

```pycon
>>> host = gp.KeplerPotential(m_tot=u.Q(1e11, "Msun"), units="galactic")
>>> G = host.constants["G"].ustrip("kpc3 / (Msun Myr2)")
>>> R = 10.0
>>> v_c = float(jnp.sqrt(G * 1e11 / R))
>>> round(v_c, 4)
0.2121
```

That is 0.21 kpc/Myr, about 207 km/s, and one orbit takes about 300 Myr.

Every orbit in this tutorial is integrated with tight tolerances, so that the
integrator's error stays small next to the tide's effect on the star. That
includes the centre's orbit: the cluster's frame assumes the centre falls freely
under the host, and a centre path with a larger integration error breaks that.

```pycon
>>> solver = go.OrbitSolver(
...     solver=dfx.Dopri8(scan_kind="bounded"),
...     stepsize_controller=dfx.PIDController(rtol=1e-10, atol=1e-10),
...     max_steps=2**18,
... )
```

We integrate the centre's orbit for 600 Myr and save it every Myr:

```pycon
>>> ts = u.Q(jnp.linspace(0.0, 600.0, 601), "Myr")
>>> w0 = gc.PhaseSpacePosition(q=u.Q([R, 0, 0], "kpc"), p=u.Q([0, v_c, 0], "kpc/Myr"))
>>> center_orbit = gd.evaluate_orbit(host, w0.w(units=host.units), t=ts, solver=solver)
>>> path = convert(center_orbit.q, u.Q)
>>> path.shape
(601, 3)
```

The centre goes around the host, the black dot, twice in 600 Myr on a circle of
radius 10 kpc:

```python exec="on" html="on" session="star-cluster-in-a-tide"
import io

import diffrax as dfx
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("agg")
jax.config.update("jax_enable_x64", True)
import matplotlib.pyplot as plt
import unxt as u
from plum import convert

import galax.coordinates as gc
import galax.dynamics as gd
import galax.orbits as go
import galax.potential as gp

host = gp.KeplerPotential(m_tot=u.Q(1e11, "Msun"), units="galactic")
G = host.constants["G"].ustrip("kpc3 / (Msun Myr2)")
R = 10.0
v_c = float(jnp.sqrt(G * 1e11 / R))
solver = go.OrbitSolver(
    solver=dfx.Dopri8(scan_kind="bounded"),
    stepsize_controller=dfx.PIDController(rtol=1e-10, atol=1e-10),
    max_steps=2**18,
)
ts = u.Q(jnp.linspace(0.0, 600.0, 601), "Myr")
w0 = gc.PhaseSpacePosition(q=u.Q([R, 0, 0], "kpc"), p=u.Q([0, v_c, 0], "kpc/Myr"))
center_orbit = gd.evaluate_orbit(host, w0.w(units=host.units), t=ts, solver=solver)
path = convert(center_orbit.q, u.Q)
cluster = gp.PlummerPotential(
    m_tot=u.Q(1e5, "Msun"), r_s=u.Q(5.0, "pc"), units="galactic"
)
center = gp.params.TimeDependentTranslationParameter.from_(ts, path, units=host.units)
minus_center = gp.params.TimeDependentTranslationParameter.from_(
    ts, -path, units=host.units
)

r = 0.020
v_s = gp.local_circular_velocity(cluster, u.Q([r, 0, 0], "kpc"), t=ts[0])
v_s = float(v_s.ustrip("kpc/Myr"))
star = gc.PhaseSpacePosition(q=u.Q([r, 0, 0], "kpc"), p=u.Q([0, v_s, 0], "kpc/Myr"))
star_host = gc.PhaseSpacePosition(
    q=u.Q([R + r, 0, 0], "kpc"), p=u.Q([0, v_c + v_s, 0], "kpc/Myr")
)


def run_offset(pot):
    orbit = gd.evaluate_orbit(pot, star.w(units=host.units), t=ts, solver=solver)
    return convert(orbit.q, u.Q).ustrip("pc")


def in_cluster_frame(l_max):
    tide = gp.ops.TidalExpansion(host, center=center, l_max=l_max, l_min=2)
    return cluster + gp.TranslatedPotential(tide, translation=minus_center)


full = host + gp.TranslatedPotential(cluster, translation=center)
orbit_full = gd.evaluate_orbit(full, star_host.w(units=host.units), t=ts, solver=solver)
d_full = (convert(orbit_full.q, u.Q) - path).ustrip("pc")
d = {
    "cluster alone": run_offset(cluster),
    "degree-2 tide": run_offset(in_cluster_frame(2)),
    "degree-3 tide": run_offset(in_cluster_frame(3)),
}
t_myr = ts.ustrip("Myr")


def dist(x):
    return jnp.linalg.norm(x, axis=-1)


def show(fig):
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
    plt.close(fig)


ax = center_orbit.plot(x="x", y="y", subplots_kw={"figsize": (4, 4)})
ax.plot(0, 0, "ok")
ax.set_aspect("equal")
show(ax.figure)
```

The cluster is a Plummer sphere of $10^5\,M_\odot$ with a scale radius of 5 pc:

```pycon
>>> cluster = gp.PlummerPotential(
...     m_tot=u.Q(1e5, "Msun"), r_s=u.Q(5.0, "pc"), units="galactic"
... )
```

## The tide at one point

Before moving anything, look at the tide about one fixed point, the centre's
starting position. `TidalExpansion` takes the potential to expand, the centre,
and the range of degrees to keep:

```pycon
>>> tide_fixed = gp.ops.TidalExpansion(host, center=u.Q([R, 0, 0], "kpc"), l_max=2, l_min=2)
```

Degree 0 is a constant and degree 1 is the uniform pull, which moves the whole
cluster along its orbit. `l_min=2` drops both and keeps the tidal stretching, so
at the centre itself the tide is zero.

At degree 2 the tide is $\tfrac12\, d^\mathsf{T} H\, d$, with $d$ the offset
from the centre and $H$ the host's Hessian there. For a point mass, $H$ is
$-2GM/R^3$ along the line to the host and $GM/R^3$ across it.

You can evaluate the tide on bare JAX arrays, on quantities or on `coordinax`
vectors. Bare arrays are read in the potential's units, here kpc and Myr. They
are the fastest input, and `jax.jit` speeds up all three:

```pycon
>>> t0 = u.Q(0.0, "Myr")
```

=== "Arrays"

    ```pycon
    >>> import jax
    >>> x0 = jnp.array([R, 0, 0])
    >>> tide_fixed.potential(x0, 0.0)
    Array(0., dtype=float64)
    >>> H = jax.jit(gp.hessian)(tide_fixed, x0, 0.0)
    ```

=== "Quantities"

    ```pycon
    >>> x0 = u.Q([R, 0, 0], "kpc")
    >>> tide_fixed.potential(x0, t0)
    Q(0., 'kpc2 / Myr2')
    >>> H = tide_fixed.hessian(x0, t0).ustrip("1 / Myr2")
    ```

=== "Coordinates"

    ```pycon
    >>> import coordinax as cx
    >>> x0 = cx.CartesianPos3D.from_(u.Q([R, 0, 0], "kpc"))
    >>> tide_fixed.potential(x0, t0)
    Q(0., 'kpc2 / Myr2')
    >>> H = tide_fixed.hessian(x0, t0).ustrip("1 / Myr2")
    ```

The Hessian, divided by $GM/R^3$, shows both entries:

```pycon
>>> (H / (G * 1e11 / R**3)).round(6) + 0.0
Array([[-2.,  0.,  0.],
       [ 0.,  1.,  0.],
       [ 0.,  0.,  1.]], dtype=float64)
```

The negative entry stretches the cluster along the line to the host, and the two
positive entries squeeze it across.

## A moving centre

The centre moves, so the tide has to follow it. A
[`galax.potential.params.TimeDependentTranslationParameter`][galax.potential.params.TimeDependentTranslationParameter]
built from the saved path gives the centre at any time between the first and
last save:

```pycon
>>> center = gp.params.TimeDependentTranslationParameter.from_(ts, path, units=host.units)
>>> tide = gp.ops.TidalExpansion(host, center=center, l_max=2, l_min=2)
```

`tide` is still evaluated in the host's frame, at a position $x$, as a
polynomial in $x - c(t)$.

## The cluster's frame

In the cluster's frame a star's position is its offset $d = x - c(t)$ from the
centre. Shifting the tide by $-c(t)$ makes it a function of $d$:

```pycon
>>> minus_center = gp.params.TimeDependentTranslationParameter.from_(
...     ts, -path, units=host.units
... )
>>> in_cluster_frame = cluster + gp.TranslatedPotential(tide, translation=minus_center)
```

Put a star 20 pc from the centre, on the circular velocity of the Plummer sphere
there:

```pycon
>>> r = 0.020
>>> v_s = float(
...     gp.local_circular_velocity(cluster, u.Q([r, 0, 0], "kpc"), t=t0).ustrip("kpc/Myr")
... )
>>> round(v_s * 1e3, 2)
4.53
```

That is 4.5 pc/Myr, so one turn around the cluster takes about 28 Myr. In 600
Myr the star goes around about 22 times, while the cluster goes around the host
twice.

```pycon
>>> star = gc.PhaseSpacePosition(q=u.Q([r, 0, 0], "kpc"), p=u.Q([0, v_s, 0], "kpc/Myr"))
>>> orbit = gd.evaluate_orbit(
...     in_cluster_frame, star.w(units=host.units), t=ts, solver=solver
... )
>>> def offset(orbit):
...     return convert(orbit.q, u.Q).ustrip("pc")
...
>>> d_tide = offset(orbit)
```

## Check it against the full calculation

The full calculation runs in the host's frame: the host, plus the cluster moving
along $c(t)$. The star starts at the centre's position plus its offset, with the
centre's velocity plus its own:

```pycon
>>> full = host + gp.TranslatedPotential(cluster, translation=center)
>>> star_host = gc.PhaseSpacePosition(
...     q=u.Q([R + r, 0, 0], "kpc"), p=u.Q([0, v_c + v_s, 0], "kpc/Myr")
... )
>>> orbit_full = gd.evaluate_orbit(full, star_host.w(units=host.units), t=ts, solver=solver)
>>> d_full = (convert(orbit_full.q, u.Q) - path).ustrip("pc")
```

The largest distance between the two offsets over the 600 Myr, in parsecs:

```pycon
>>> def largest_gap(d, ref):
...     return float(jnp.linalg.norm(d - ref, axis=-1).max())
...
>>> round(largest_gap(d_tide, d_full), 2)
0.13
```

To see how much of the star's motion the tide is responsible for, run the same
star in the cluster alone:

```pycon
>>> orbit_alone = gd.evaluate_orbit(cluster, star.w(units=host.units), t=ts, solver=solver)
>>> round(largest_gap(offset(orbit_alone), d_full))
28
```

Without the tide the star drifts up to 28 pc from where it should be. With the
degree-2 tide it stays within about 0.13 pc.

The tide stretches the star's circular orbit around the cluster. Its distance
from the centre swings by more than 1 pc. The orange line is the degree-2 tide,
and it follows the grey band of the full calculation:

```python exec="on" html="on" session="star-cluster-in-a-tide"
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(t_myr, dist(d_full), "k", lw=4, alpha=0.25, label="full calculation")
ax.plot(t_myr, dist(d["degree-2 tide"]), "C1", label="degree-2 tide")
ax.plot(t_myr, dist(d["cluster alone"]), "C0--", label="cluster alone")
ax.set(xlabel="t [Myr]", ylabel="distance from the centre [pc]")
ax.legend(
    fontsize="small",
    loc="lower center",
    bbox_to_anchor=(0.5, 1.0),
    ncols=3,
    frameon=False,
)
show(fig)
```

## Keep one more degree

The remaining 0.13 pc comes from the degrees we left out. Each degree of the
tide is smaller than the one before by about the star's distance from the centre
over the orbit's radius, 20 pc over 10 kpc here. Keeping degree 3 as well:

```pycon
>>> tide3 = gp.ops.TidalExpansion(host, center=center, l_max=3, l_min=2)
>>> frame3 = cluster + gp.TranslatedPotential(tide3, translation=minus_center)
>>> orbit3 = gd.evaluate_orbit(frame3, star.w(units=host.units), t=ts, solver=solver)
>>> largest_gap(offset(orbit3), d_full) < 0.005
True
```

Degree 2, then degree 3, bring the star closer to the full calculation:

```python exec="on" html="on" session="star-cluster-in-a-tide"
fig, ax = plt.subplots(figsize=(6, 3.5))
for name, offsets in d.items():
    ax.semilogy(t_myr[1:], dist(offsets - d_full)[1:], label=name)
ax.set(xlabel="t [Myr]", ylabel="distance from the full calculation [pc]")
ax.legend(fontsize="small")
show(fig)
```

Degree 3 brings the gap down to about 0.002 pc. That is more than 50 times
smaller than with degree 2, but well short of the factor of 500 between one
degree of the tide and the next, and keeping degree 4 barely lowers it. At this
tolerance the rest of the gap is mostly the solver's error. With the tolerance
at $10^{-12}$, the 1 Myr spacing of the saved centre, which the tide
interpolates between, holds the gap near 0.001 pc. If we also save the centre
every 0.25 Myr, degree 3 stays within 0.0002 pc and degree 4 within 0.00003 pc.

## Tabulate the tide

`tide` takes about $2^{l_\max}$ evaluations of the host for every evaluation.
`to_multipole` evaluates the host only at the times you give it, and stores the
tide as the coefficients of an inner multipole expansion, interpolated in time.
It returns the tide in the host's frame, so we shift it in the same way:

```pycon
>>> table = tide.to_multipole(ts)
>>> frame_table = cluster + gp.TranslatedPotential(table, translation=minus_center)
>>> orbit_table = gd.evaluate_orbit(
...     frame_table, star.w(units=host.units), t=ts, solver=solver
... )
>>> largest_gap(offset(orbit_table), d_tide) < 1e-3
True
```

The tabulated tide gives the same orbit to better than a thousandth of a parsec.
For a point-mass host the table is exact at the saved times, because the host
has no mass near the cluster. For a host that does, such as a dark-matter halo,
the table drops that local mass.

## What next

- [How to add a tidal field](../how-to/add-a-tidal-field.md) covers the choice
  of `l_min` in each frame, how to choose `l_max`, and what to do when the host
  has mass at the cluster's position.
