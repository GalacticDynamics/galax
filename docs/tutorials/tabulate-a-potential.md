---
description:
  Build a potential from tables on a meridional (R, z) grid, check it against
  the closed form, and add a bar as an m = 2 harmonic.
---

# A potential from tables on an (R, z) grid

In this tutorial we will tabulate a Miyamoto–Nagai disk on a grid in cylindrical
radius $R$ and height $z$, turn the table into a potential with
`CylindricalBasisPotential`, and see how close it comes to the closed form. Then
we will add a bar as an $m = 2$ azimuthal harmonic. This is how a tabulated
potential, such as one from an N-body code, enters `galax`.

The potential is a sum over azimuthal harmonics $m$, each a table on the grid:

$$
\Phi(R, z, \phi, t) = \sum_{n, m} \left[ S_{nm}(t) \cos m\phi
    + T_{nm}(t) \sin m\phi \right] \Phi_{nm}(R, z).
$$

The index $n$ runs over basis functions when the tables come from a basis
expansion. Given without $S_{nm}$ and $T_{nm}$, the tables are read as a
potential's own harmonics: the cos terms at $n = 0$ and the sin terms at
$n = 1$.

The examples turn on 64-bit floats, which
[Precision](../explanation/precision.md) explains. We start with the imports:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import coordinax as cx
>>> import quaxed.numpy as jnp
>>> import unxt as u
>>> import galax.potential as gp
```

## Tabulate a disk

Make the disk we want to tabulate:

```pycon
>>> mn = gp.MiyamotoNagaiPotential(
...     m_tot=u.Q(1e11, "Msun"), a=u.Q(3.0, "kpc"), b=u.Q(0.3, "kpc"), units="galactic"
... )
```

The grid starts at $R = 0$ and is spaced logarithmically out to 100 kpc in both
$R$ and $z$. Because the disk is even in $z$, we only tabulate $z \ge 0$; a grid
that starts at $z = 0$ tells `galax` to mirror the tables to $z < 0$.

```pycon
>>> R = jnp.concat([jnp.zeros(1), jnp.geomspace(0.01, 100.0, 80)])
>>> z = jnp.concat([jnp.zeros(1), jnp.geomspace(0.01, 100.0, 80)])
>>> RR, zz = jnp.meshgrid(R, z, indexing="ij")
>>> nodes = u.Q(jnp.stack([RR, jnp.zeros_like(RR), zz], axis=-1), "kpc")
>>> table = mn.potential(nodes, u.Q(0.0, "Gyr"))
>>> table.shape
(81, 81)
```

The tables have shape `(n_R, n_z, n_max + 1, m_max + 1)`. We have one table
($n = 0$) for one harmonic ($m = 0$), with coefficient $S_{00} = 1$:

```pycon
>>> pot = gp.CylindricalBasisPotential.from_grid(
...     u.Q(R, "kpc"),
...     u.Q(z, "kpc"),
...     table[..., None, None],
...     jnp.ones((1, 1)),  # S_nm
...     jnp.zeros((1, 1)),  # T_nm
...     R_scale=u.Q(1.0, "kpc"),
...     z_scale=u.Q(0.3, "kpc"),
...     units="galactic",
... )
```

`R_scale` and `z_scale` set the coordinates of the spline,
$\operatorname{asinh}(R / a_R)$ and $\operatorname{asinh}(z / a_z)$, which are
linear inside the scale and logarithmic beyond it. We set $a_z$ to the disk's
scale height. Without them, both default to the middle node of `R`.

## Evaluate it

The potential takes a position in any of the forms `galax` accepts. Raw arrays
are read in the potential's unit system and are the fastest under `jax.jit`.

=== "Arrays"

    ```pycon
    >>> pot.potential(jnp.array([8.0, 0.0, 0.5]), 0.0)
    Array(-0.05131905, dtype=float64)
    ```

=== "Quantities"

    ```pycon
    >>> pot.potential(u.Q([8.0, 0.0, 0.5], "kpc"), u.Q(0.0, "Gyr"))
    Q(-0.05131905, 'kpc2 / Myr2')
    ```

=== "Coordinates"

    ```pycon
    >>> q = cx.CartesianPos3D.from_([8.0, 0.0, 0.5], "kpc")
    >>> pot.potential(q, u.Q(0.0, "Gyr"))
    Q(-0.05131905, 'kpc2 / Myr2')
    ```

The closed form differs only in the seventh digit:

```pycon
>>> mn.potential(u.Q([8.0, 0.0, 0.5], "kpc"), u.Q(0.0, "Gyr"))
Q(-0.05131901, 'kpc2 / Myr2')
```

## How close is it?

Here is the relative error of the tabulated potential and of its force across
the meridional plane. Over $R$ and $|z|$ up to 60 kpc, the axis and the centre
included, the potential is good to better than $2 \times 10^{-6}$ and the force
to better than $10^{-4}$ of its value plus $2 \times 10^{-13}$ kpc/Myr². That
small floor is round-off, and it matters only at the centre, where the force
goes to zero. The outermost cells of the grid are worse, up to
$5 \times 10^{-5}$ in the potential and $2 \times 10^{-3}$ in the force at its
corners. The force comes from automatic differentiation of the spline, so it
costs nothing extra to build.

```python exec="on" html="on" session="tabulate"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import io
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    import numpy as np

    import quaxed.numpy as jnp
    import unxt as u
    import galax.potential as gp

    mn = gp.MiyamotoNagaiPotential(
        m_tot=u.Q(1e11, "Msun"), a=u.Q(3.0, "kpc"), b=u.Q(0.3, "kpc"), units="galactic"
    )
    R = jnp.concat([jnp.zeros(1), jnp.geomspace(0.01, 100.0, 80)])
    z = jnp.concat([jnp.zeros(1), jnp.geomspace(0.01, 100.0, 80)])
    RR, zz = jnp.meshgrid(R, z, indexing="ij")
    table = mn._potential(jnp.stack([RR, jnp.zeros_like(RR), zz], axis=-1), 0.0)
    pot = gp.CylindricalBasisPotential.from_grid(
        u.Q(R, "kpc"),
        u.Q(z, "kpc"),
        u.Q(table[..., None, None], "kpc2/Myr2"),
        jnp.ones((1, 1)),
        jnp.zeros((1, 1)),
        R_scale=u.Q(1.0, "kpc"),
        z_scale=u.Q(0.3, "kpc"),
        units="galactic",
    )

    Rq = np.geomspace(0.05, 60.0, 60)
    zq = np.geomspace(0.01, 60.0, 60)
    Rg, zg = np.meshgrid(Rq, zq, indexing="ij")
    x = jnp.stack([Rg, np.zeros_like(Rg), zg], axis=-1).reshape(-1, 3)
    f_tab = lambda q: pot._potential(q, 0.0)
    f_mn = lambda q: mn._potential(q, 0.0)
    err_phi = np.abs(f_tab(x) / f_mn(x) - 1).reshape(Rg.shape)
    g_tab, g_mn = jax.vmap(jax.grad(f_tab))(x), jax.vmap(jax.grad(f_mn))(x)
    err_g = (
        np.linalg.norm(g_tab - g_mn, axis=1) / np.linalg.norm(g_mn, axis=1)
    ).reshape(Rg.shape)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, layout="constrained")
    for ax, err, title in zip(axes, (err_phi, err_g), ("potential", "force")):
        im = ax.contourf(
            Rg, zg, np.log10(err + 1e-17), levels=np.arange(-10, -2), extend="both"
        )
        ax.set(
            xscale="log",
            yscale="log",
            xlabel="R [kpc]",
            title=f"relative error, {title}",
        )
    axes[0].set_ylabel("z [kpc]")
    fig.colorbar(im, ax=axes, label="log10 error")
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

Beyond the grid, at $R > 100$ kpc or $|z| > 100$ kpc, each table continues as an
exterior multipole fitted to the table on the grid boundary. That fit can only
see mass inside the grid. This disk has about 3% of its mass beyond 100 kpc, so
far from the grid the tabulated potential is shallower than the closed form,
here by 1.4% at 1000 kpc:

```pycon
>>> far = u.Q([1000.0, 0.0, 0.0], "kpc")
>>> ratio = pot.potential(far, u.Q(0.0, "Gyr")) / mn.potential(far, u.Q(0.0, "Gyr"))
>>> round(float(ratio), 3)
0.986
```

The same missing mass makes the force jump by up to 10% where a point crosses
$R = 100$ kpc. For a model whose mass is contained in the grid, the exterior is
accurate and the jump is small. The exterior series only holds outside a sphere
that contains the mass, so the grid should reach about as far in $z$ as in $R$.
A grid much flatter than the disk gives a poor potential above and below it.

## Add a bar

Non-axisymmetric structure goes into harmonics with $m > 0$. Without
coefficients, `from_grid` reads the tables as a potential's own harmonics, the
layout agama's `CylSpline` uses: the $\cos m\phi$ tables at $n = 0$ and the
$\sin m\phi$ tables at $n = 1$.

We give the disk a bar as an $m = 2$ cos term that vanishes on the axis as
$R^2$, as an $m = 2$ harmonic must, peaks near 4 kpc and then fades:

```pycon
>>> bar = 0.3 * table * (RR / 3.0) ** 2 * jnp.exp(-RR / 3.0)
>>> cos_tables = jnp.stack([table, jnp.zeros_like(table), bar], axis=-1)  # m = 0, 1, 2
>>> tables = jnp.stack([cos_tables, jnp.zeros_like(cos_tables)], axis=2)  # n = cos, sin
>>> tables.shape
(81, 81, 2, 3)
>>> barred = gp.CylindricalBasisPotential.from_grid(
...     u.Q(R, "kpc"),
...     u.Q(z, "kpc"),
...     tables,
...     R_scale=u.Q(1.0, "kpc"),
...     z_scale=u.Q(0.3, "kpc"),
...     units="galactic",
... )
```

Along the bar ($\phi = 0$) the potential is deeper than across it:

```pycon
>>> t = u.Q(0.0, "Gyr")
>>> along = barred.potential(u.Q([4.0, 0.0, 0.0], "kpc"), t)
>>> across = barred.potential(u.Q([0.0, 4.0, 0.0], "kpc"), t)
>>> bool(along < across)
True
```

The contours of the potential in the disk plane show the bar:

```python exec="on" html="on" session="tabulate"
with jax.enable_x64(True):
    bar = 0.3 * table * (RR / 3.0) ** 2 * jnp.exp(-RR / 3.0)
    cos_tables = jnp.stack([table, jnp.zeros_like(table), bar], axis=-1)
    tables = jnp.stack([cos_tables, jnp.zeros_like(cos_tables)], axis=2)
    barred = gp.CylindricalBasisPotential.from_grid(
        u.Q(R, "kpc"),
        u.Q(z, "kpc"),
        u.Q(tables, "kpc2/Myr2"),
        R_scale=u.Q(1.0, "kpc"),
        z_scale=u.Q(0.3, "kpc"),
        units="galactic",
    )
    s = np.linspace(-10, 10, 161)
    X, Y = np.meshgrid(s, s)
    xy = jnp.stack([X, Y, np.zeros_like(X)], axis=-1).reshape(-1, 3)
    phi = barred._potential(xy, 0.0).reshape(X.shape)

    fig, ax = plt.subplots(figsize=(4.6, 4), layout="constrained")
    cs = ax.contourf(X, Y, phi, levels=20)
    ax.contour(X, Y, phi, levels=20, colors="k", linewidths=0.4)
    ax.set(
        aspect="equal", xlabel="x [kpc]", ylabel="y [kpc]", title="potential at z = 0"
    )
    fig.colorbar(cs, ax=ax, label="kpc$^2$ / Myr$^2$")
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

## Where to go from here

- The coefficients $S_{nm}$ and $T_{nm}$ may depend on time, which turns a
  series of snapshots into one potential. See
  [How to give a potential time-dependent parameters](../how-to/time-dependent-parameters.md).
- They also turn the bar at a pattern speed. See
  [How to rotate a tabulated bar](../how-to/rotate-a-tabulated-bar.md).
- `from_grid` also takes tables of $\partial_R \Phi$ and $\partial_z \Phi$, such
  as the negated force tables of an N-body code, and then builds a biquintic
  spline like agama's. For this disk on a grid of 41 nodes per half-axis, that
  brings the worst error in the potential over $R$ and $|z|$ up to 60 kpc from
  below $5 \times 10^{-5}$ to below $10^{-5}$.
