---
description:
  Build the multipole expansion of a density or of a potential's density with
  MultipoleProfilePotential, choose its degree, radial grid and symmetry, and
  check it against the model.
---

# How to expand a density in multipoles

`galax.potential.MultipoleProfilePotential` turns a density into a potential. It
expands the density in spherical harmonics up to a degree `l_max` and solves
Poisson's equation for each term on a grid of radii. The result is a potential
like any other, inside the mass as well as outside it. Use it for a model whose
density you can write down but whose potential has no closed form, or whose
potential is slow to evaluate. This guide builds an expansion from a density and
from a potential, checks it against the model, and chooses the degree, the
radial grid and the symmetry. The examples switch on 64-bit floats, which
[Precision](../explanation/precision.md) explains.

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import coordinax as cx
>>> import galax.potential as gp
>>> t = u.Q(0.0, "Myr")
```

## Expand a density

`MultipoleProfilePotential.from_density` takes the density as a function
`rho(xyz, t)`. It is called with bare arrays in the unit system you pass as
`units`, and it returns the density as a bare array in that system. The
`density` method of a density object does that. Here the density is a Hernquist
sphere flattened along $z$ by [`ZStretch`][galax.potential.ops.ZStretch]:

```pycon
>>> rho = gp.TransformedDensity(
...     gp.HernquistDensity(m_tot=u.Q(1e11, "Msun"), r_s=u.Q(2.0, "kpc"), units="galactic"),
...     gp.ops.ZStretch(0.5),
... )
>>> flat = gp.MultipoleProfilePotential.from_density(
...     rho.density,
...     r_min=u.Q(1e-2, "kpc"),
...     r_max=u.Q(1e3, "kpc"),
...     l_max=16,
...     spatial_symmetry=rho.spatial_symmetry,
...     units=rho.units,
... )
```

`r_min` and `r_max` bracket the radii where you will use the expansion, and
`l_max` is the highest degree. A function of your own works as the density too,
written with `jax.numpy` so that it broadcasts over the leading axes of `xyz`.
For exact derivatives of the build, in float32 above all, pass the logarithm of
the density as `log_rho=` in place of `rho`; the `from_density` docstring says
when that matters.

## Expand a potential's density

`MultipoleProfilePotential.from_potential` expands the density of a potential.
It takes the units, the constants and the symmetry from the potential. Here the
potential of the same flattened density comes from
[`EllipsoidalQuadrature`][galax.potential.solvers.EllipsoidalQuadrature], which
evaluates an integral at every point:

```pycon
>>> ref = gp.solve(gp.PhiBVP(rho), gp.solvers.EllipsoidalQuadrature())
>>> pot = gp.MultipoleProfilePotential.from_potential(
...     ref, r_min=u.Q(1e-2, "kpc"), r_max=u.Q(1e3, "kpc"), l_max=16
... )
```

Evaluate the expansion as you would any potential:

=== "Arrays"

    ```pycon
    >>> x = jnp.array([3.0, 1.0, 2.0])
    >>> pot.potential(x, 0.0).round(6)
    Array(-0.041382, dtype=float64)
    ```

    An array is read in the potential's unit system, so this is in kpc²/Myr².

=== "Quantities"

    ```pycon
    >>> x = u.Q([3.0, 1.0, 2.0], "kpc")
    >>> pot.potential(x, t).round(6)
    Q(-0.041382, 'kpc2 / Myr2')
    ```

=== "Coordinates"

    ```pycon
    >>> x = cx.CartesianPos3D.from_([3.0, 1.0, 2.0], "kpc")
    >>> pot.potential(x, t).round(6)
    Q(-0.041382, 'kpc2 / Myr2')
    ```

## Check the accuracy

Compare the potential and the force with a model you trust, at the radii where
you will use the expansion, in the plane and off it. Here the points are at 1, 8
and 30 kpc in the plane, 5 kpc up the $z$ axis and one point in between, as
arrays in kpc:

```pycon
>>> xyz = jnp.array([[1.0, 0, 0], [8.0, 0, 0], [30.0, 0, 0], [0, 0, 5.0], [3.0, 1.0, 2.0]])
>>> err_phi = jnp.abs(pot.potential(xyz, 0.0) / ref.potential(xyz, 0.0) - 1)
>>> g, g_ref = pot.gradient(xyz, 0.0), ref.gradient(xyz, 0.0)
>>> err_force = jnp.linalg.norm(g - g_ref, axis=-1) / jnp.linalg.norm(g_ref, axis=-1)
>>> bool(jnp.all(err_phi < 1e-5)), bool(jnp.all(err_force < 1e-5))
(True, True)
```

If the error is larger than you can accept, raise `l_max`. The expansion from
the density agrees with the one from the potential, since both expand the same
density:

```pycon
>>> bool(jnp.allclose(flat.potential(xyz, 0.0), pot.potential(xyz, 0.0), rtol=1e-12))
True
```

## Choose `l_max`

`l_max` defaults to 8. Each degree adds the next term of the angular expansion,
so a round model needs few terms and a flat one needs many. The plot shows the
relative error of the potential of the flattened Hernquist model along a line
30° above its plane, for three degrees:

```python exec="on" html="on" session="how-to-expand-a-density-in-multipoles"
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

    rho = gp.TransformedDensity(
        gp.HernquistDensity(
            m_tot=u.Q(1e11, "Msun"), r_s=u.Q(2.0, "kpc"), units="galactic"
        ),
        gp.ops.ZStretch(0.5),
    )
    ref = gp.solve(gp.PhiBVP(rho), gp.solvers.EllipsoidalQuadrature())

    r = np.geomspace(1e-2, 1e3, 120)
    angle = np.deg2rad(30.0)
    xyz = jnp.stack([r * np.cos(angle), np.zeros_like(r), r * np.sin(angle)], axis=-1)
    exact = ref._potential(xyz, 0.0)

    fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
    for l_max in (4, 8, 16):
        pot = gp.MultipoleProfilePotential.from_density(
            rho.density,
            r_min=u.Q(1e-2, "kpc"),
            r_max=u.Q(1e3, "kpc"),
            l_max=l_max,
            spatial_symmetry=rho.spatial_symmetry,
            units=rho.units,
        )
        error = np.abs(pot._potential(xyz, 0.0) / exact - 1)
        ax.plot(r, error, label=f"l_max = {l_max}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("distance from the centre [kpc]")
    ax.set_ylabel("relative error of the potential")
    ax.legend(frameon=False)
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
    plt.close(fig)
```

The error is largest between about 3.5 and 7 kpc out. There it stays below
$10^{-3}$ at `l_max=4`, $10^{-4}$ at `l_max=8` and $10^{-6}$ at `l_max=16`.

The angular grid that projects the density follows `l_max`: by default
`n_theta = 2 l_max + 2` nodes in $\cos\theta$ and `n_phi = 4 l_max + 2` in
$\phi$. Pass `n_theta` and `n_phi` to change them.

A thin disk needs very many terms, because its density is a layer whose
thickness, seen from the centre, shrinks with radius. For a Miyamoto–Nagai disk
with $a = 3$ kpc and $b = 0.3$ kpc, the default angular grid at `l_max=32` still
leaves the potential more than 5% off at 8 kpc and more than 10% off at 30 kpc.
For a disk, tabulate the potential with
[`CylindricalBasisPotential`][galax.potential.CylindricalBasisPotential], as
[Tabulate a potential](../tutorials/tabulate-a-potential.md) does.

## Choose the radial grid

The expansion is fitted on `n_r` radii spaced evenly in $\log r$ from `r_min` to
`r_max`. `n_r` defaults to 512 and must be at least 4. For a smooth density the
default is already at round-off, and fewer knots barely speed up the evaluation;
[the radial grid](../explanation/multipole-expansion.md#the-number-of-knots)
section of the explanation gives the numbers.

Put `r_min` and `r_max` around every radius where you will evaluate the
expansion. Outside them the potential continues each term as a power law, which
loses accuracy the farther out you go. The density of the expansion is not
continued the way the potential is: outside the grid it is not the source's
density, and it can even change sign.
[Outside the grid](../explanation/multipole-expansion.md#outside-the-grid)
explains both.

In 32-bit floats a bracket wider than about 7.6 decades cannot be padded as the
build intends, and the build warns. Narrow the bracket or switch on 64-bit
floats.

## Choose the symmetry

`spatial_symmetry` sets which terms the expansion keeps. Each
[`SpatialSymmetry`][galax.potential.SpatialSymmetry] drops the terms that vanish
under it. `from_potential` uses the potential's symmetry unless you pass one,
and `from_density` keeps every term unless you pass one. The flattened model is
symmetric under rotations about $z$ and under the reflection $z \to -z$, so at
degree 16 it keeps 9 terms of the 289 there are:

```pycon
>>> pot.spatial_symmetry
<SpatialSymmetry.ZROTATION_ZREFLECTION: 'zrotation_zreflection'>
>>> len(pot.lm_keys), len(gp.harmonic.lm_keys(16, "none"))
(9, 289)
```

An explicit symmetry wins, even one the source does not have. A stronger one
drops terms the source has, and a weaker one keeps terms that come out near
zero.

## Expand a source that changes in time

A single expansion holds at one time, `t`, which defaults to 0. For a source
that changes in time, pass a 1-D array of times as `t`. The build makes an
expansion at each time and interpolates between them; before the first time and
after the last, the expansion stays as it is there. `from_potential` refuses a
single time for a potential that is not
[`TimeSymmetry.STATIC`][galax.potential.TimeSymmetry].

## See also

- [The multipole expansion](../explanation/multipole-expansion.md), on how the
  expansion works, what limits its accuracy and where it differs from Agama.
- [How to add a far field](add-a-far-field.md), for the field outside a sphere
  that holds all the mass.
- [Tidal and far-field expansions](../explanation/tidal-and-far-field-expansions.md#how-these-differ-from-a-multipole-solve),
  on how those series differ from this solve.
- The [expansions reference](../reference/api/potential/expansions.md) and the
  [solvers reference](../reference/api/potential/solvers.md).
- [Citation and attribution](../about/citation.md#agama): this machinery follows
  Agama, and that page says what to cite.
