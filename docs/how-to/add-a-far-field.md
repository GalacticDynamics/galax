---
description:
  Replace a mass by its far field with FarField, from a density or from
  particles, and pair it with a host or with an inner expansion.
---

# How to add a far field

[`FarField`][galax.potential.ops.FarField] replaces the mass inside a sphere by
its multipole expansion, which is accurate outside the sphere. Use it when a
source's own potential is expensive to evaluate and you only need its field far
from it: a flattened or triaxial model, a model from a density, or an N-body
snapshot.
[Tidal and far-field expansions](../explanation/tidal-and-far-field-expansions.md)
explains where the expansion converges.

For these examples:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import galax.potential as gp
>>> t = u.Q(0.0, "Myr")
```

## Expand a source's density

Give `FarField` the source, the highest degree `l_max`, and a radius `r_max`
that holds the source's mass. Here the source is a flattened, triaxial Gaussian,
whose own potential is an integral:

```pycon
>>> bar = gp.TriaxialGaussianPotential(
...     m_tot=u.Q(1e10, "Msun"), r_s=u.Q(2.0, "kpc"), q1=0.6, q2=0.3, units="galactic"
... )
>>> far = gp.ops.FarField(bar, l_max=4, r_max=u.Q(12.0, "kpc"))
```

The expansion is accurate outside `r_max`. At a point 17 kpc from the centre it
matches the source to within $10^{-5}$:

```pycon
>>> x = u.Q([12.0, 9.0, 8.0], "kpc")
>>> bool(abs(far.potential(x, t) / bar.potential(x, t) - 1) < 1e-5)
True
```

Inside `r_max` the expansion diverges at the centre, so keep the source itself
for points there.

The moments are taken about the origin unless you give a `center`. Put the
centre on the source, as a bare array in the source's units, a quantity or a
coordinax position:

```pycon
>>> moved = gp.TranslatedPotential(bar, translation=u.Q([50.0, 0, 0], "kpc"))
```

=== "Arrays"

    ```pycon
    >>> far_moved = gp.ops.FarField(
    ...     moved, l_max=4, r_max=u.Q(12.0, "kpc"), center=jnp.array([50.0, 0, 0])
    ... )
    ```

=== "Quantities"

    ```pycon
    >>> far_moved = gp.ops.FarField(
    ...     moved, l_max=4, r_max=u.Q(12.0, "kpc"), center=u.Q([50.0, 0, 0], "kpc")
    ... )
    ```

=== "Coordinates"

    ```pycon
    >>> import coordinax as cx
    >>> far_moved = gp.ops.FarField(
    ...     moved,
    ...     l_max=4,
    ...     r_max=u.Q(12.0, "kpc"),
    ...     center=cx.CartesianPos3D.from_(u.Q([50.0, 0, 0], "kpc")),
    ... )
    ```

`r_max` is measured from the centre:

```pycon
>>> x_moved = x + u.Q([50.0, 0, 0], "kpc")
>>> bool(abs(far_moved.potential(x_moved, t) / moved.potential(x_moved, t) - 1) < 1e-5)
True
```

## Choose `l_max` and `r_max`

Put `r_max` where the source's density has fallen to nothing. For a profile with
no edge, such as NFW or Hernquist, the expansion is the field of the profile cut
at `r_max`, so choose `r_max` large enough that the mass beyond it does not
matter to you.

With each degree the error falls by about the source's size over the distance to
it. To choose `l_max`, compare two degrees at the nearest point where you will
use the expansion:

```pycon
>>> far6 = gp.ops.FarField(bar, l_max=6, r_max=u.Q(12.0, "kpc"))
>>> diff = abs(far.potential(x, t) / far6.potential(x, t) - 1)
>>> bool(diff < 1e-5)
True
```

If the two differ by more than you can accept, raise `l_max`.

For a thin source, also raise `n_theta`. The angular grid has to resolve the
thinnest layer: a layer of half-thickness $b$ needs `n_theta` several times
`r_max / b`. A source with a sharp edge needs a larger `n_r`.

## Expand particles

`FarField.from_particles` sums the moments of point masses directly, with no
quadrature. It returns the expansion as a potential. Here 2000 particles of
equal mass sample a flattened Gaussian:

```pycon
>>> import numpy as np
>>> rng = np.random.default_rng(1)
>>> pos = rng.normal(size=(2000, 3)) * np.array([2.0, 1.2, 0.6])
>>> m = u.Q(np.full(2000, 1e10 / 2000), "Msun")
```

=== "Arrays"

    ```pycon
    >>> far_p = gp.ops.FarField.from_particles(jnp.asarray(pos), m, l_max=4, units="galactic")
    ```

=== "Quantities"

    ```pycon
    >>> far_p = gp.ops.FarField.from_particles(u.Q(pos, "kpc"), m, l_max=4, units="galactic")
    ```

=== "Coordinates"

    ```pycon
    >>> far_p = gp.ops.FarField.from_particles(
    ...     cx.CartesianPos3D.from_(u.Q(pos, "kpc")), m, l_max=4, units="galactic"
    ... )
    ```

The particles all lie within 7.5 kpc of the origin, and at 17 kpc the expansion
matches their direct sum to within $2 \times 10^{-5}$:

```pycon
>>> G = bar.constants["G"].ustrip("kpc3 / (Msun Myr2)")
>>> direct = -G * jnp.sum(m.ustrip("Msun") / jnp.linalg.norm(pos - x.ustrip("kpc"), axis=1))
>>> bool(abs(far_p.potential(x, t).ustrip("kpc2 / Myr2") / direct - 1) < 2e-5)
True
```

Give `center` as for a density, in the same three forms.

## Add it to a host

The far field carries no mass where it is accurate, so add it to the potential
of the rest of the system. For a host halo with the source at its centre:

```pycon
>>> halo = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20.0, "kpc"), units="galactic")
>>> total = gp.CompositePotential(halo=halo, bar=far)
```

Use `total` only outside `r_max`. Inside it, use the source itself.

## Pair it with an inner expansion

In a shell with mass on both sides, add the far field of the mass inside to the
tidal field of the mass outside. Here a satellite of $10^{11}\,M_\odot$ sits 60
kpc from the bar. `TidalExpansion.to_multipole` stores its field near the origin
as an inner multipole expansion:

```pycon
>>> sat = gp.TranslatedPotential(
...     gp.PlummerPotential(m_tot=u.Q(1e11, "Msun"), r_s=u.Q(2.0, "kpc"), units="galactic"),
...     translation=u.Q([60.0, 0, 0], "kpc"),
... )
>>> inner = gp.ops.TidalExpansion(
...     sat, center=u.Q([0.0, 0, 0], "kpc"), l_max=6, l_min=0
... ).to_multipole(t)
>>> shell = gp.CompositePotential(far=far6, inner=inner)
```

`galax.potential.MultipolePotential` can hold both tables in one potential, if
you want a single object for the shell.

The far field alone leaves out the satellite, and the inner expansion alone
leaves out the bar. The plot shows the relative error of each, and of their sum,
along the line from the bar to the satellite, against the bar plus the
satellite. The dashed line is `r_max`:

```python exec="on" html="on" session="how-to-add-a-far-field"
import io

import jax

jax.config.update("jax_enable_x64", True)

import matplotlib
import numpy as np

matplotlib.use("agg")
import matplotlib.pyplot as plt

import unxt as u

import galax.potential as gp

t = u.Q(0.0, "Myr")
bar = gp.TriaxialGaussianPotential(
    m_tot=u.Q(1e10, "Msun"), r_s=u.Q(2.0, "kpc"), q1=0.6, q2=0.3, units="galactic"
)
sat = gp.TranslatedPotential(
    gp.PlummerPotential(m_tot=u.Q(1e11, "Msun"), r_s=u.Q(2.0, "kpc"), units="galactic"),
    translation=u.Q([60.0, 0, 0], "kpc"),
)
far = gp.ops.FarField(bar, l_max=6, r_max=u.Q(12.0, "kpc"))
inner = gp.ops.TidalExpansion(
    sat, center=u.Q([0.0, 0, 0], "kpc"), l_max=6, l_min=0
).to_multipole(t)
shell = gp.CompositePotential(far=far, inner=inner)

x = np.linspace(1.0, 58.0, 230)
points = u.Q(np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=-1), "kpc")
exact = bar.potential(points, t) + sat.potential(points, t)

fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
for name, pot in [("far field", far), ("inner expansion", inner), ("both", shell)]:
    error = np.abs(u.ustrip("", pot.potential(points, t) / exact - 1))
    ax.plot(x, error, label=name)
ax.axvline(12.0, color="0.6", ls="--")
ax.set_yscale("log")
ax.set_ylim(1e-9, 10)
ax.set_xlabel("distance from the bar along the line to the satellite [kpc]")
ax.set_ylabel("relative error of the potential")
ax.legend(frameon=False)
buffer = io.StringIO()
fig.savefig(buffer, format="svg", bbox_inches="tight")
print(buffer.getvalue())
plt.close(fig)
```

The sum is accurate in a shell. At degree 6 for both, it is within $10^{-3}$ of
the bar plus the satellite from 6 to 23 kpc along this line. Toward the bar, the
far field stops converging where the bar's mass is. Toward the satellite, the
inner expansion converges only within the satellite's distance, and its error
grows as about $(r / 60\,\text{kpc})^{7}$. A higher `l_max` widens the shell,
but `TidalExpansion` takes much longer to compile at high degrees.
