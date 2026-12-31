---
description: Operators on potentials and densities, in galax.potential.ops.
---

# Operators

`galax.potential.ops` holds operators on potentials and densities. `FarField`
and `TidalExpansion` replace a mass by a series that is accurate only in part of
space, and return it as a potential. `FarField` expands the mass inside a
sphere, given as a potential or a density, for use outside it. `TidalExpansion`
expands a potential about a point, for use near that point. Add the result to
the potential of the mass that is not expanded. The
[explanation](../../../explanation/tidal-and-far-field-expansions.md) describes
where each one converges.

`ZRotation`, `Translate`, `Stretch` and `ZStretch` move points. A
[`TransformedPotential`][galax.potential.TransformedPotential] or
[`TransformedDensity`][galax.potential.TransformedDensity] moves a potential or
a density with them, together with the operators of `coordinax.ops`. `ZRotation`
turns about the $z$ axis by an angle that may depend on time, such as the angle
of a bar with a pattern speed. For a fixed rotation about any other axis, use
`coordinax.ops.GalileanRotation`. [`galax.potential.solve`](solvers.md) gives
the potential of a stretched spherical density.

<!-- api-table:start -->
<!-- prettier-ignore-start -->
| Name | Summary |
| --- | --- |
| [`ops.FarField`][galax.potential.ops.FarField] | The far field of a mass, as an outer multipole expansion. |
| [`ops.TidalExpansion`][galax.potential.ops.TidalExpansion] | The Taylor expansion of a potential about a centre. |
| [`ops.ZRotation`][galax.potential.ops.ZRotation] | Rotate space about the $z$ axis by an angle that may depend on time. |
| [`ops.Translate`][galax.potential.ops.Translate] | Translate space by a vector that may depend on time. |
| [`ops.Stretch`][galax.potential.ops.Stretch] | Stretch space along the $y$ and $z$ axes. |
| [`ops.ZStretch`][galax.potential.ops.ZStretch] | Stretch space along the $z$ axis. |
<!-- prettier-ignore-end -->
<!-- api-table:end -->

The plot shows the relative error of each operator for a flattened mass at the
origin, a triaxial Gaussian with $r_s = 2$ kpc, along the $x$ axis. Both
expansions go to degree 4. `FarField` holds the mass inside 16 kpc, the dashed
line, and is accurate outside it. `TidalExpansion` expands about $x = 30$ kpc,
the dotted line, and is accurate near it:

```python exec="on" html="on" session="reference-potential-ops"
import io

import jax

jax.config.update("jax_enable_x64", True)

import matplotlib
import numpy as np

matplotlib.use("agg")
import matplotlib.pyplot as plt

import unxt as u

import galax.potential as gp

source = gp.TriaxialGaussianPotential(
    m_tot=u.Q(1e10, "Msun"), r_s=u.Q(2.0, "kpc"), q1=0.6, q2=0.3, units="galactic"
)
t = u.Q(0.0, "Myr")
far = gp.ops.FarField(source, l_max=4, r_max=u.Q(16.0, "kpc"))
tide = gp.ops.TidalExpansion(source, center=u.Q([30.0, 0, 0], "kpc"), l_max=4, l_min=0)

x = np.linspace(0.5, 60, 240)
points = u.Q(np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=-1), "kpc")
exact = source.potential(points, t)

fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
for name, op in [("FarField", far), ("TidalExpansion", tide)]:
    error = np.abs(u.ustrip("", op.potential(points, t) / exact - 1))
    ax.plot(x, error, label=name)
ax.axvline(16.0, color="0.6", ls="--")
ax.axvline(30.0, color="0.6", ls=":")
ax.set_yscale("log")
ax.set_ylim(1e-10, 10)
ax.set_xlabel("x [kpc]")
ax.set_ylabel("relative error of the potential")
ax.legend(frameon=False)
buffer = io.StringIO()
fig.savefig(buffer, format="svg", bbox_inches="tight")
print(buffer.getvalue())
plt.close(fig)
```
