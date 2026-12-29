---
description:
  Velocity anisotropy models for the spherical Jeans equation and distribution
  functions, in galax.df.anisotropy.
---

# Anisotropy models

`galax.df.anisotropy` holds models of the velocity anisotropy
$\beta(r) = 1 - (\sigma_\theta^2 + \sigma_\phi^2) / (2 \sigma_r^2)$, which is 0
for isotropic orbits, 1 for radial orbits and negative for tangentially biased
orbits. Pass a model as the `beta` of a [`SphericalTracer`](SphericalTracer.md).
The Jeans equation takes any of them, and a
[`CuddefordProblem`](CuddefordProblem.md) takes `Constant`, `OsipkovMerritt` and
`Cuddeford`. Each model gives $\beta(r)$ and the logarithm of the Jeans
integrating factor in closed form, through two functions dispatched on the model
class. A model of your own subclasses `AbstractAnisotropy` and registers both.

| Name                                                     | Description                                                              |
| -------------------------------------------------------- | ------------------------------------------------------------------------ |
| [`AbstractAnisotropy`](anisotropy/AbstractAnisotropy.md) | Base class of the velocity anisotropy models.                            |
| [`Constant`](anisotropy/Constant.md)                     | A constant anisotropy, $\beta(r) = \beta$, with $\beta \leq 1$.          |
| [`OsipkovMerritt`](anisotropy/OsipkovMerritt.md)         | The Osipkov-Merritt anisotropy, $\beta(r) = r^2 / (r^2 + r_a^2)$.        |
| [`Cuddeford`](anisotropy/Cuddeford.md)                   | The Cuddeford anisotropy.                                                |
| [`BaesVanHese`](anisotropy/BaesVanHese.md)               | The Baes & Van Hese (2007) anisotropy.                                   |
| [`beta`](anisotropy/beta.md)                             | Return the anisotropy $\beta(r)$ of `model` at radius `r`.               |
| [`log_jeans_factor`](anisotropy/log_jeans_factor.md)     | Return the log of the Jeans integrating factor of `model` at radius `r`. |

The four models, with an anisotropy radius of 2 kpc for the three that have one:

```python exec="on" html="on" session="reference-df-anisotropy"
import io

import matplotlib
import numpy as np

matplotlib.use("agg")
import matplotlib.pyplot as plt

import unxt as u

import galax.df as gdf

r_a = u.Q(2.0, "kpc")
models = {
    "Constant(0.5)": gdf.anisotropy.Constant(0.5),
    "OsipkovMerritt": gdf.anisotropy.OsipkovMerritt(r_a),
    "Cuddeford, beta_0 = -0.3": gdf.anisotropy.Cuddeford(beta_0=-0.3, r_a=r_a),
    "BaesVanHese, beta_0 = -0.3, beta_inf = 0.5, delta = 2": (
        gdf.anisotropy.BaesVanHese(beta_0=-0.3, beta_inf=0.5, r_a=r_a, delta=2.0)
    ),
}
r = u.Q(np.geomspace(0.1, 50, 200), "kpc")
fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
for name, model in models.items():
    ax.plot(u.ustrip("kpc", r), gdf.anisotropy.beta(model, r), label=name)
ax.axvline(u.ustrip("kpc", r_a), color="0.7", ls=":")
ax.set_xscale("log")
ax.set_xlabel("r [kpc]")
ax.set_ylabel(r"$\beta(r)$")
ax.legend(frameon=False, fontsize="small")
buffer = io.StringIO()
fig.savefig(buffer, format="svg", bbox_inches="tight")
print(buffer.getvalue())
plt.close(fig)
```
