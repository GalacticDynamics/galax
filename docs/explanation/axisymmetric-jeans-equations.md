---
description:
  How galax.df predicts the motions of a flattened, rotating population of
  stars, what its two parameters mean, how the sky is oriented, when the model
  breaks down, and how accurate it is.
---

# The axisymmetric Jeans equations

An [`AxisymmetricTracer`](../reference/api/df/AxisymmetricTracer.md) describes
the stars of a flattened galaxy, which may rotate. In a potential with the same
symmetry, [`mean_velocity`](../reference/api/df/mean_velocity.md) and
[`velocity_dispersion_tensor`](../reference/api/df/velocity_dispersion_tensor.md)
give their motions at a point, and
[`projected_mean_velocity`](../reference/api/df/projected_mean_velocity.md) and
[`projected_velocity_dispersion`](../reference/api/df/projected_velocity_dispersion.md)
give what an observer measures. This page explains the equations behind them,
what you assume when you use them, and where the answers can mislead you.

## The equations

Take stars of density $\nu(R, z)$ in a potential $\Phi(R, z)$, both symmetric
about the $z$ axis and about the plane $z = 0$, in a steady state. Two Jeans
equations relate their velocities to $\nu$ and $\Phi$, and there are more
unknown second moments than equations. Cappellari (2008) closes them with two
assumptions: the velocity ellipsoid lines up with $R$ and $z$ everywhere, and
the ratio $b = \langle v_R^2 \rangle / \langle v_z^2 \rangle$ is one number for
the whole population. Then

$$
\nu \langle v_z^2 \rangle =
    \int_z^\infty \nu \frac{\partial\Phi}{\partial z'} \, dz' ,
\qquad
\langle v_R^2 \rangle = b \langle v_z^2 \rangle ,
$$

$$
\nu \langle v_\phi^2 \rangle =
    b \left[ R \frac{\partial (\nu \langle v_z^2 \rangle)}{\partial R}
             + \nu \langle v_z^2 \rangle \right]
    + R \nu \frac{\partial\Phi}{\partial R} .
$$

The first equation is the weight of the stars above a point, held up by their
vertical motion. The last one gives the azimuthal motion that is left to balance
the radial force.

`galax` does not take the derivative of the integral. De Deo, Ciotti &
Pellegrini (2024) write the difference of the two horizontal moments as

$$
\nu \frac{\langle v_\phi^2 \rangle - \langle v_R^2 \rangle}{R} =
    b \int_z^\infty \left(
        \frac{\partial\nu}{\partial R} \frac{\partial\Phi}{\partial z'} -
        \frac{\partial\nu}{\partial z'} \frac{\partial\Phi}{\partial R}
    \right) dz'
    + (1 - b) \, \nu \frac{\partial\Phi}{\partial R} ,
$$

which needs only first derivatives of the density and of the potential. A
density with a jump, such as a sharp edge, has no such derivative there, and
`galax` would miss what the jump adds. The integral reaches very far out, so the
density must be correct there too, and nowhere negative. The how-to guide
[has a check](../how-to/predict-the-kinematics-of-an-inclined-disc.md#set-up-the-galaxy-and-the-stars)
for that, but not for a jump. The equation also shows where the two horizontal
moments differ. The integrand vanishes where the surfaces of constant density
follow those of constant potential, so for a spherical population in a spherical
potential with $b = 1$ they are equal.

The normalization of $\nu$ cancels, as it does in the
[spherical Jeans equation](spherical-jeans-equation.md). The potential is the
total one, and the stars can be any population in it.

## What the two parameters do

`beta_z` is
$\beta_z = 1 - 1/b = 1 - \langle v_z^2 \rangle / \langle v_R^2
\rangle$. It
compares vertical with radial motion. With a larger $\beta_z$ the stars move
more in $R$ than in $z$. The vertical motion itself does not change, because the
first equation does not contain $b$.

`kappa` divides the azimuthal motion into rotation and spread. The Jeans
equations give only $\langle v_\phi^2 \rangle$, so how much of it is ordered is
a choice:

$$
\langle v_\phi \rangle =
    \kappa \sqrt{\langle v_\phi^2 \rangle - \langle v_R^2 \rangle} .
$$

With $\kappa = 0$ the stars don't rotate and the spread in $v_\phi$ is as large
as it can be. With $\kappa = 1$ the spread in $v_\phi$ equals the spread in
$v_R$, wherever the square root exists. The sign is the sense of rotation, and
positive turns from $+x$ to $+y$.

The two parameters separate well in observations. The mean square velocity along
the line of sight,
$V_{\rm rms}^2 = \sigma_{\rm los}^2 + \langle v_{\rm los}
\rangle^2$, does not
depend on $\kappa$. So Cappellari (2008) fits $V_{\rm rms}$ first, for the mass,
the inclination and $\beta_z$, and the mean velocity afterwards, for $\kappa$.
In `galax` $V_{\rm rms}$ is `projected_velocity_dispersion` for a tracer with
`kappa=0`.

## The axes on the sky

`xy` holds positions on the sky: $x$ runs along the major axis of the projected
disc and $y$ along the projected symmetry axis. The inclination $i$ is the angle
between the line of sight and the symmetry axis, so 0 is face-on and 90 degrees
is edge-on.

The left panel shows the sky for a positive `kappa`. The right panel looks along
the $x$ axis, with the observer on the left. The symmetry axis points up and
away from the observer, so the lower half of the disc on the sky is its far
side. The stars at positive $x$ recede, and `projected_mean_velocity` is
positive there.

```python exec="on" html="on" session="explanation-axisymmetric-jeans"
import io

import matplotlib
import numpy as np

matplotlib.use("agg")
import matplotlib.pyplot as plt

i = np.deg2rad(60)
cos, sin = np.cos(i), np.sin(i)
fig, (sky, side) = plt.subplots(1, 2, figsize=(7, 3.2), layout="constrained")

# A ring of the disc at azimuth phi projects to (cos phi, -sin phi cos i)
phi = np.linspace(-np.pi / 2, np.pi / 2, 100)
for part, color, label in [(phi, "C3", "recedes"), (phi + np.pi, "C0", "approaches")]:
    sky.plot(np.cos(part), -np.sin(part) * cos, color=color, lw=2)
    middle = part.mean()
    sky.annotate(
        label,
        (np.cos(middle) * 0.62, 0),
        color=color,
        ha="center",
        va="center",
    )
for p in np.deg2rad([-80, 100]):
    ends = [(np.cos(q), -np.sin(q) * cos) for q in (p - 0.15, p + 0.15)]
    sky.annotate("", ends[1], ends[0], arrowprops={"arrowstyle": "-|>", "lw": 2})
sky.annotate("", (0, sin), (0, 0), arrowprops={"arrowstyle": "->", "color": "0.5"})
sky.text(0.05, sin, "$z$", color="0.4")
sky.set(xlabel="$x$", ylabel="$y$", title="The sky", xlim=(-1.3, 1.3), ylim=(-1, 1.1))

# Along x: the distance l from the observer across, y up
side.plot([-sin, sin], [cos, -cos], color="k", lw=3)
side.text(-sin, cos + 0.08, "disc", ha="center")
arrow = {"arrowstyle": "->", "color": "0.5"}
side.annotate("", (cos, sin), (0, 0), arrowprops=arrow)
side.text(cos + 0.05, sin, "$z$", color="0.4")
side.annotate("", (1.25, 0), (-1.25, 0), arrowprops={"arrowstyle": "->", "color": "C1"})
side.text(-1.25, 0.07, "observer", color="C1")
arc = np.linspace(0, i, 30)
side.plot(0.35 * np.cos(arc), 0.35 * np.sin(arc), color="0.5", lw=1)
side.text(0.4, 0.16, "$i$")
side.set(xlabel="along the line of sight", title="From the side")
side.set(xlim=(-1.3, 1.3), ylim=(-1, 1.1))
for ax in (sky, side):
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
buffer = io.StringIO()
fig.savefig(buffer, format="svg", bbox_inches="tight")
print(buffer.getvalue())
plt.close(fig)
```

Seen exactly face-on, the observer is on the $-z$ side and sees a positive
`kappa` turn clockwise. These are the axes of Cappellari (2008).

## When the model breaks down

The equations can give a rotation that is not a real number, or a variance that
is negative. That is easy to reach with ordinary parameters, so `galax` returns
a result and does not raise an error:

| Where                                                         | What you get                                             |
| ------------------------------------------------------------- | -------------------------------------------------------- |
| $\langle v_\phi^2 \rangle < \langle v_R^2 \rangle$ at a point | the mean velocity is 0 there, whatever $\kappa$ is       |
| The variance along $\phi$ is negative at a point              | `velocity_dispersion_tensor` holds the negative variance |
| $\langle v_\phi^2 \rangle < 0$ on part of a line of sight     | it enters the integral as it is                          |
| The whole variance along a line of sight is negative          | `projected_velocity_dispersion` is NaN                   |

The first case is common, and stars can move that way: they have more radial
than azimuthal motion, and only the rotation is set to 0. No population of stars
can have the negative moments of the other three.

Take a Miyamoto-Nagai disc in its own potential. For every constant
$\beta_z > 0$ it has a region where
$\langle v_\phi^2 \rangle < \langle v_R^2 \rangle$, and for $\beta_z > 1/6$ it
has one where $\langle v_\phi^2 \rangle$ itself is negative (De Deo et al.
2024). A population that is rounder than the potential, such as a spherical
bulge in a disc, has $\langle v_\phi^2 \rangle < \langle v_R^2 \rangle$ already
at $\beta_z = 0$, and there it doesn't rotate for any `kappa`. If the bulge is
small, $\langle v_\phi^2 \rangle$ itself can be negative at $\beta_z = 0$.

A projection averages over the line of sight, so it can look normal when part of
the model is unphysical. To check a model, compute the eigenvalues of
`velocity_dispersion_tensor` over the region that you care about. They must all
be positive.
[How to predict the kinematics of an inclined disc](../how-to/predict-the-kinematics-of-an-inclined-disc.md#check-that-the-model-is-physical)
shows how. Positive variances are necessary, and they still don't prove that a
distribution function exists.

## The direction of the velocity ellipsoid

This model lines the ellipsoid up with $R$ and $z$. Cappellari (2008) calls that
accurate near the plane of the disc and near the symmetry axis, and appropriate
for spiral galaxies. In the fast-rotating early-type galaxies that the paper
models, the ellipsoid is closer to pointing at the centre. The choice can matter
little for the mass: Cappellari (2020) modelled 260 early-type galaxies with
both alignments, and found statistically indistinguishable slopes of the total
density.

`galax` has only the alignment with $R$ and $z$. It needs one integral for each
point. The equations for the other alignment are different, so that would be
another tracer type.

## How accurate it is

Both integrals, along $z$ and along the line of sight, are Gauss-Legendre rules
of fixed `order`, 96 by default. The line of sight is split where it is closest
to the centre and where it crosses the plane $z = 0$, because a thin disc is a
narrow spike there. The tests compare the results with closed forms for
Miyamoto-Nagai discs of scale length $a$ whose scale height is 1, 0.1 and 0.01
times $a$, at six inclinations from 5 to 90 degrees and at distances from
$0.004 a$ to $10 a$ from the centre:

- $V_{\rm rms}$ has a relative error below $10^{-5}$ for $\beta_z$ of $-0.3$, 0
  and 0.2.
- For $\kappa = 1$ the mean and the dispersion are wrong by less than $10^{-5}$
  of $V_{\rm rms}$ for $\beta_z \leq 0$, and by less than $10^{-3}$ for
  $\beta_z = 0.2$.

Within about 0.1 degree of edge-on, at inclinations between the tested ones, the
errors can be a few times larger.

The error for $\kappa = 1$ is larger for $\beta_z = 0.2$ because these discs
then have a place where $\langle v_\phi^2 \rangle = \langle v_R^2 \rangle$. The
rotation switches off there like a square root, and a fixed rule does not know
where that is. A tracer with a rounder part, such as a disc with a bulge, can
have such a place at $\beta_z \leq 0$ too.

The effect on gradients is worse. The slope of a square root is infinite where
it starts, so if a node lands close to that place, the gradient of the mean
velocity, or of the dispersion of a rotating tracer, can be wrong. A higher
`order` does not cure it, because it can bring a node closer. The gradient in
`kappa` is not affected, and neither is any gradient of $V_{\rm rms}$. That is
the second reason to fit $V_{\rm rms}$ first.

Very near the centre the nodes that reach the scale height are few, so the
result loses accuracy there. It also loses accuracy more than about $10^3$ scale
heights from the centre, where the disc is a very narrow spike.

In float32 the results for a disc in a halo are within $10^{-5}$ of
$V_{\rm rms}$ of the float64 ones, from 0.01 to 10 kpc and for lengths in kpc or
in pc. Closer in and further out float32 gets worse. In float32 each integral
along $z$ stops at a height of about $2 \times 10^5$ times the distance between
the line of sight and the centre, because some densities leave its range further
out. Take gradients in float64. In float32 they can be NaN where the result
itself is accurate, for common densities such as those of Hernquist and Plummer
models.

## References

- Cappellari, M. 2008, MNRAS, 390, 71
  ([arXiv:0806.0042](https://arxiv.org/abs/0806.0042))
- Cappellari, M. 2020, MNRAS, 494, 4819
  ([arXiv:1907.09894](https://arxiv.org/abs/1907.09894))
- De Deo, L., Ciotti, L., & Pellegrini, S. 2024, MNRAS, 530, 1796
  ([arXiv:2404.07023](https://arxiv.org/abs/2404.07023))
