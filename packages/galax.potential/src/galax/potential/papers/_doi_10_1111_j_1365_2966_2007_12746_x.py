"""Vogelsberger et al. (2008): the triaxial NFW halo whose shape varies with radius."""

__all__ = ["doi_10_1111_j_1365_2966_2007_12746_x"]

from dataclasses import replace

from typing import Any, final

import equinox as eqx
import jax

import coordinax.ops as cxo
import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

from galax.potential._src.base import default_constants
from galax.potential._src.builtin.nfw.base import NFWPotential
from galax.potential._src.symmetry import TimeSymmetry
from galax.potential._src.utils import (
    safe_vector_norm,
    ustrip_float,
)
from galax.potential._src.xfm.xop import TransformedPotential, time_symmetry_kept


@final
class _TriaxialToSpherical(cxo.AbstractOperator):  # type: ignore[misc]
    r"""Move points along their rays so that a sphere becomes the paper's halo shape.

    With the semi-axes $(a, b, c)$ and $r_E = |(x/a, y/b, z/c)|$, the pull-back
    $T(\mathbf{x}) = (\tilde{r} / r)\, \mathbf{x}$ has the norm
    $\tilde{r} = (r_a + r)\, r_E / (r_a + r_E)$ of Eq. 35, so $\Phi_\mathrm{NFW}$ at
    $T(\mathbf{x})$ is the paper's potential. The operator ``inverted=False`` is the
    active map $F = T^{-1}$ (it takes the sphere to the halo), and ``inverse`` is $T$.
    Along a ray $F$ solves $s r^2 + s (r_a - \rho) r - \rho r_a = 0$, with
    $s = r_E / r$ and $\rho = |F(\mathbf{x})|$.
    """

    axes: jax.Array
    """Semi-axes $(a, b, c)$ along $x$, $y$, $z$, dimensionless, shape ``(..., 3)``."""
    r_a: u.AbstractQuantity
    """Transition radius, a length."""
    inverted: bool = eqx.field(default=False, static=True)
    """Whether this is the pull-back $T$ instead of the active map $F$."""

    @property
    def is_inertial(self) -> bool:
        """The map is not a Galilean transformation."""
        return False

    @property
    def inverse(self) -> "_TriaxialToSpherical":
        """The inverse operator."""
        return replace(self, inverted=not self.inverted)

    @cxo.AbstractOperator.__call__.dispatch(precedence=1)  # type: ignore[misc]
    def __call__(
        self: "_TriaxialToSpherical",
        t: u.AbstractQuantity,
        q: u.AbstractQuantity,
        /,
    ) -> tuple[u.AbstractQuantity, u.AbstractQuantity]:
        """Move the positions ``q`` of shape ``(..., 3)``; the time is unchanged."""
        unit = q.unit
        x = u.ustrip(AllowValue, unit, q)
        axes = self.axes
        r_a = u.ustrip(AllowValue, unit, self.r_a)
        # s = r_E / r is the ratio along the ray. The map is homogeneous of degree
        # one but not linear, so it has no derivative at x = 0; there we take s = 1,
        # which gives a zero gradient and Hessian.
        r = safe_vector_norm(x)
        at_origin = jnp.all(x == 0, axis=-1)
        x_safe = jnp.where(
            at_origin[..., None], 1.0, x
        )  # keeps the unused branch finite
        # s is homogeneous of degree 0, so dividing x by its largest component keeps
        # every derivative exact, and keeps 1 / r^3 from underflowing near the origin.
        x_n = x_safe / jax.lax.stop_gradient(
            jnp.max(jnp.abs(x_safe), axis=-1, keepdims=True)
        )
        s = jnp.where(
            at_origin,
            1.0,
            safe_vector_norm(x_n / axes) / safe_vector_norm(x_n),
        )
        if self.inverted:  # T: |T x| = r~ = (r_a + r) r_E / (r_a + r_E)
            scale = (r_a + r) * s / (r_a + s * r)
        else:  # F = T^-1: the radius along the ray whose r~ is rho = |x|
            b = s * (r_a - r)
            root = jnp.sqrt(b**2 + 4 * s * r * r_a)
            # Two forms of the positive root, each free of cancellation.
            along = jnp.where(b > 0, 2 * r * r_a / (b + root), (root - b) / (2 * s))
            scale = along / r
        return t, u.Q(scale[..., None] * x, unit)


@time_symmetry_kept.dispatch  # type: ignore[misc]
def time_symmetry_kept(xop: _TriaxialToSpherical, base: Any, /) -> TimeSymmetry:  # noqa: ARG001
    """Return `STATIC` for a static base: the map doesn't depend on time."""
    static = base.time_symmetry is TimeSymmetry.STATIC
    return TimeSymmetry.STATIC if static else TimeSymmetry.NONE


def doi_10_1111_j_1365_2966_2007_12746_x(
    m: Any,
    r_s: Any,
    /,
    *,
    a: Any = 1.0,
    b: Any = 1.0,
    c: Any = 1.0,
    r_a: Any = None,
    units: Any,
    constants: Any = default_constants,
) -> TransformedPotential:
    r"""NFW halo of Vogelsberger et al. (2008) with a radius-dependent shape.

    Vogelsberger, White, Helmi & Springel (2008, MNRAS 385, 236; Sec. 6,
    Eqs. 35-36) replace the radius in the NFW potential by

    $$
    \tilde{r} = \frac{(r_a + r)\, r_E}{r_a + r_E}, \qquad
    r_E = \sqrt{(x/a)^2 + (y/b)^2 + (z/c)^2},
    $$

    where $r$ is the spherical radius and $\Phi = \Phi_\mathrm{NFW}(\tilde{r})$.
    The isopotentials are ellipsoids with axes $(a, b, c)$ well inside $r_a$ and
    nearly spheres well outside it, as in the simulated halos of Hayashi et al.
    (2007). This returns `galax.potential.TransformedPotential` of an
    `galax.potential.NFWPotential` under an operator that moves each point along
    its ray to the radius $\tilde{r}$.

    **Mass.** ``m`` and ``r_s`` are those of `galax.potential.NFWPotential`; the
    paper fixes a concentration $r_{200} / r_s = 7$ but no mass. When ``r_a`` is not
    given, ``r_s`` must be a length or a plain number, not a time-dependent
    parameter.

    **Axes.** ``a``, ``b`` and ``c`` are the paper's semi-axes, which it requires
    to satisfy $a^2 + b^2 + c^2 = 3$. Only their ratios matter, so they are
    rescaled to meet that condition; they are dimensionless, finite and positive
    (otherwise it raises, also under `jax.jit`). The defaults give a sphere. The paper's
    example $(a, b, c) = (1.18, 0.92, 0.85)$ is rounded, with $a^2 + b^2 + c^2 =
    2.96$, so it is rescaled by 0.65%. The deleted
    ``Vogelsberger08TriaxialNFWPotential`` fixed $a = 1$ and tied
    $c^2 = 3 - b^2$, so its numbers differ from this function's.

    **Transition radius.** ``r_a`` is a finite, positive length. The default
    ``None`` is ``r_s``, the paper's example.

    The density is $\nabla^2 \Phi / (4 \pi G)$ of the potential, found by
    automatic differentiation. It can be negative for strongly triaxial settings;
    the paper checked that it is positive for its example only.

    References
    ----------
    - Vogelsberger, M., White, S. D. M., Helmi, A., & Springel, V. 2008, MNRAS,
      385, 236,
      [doi:10.1111/j.1365-2966.2007.12746.x](https://doi.org/10.1111/j.1365-2966.2007.12746.x),
      [arXiv:0711.1105](https://arxiv.org/abs/0711.1105).

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    Their example, with $r_a = r_s$:

    >>> halo = gp.papers.doi_10_1111_j_1365_2966_2007_12746_x(
    ...     u.Q(1e12, "Msun"), u.Q(10.0, "kpc"),
    ...     a=1.18, b=0.92, c=0.85, units="galactic")
    >>> halo.potential(u.Q([8.0, 0.0, 1.0], "kpc"), u.Q(0.0, "Gyr")).round(5)
    Q(-0.33741, 'kpc2 / Myr2')
    """
    units = u.unitsystem(units)
    nfw = NFWPotential(m, r_s, units=units, constants=constants)

    axes = jnp.stack([ustrip_float("", v) for v in (a, b, c)], axis=-1)
    axes = eqx.error_if(
        axes,
        ~jnp.all(jnp.isfinite(axes) & (axes > 0)),
        "a, b and c must be finite and positive",
    )
    axes = axes * jnp.sqrt(3 / jnp.sum(axes**2, axis=-1, keepdims=True))

    r_a = r_s if r_a is None else r_a
    r_a = ustrip_float(units["length"], r_a)
    r_a = eqx.error_if(
        r_a, ~(jnp.isfinite(r_a) & (r_a > 0)), "r_a must be finite and positive"
    )
    # The potential's precision is that of its arrays together, so a float64 shape
    # must not promote a float32 `m` and `r_s`.
    dtype = jnp.result_type(
        *(x for x in jax.tree.leaves(nfw) if eqx.is_inexact_array(x))
    )
    r_a = u.Q(r_a.astype(dtype), units["length"])
    axes = axes.astype(dtype)
    return TransformedPotential(
        base_potential=nfw, xop=_TriaxialToSpherical(axes=axes, r_a=r_a)
    )
