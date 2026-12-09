"""Koposov et al. (2023): the Milky Way dark-matter halo."""

__all__ = ["doi_10_1093_mnras_stad551"]

from typing import Any

import equinox as eqx
import jax

import coordinax.ops as cxo
import quaxed.numpy as jnp

from galax.potential._src.base import default_constants
from galax.potential._src.builtin.flattened_gnfw import flattened_gnfw_halo
from galax.potential._src.utils import asfloat
from galax.potential._src.xfm.xop import TransformedPotential


def doi_10_1093_mnras_stad551(
    m_nfw: Any,
    r_s: Any,
    /,
    *,
    q: Any = 0.55,
    gamma: Any = 1.27,
    beta: Any = 2.97,
    axis: Any = (0.0, 0.0, 1.0),
    l_max: int = 12,
    n_r: int = 128,
    units: Any,
    constants: Any = default_constants,
) -> TransformedPotential:
    r"""Milky Way dark-matter halo of Koposov et al. (2023).

    Koposov, Erkal, Li et al. (2023, MNRAS 521, 4936; Sec. 5.1, Eqs. 7-12)
    model the halo as a generalized NFW with a Gaussian cutoff at
    :math:`r_\mathrm{cut} = 500` kpc, flattened in the density by a constant
    axis ratio ``q`` along a free symmetry axis. This returns
    `galax.potential.flattened_gnfw_halo` with ``q_in = q_out = q``, rotated so
    that its :math:`z`-axis points along ``axis``.

    ``q``, ``gamma`` and ``beta`` default to the oblate fit of their Table 2.
    ``gamma = 1``, ``beta = 3`` and ``q = 1`` give an NFW halo with the same
    cutoff.

    **Mass.** ``m_nfw`` is their :math:`M_\mathrm{NFW}` (Eq. 8), which fixes
    :math:`c_\mathrm{NFW} = 15`, so the characteristic mass of
    `galax.potential.flattened_gnfw_halo` is

    .. math::

        m = \frac{M_\mathrm{NFW}}
                 {\ln(1 + c_\mathrm{NFW}) - c_\mathrm{NFW} / (1 + c_\mathrm{NFW})}
          \approx M_\mathrm{NFW} / 1.8351.

    **Axis.** ``axis`` is their :math:`(x_\mathrm{NFW}, y_\mathrm{NFW},
    z_\mathrm{NFW})`, as Cartesian components rather than the :math:`(l, b)`
    of their Table 2; it need not be normalized, but it must have shape ``(3,)``
    and be finite and nonzero (otherwise it raises, also under ``jax.jit``). Its
    components may have any magnitude down to the smallest normal float, since
    XLA flushes smaller ones to zero; a smaller component next to a normal one
    is treated as zero without an error. ``axis`` and ``-axis`` give the same
    halo.
    The returned `galax.potential.TransformedPotential` moves the z-aligned halo by the
    smallest active rotation (Rodrigues' formula) that turns its :math:`z`-axis
    onto ``axis`` or ``-axis``, whichever has :math:`z \ge 0`. Its inverse,
    like their :math:`R` (Eq. 12, :math:`\mathbf{x}' = R\,\mathbf{x}` in Eq. 9,
    reading Eq. 10 as the two-argument arctangent), takes that axis to
    :math:`z'`; the two differ
    only by a rotation about the axis, which leaves the axisymmetric halo
    unchanged. Unlike the angles of their Eqs. 10-11, this rotation is smooth
    at :math:`\pm\hat{z}`, so derivatives with respect to ``axis`` stay finite
    there.

    Koposov et al. evaluate the halo with GalPot (Dehnen & Binney 1998); here
    it is a multipole expansion (see `galax.potential.flattened_gnfw_halo` for
    its accuracy).

    The arguments that can be traced by `jax.jit` or differentiated through are
    those of `galax.potential.flattened_gnfw_halo`, and ``axis``.

    References
    ----------
    - Koposov, S. E., Erkal, D., Li, T. S., et al. 2023, MNRAS, 521, 4936,
      `doi:10.1093/mnras/stad551 <https://doi.org/10.1093/mnras/stad551>`_,
      `arXiv:2211.04495 <https://arxiv.org/abs/2211.04495>`_.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    Their Table 2's oblate :math:`M_\mathrm{NFW}` and :math:`r_s`, with the
    default ``q``, ``gamma`` and ``beta`` and an illustrative axis:

    >>> halo = gp.papers.doi_10_1093_mnras_stad551(
    ...     u.Q(11.22e11, "Msun"), u.Q(16.1, "kpc"),
    ...     axis=[0.2, 0.4, 0.9], units="galactic")
    >>> halo.potential(u.Q([8.0, 0.0, 1.0], "kpc"), u.Q(0.0, "Gyr")).round(5)
    Q(-0.1026, 'kpc2 / Myr2')
    """
    n = asfloat(axis)
    if n.shape != (3,):  # a static check, so it also holds under jit
        msg = f"axis must be a 3-vector, got shape {n.shape}"
        raise ValueError(msg)
    # Scale by the largest component first, so a direction of any magnitude has
    # a norm that neither overflows nor underflows. XLA reads a subnormal float as
    # zero, so a component below the smallest normal float counts as zero here.
    scale = jnp.max(jnp.abs(n))
    n = eqx.error_if(
        n,
        ~(jnp.isfinite(scale) & (scale > 0)),
        "axis must be finite and nonzero (a subnormal float counts as zero)",
    )
    # The direction does not depend on the scale, so its derivative is zero; leaving
    # it out keeps the gradient finite where 1 / scale**2 would over- or underflow.
    n = n / jax.lax.stop_gradient(scale)

    c = 15.0
    halo = flattened_gnfw_halo(
        m_nfw / (jnp.log(1 + c) - c / (1 + c)),
        r_s,
        gamma=gamma,
        beta=beta,
        q_in=q,
        q_out=q,
        l_max=l_max,
        n_r=n_r,
        units=units,
        constants=constants,
    )
    n = n / jnp.linalg.norm(n)
    n = jnp.where(n[2] < 0, -n, n)  # same halo; keeps away from the pole at -z
    k = jnp.array([[0.0, 0.0, n[0]], [0.0, 0.0, n[1]], [-n[0], -n[1], 0.0]])
    rot = jnp.eye(3, dtype=n.dtype) + k + k @ k / (1.0 + n[2])  # active, takes z to n
    return TransformedPotential(base_potential=halo, xop=cxo.GalileanRotation(rot))
