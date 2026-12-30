"""Staeckel fudge (Binney 2012; Sanders 2012), ported from gala.

The focal distance follows gala's ``get_staeckel_fudge_delta``
(https://github.com/adrn/gala/pull/649). The array core is in
`_staeckel_prolate` (prolate coordinates, integrals of motion, F(tau)),
`_staeckel_limits` (turning points, tangents, Taylor coefficients) and
`_staeckel_aaf` (the quadrature: actions, frequencies and angles).
"""

__all__ = ["StaeckelFudge"]

import functools as ft

from jaxtyping import Array
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from plum import dispatch

import unxt as u

import galax.coordinates as gc
from ._parse import _ustrip, parse_qpt, parse_w, wrap_result
from ._staeckel_aaf import phi_rz, staeckel_aaf
from ._utils import safe_sqrt
from .result import ActionsAnglesFrequencies
from galax.potential import AbstractPotential, SpatialSymmetry


def _delta_single(pot: Any, xyz: Array, t: Array) -> Array:
    """Focal distance at one point; NaN where Delta^2 < 0 or d2Phi/dRdz == 0.

    ``d2Phi/dRdz == 0`` covers separable potentials and, for a potential
    smooth and symmetric about the plane, z = 0. R = 0 is NaN on its own (0/0).
    As in gala, the cylindrical derivatives are taken at (x, y, z) in the local
    (R, z) basis, from one ``jax.linearize`` of the gradient. The output is
    ``stop_gradient``-ed and the final ``where`` sets the NaNs, so the x/0, 0/0
    and sqrt(<0) intermediates need no guards.
    """
    x, y, z = xyz[0], xyz[1], xyz[2]
    R = jnp.hypot(x, y)
    e_R = jnp.stack([x / R, y / R, jnp.zeros_like(z)])
    e_z = jnp.zeros_like(xyz).at[2].set(1)
    grad, hvp = jax.linearize(lambda q: pot._gradient(q, t), xyz)  # noqa: SLF001
    H_eR, H_ez = hvp(e_R), hvp(e_z)
    dPhi_dR = grad[0] * e_R[0] + grad[1] * e_R[1]
    dPhi_dz = grad[2]
    d2Phi_dR2 = H_eR[0] * e_R[0] + H_eR[1] * e_R[1]
    d2Phi_dz2 = H_ez[2]
    d2Phi_dRdz = H_eR[2]

    # Sanders (2012) eq. 9, with the sign convention such that
    # Delta^2 = a^2 - c^2 > 0 for the Kuzmin-Kutuzov potential (as in galpy;
    # Sanders' printed sign differs). Evaluated as Delta^2 / r^2, from R / r,
    # z / r and dPhi / r: every term is then O(1) or of the Hessian's size,
    # where R^2 itself overflows float32 in SI units (R ~ 1e20 m).
    r = jnp.hypot(R, z)
    R_, z_ = R / r, z / r
    gR, gz = dPhi_dR / r, dPhi_dz / r
    num = 3 * z_ * gR - 3 * R_ * gz + R_ * z_ * (d2Phi_dR2 - d2Phi_dz2)
    degenerate = (R == 0) | (d2Phi_dRdz == 0)  # 0/0 or x/0
    a2_c2 = z_**2 - R_**2 + num / d2Phi_dRdz

    # Zero |Delta^2| < 1e3 eps S (gala's |Delta^2| < 1e-12, made unit-free),
    # with S the size of the terms of eq. 9 that cancel, so the relative error
    # is ~ eps S / (2 Delta^2). S >= r^2 for a spherical Phi with Phi' > 0, so
    # R^2 + z^2 is omitted (all of it in units of r^2, like `a2_c2`). Spherical
    # round-off is <~ 1.5 eps S for every spherical built-in from 1e-8 to 1e8
    # scale lengths, so 1e3 keeps a wide margin; the tests pin the factor to
    # (316, ~2400], the upper side set by the float32 Kuzmin-Kutuzov far
    # points.
    scale = (
        jnp.abs(3 * z_ * gR)
        + jnp.abs(3 * R_ * gz)
        + jnp.abs(R_ * z_) * (jnp.abs(d2Phi_dR2) + jnp.abs(d2Phi_dz2))
    ) / jnp.abs(d2Phi_dRdz)
    tol = 1e3 * jnp.finfo(a2_c2.dtype).eps  # type: ignore[no-untyped-call]
    a2_c2 = jnp.where(jnp.abs(a2_c2) < tol * scale, 0.0, a2_c2)

    # NaN where the potential's derivatives are not to be trusted, e.g. from
    # subnormal autodiff intermediates near underflow. d2Phi/dRdz taken along
    # e_R then z and along e_z then R must agree to sqrt(eps) of the Hessian
    # (every built-in agrees to <~ 5 eps, float32 and float64), and must not
    # be subnormal.
    finfo = jnp.finfo(a2_c2.dtype)  # type: ignore[no-untyped-call]
    d2Phi_dzdR = H_ez[0] * e_R[0] + H_ez[1] * e_R[1]
    h = jnp.max(jnp.abs(jnp.stack([gR, gz, d2Phi_dR2, d2Phi_dz2, d2Phi_dRdz])))
    asymmetric = jnp.abs(d2Phi_dRdz - d2Phi_dzdR) > jnp.sqrt(finfo.eps) * h
    unreliable = asymmetric | (jnp.abs(d2Phi_dRdz) < finfo.tiny)
    bad = degenerate | (a2_c2 < 0) | unreliable
    return jax.lax.stop_gradient(jnp.where(bad, jnp.nan, r * jnp.sqrt(a2_c2)))


@ft.partial(jax.jit, inline=True)
def _delta(pot: Any, q: Array, t: Array) -> Array:
    """Batched ``delta`` on bare arrays in ``pot.units``; ``q`` (..., 3), ``t`` (...).

    The result is a length in ``pot.units["length"]``. A potential declaring
    `SpatialSymmetry.SPHERICAL` is already separable in spherical coordinates, the
    Delta = 0 limit of the spheroidal ones, so it gets exactly 0 everywhere --
    plane, axis and origin included -- without the Hessian, whose round-off
    eq. 9 would otherwise amplify.
    """
    if pot.spatial_symmetry == SpatialSymmetry.SPHERICAL:  # static: no retrace
        shape = jnp.broadcast_shapes(q.shape[:-1], t.shape)
        return jnp.zeros(shape, dtype=jnp.result_type(q, t))
    f = ft.partial(_delta_single, pot)
    for _ in t.shape:
        f = jax.vmap(f)
    return f(q, t)


@dispatch
def staeckel_fudge_delta(pot: AbstractPotential, q: Any, t: Any, /) -> Any:
    """Focal distance from positions and time."""
    q, _, t, as_quantity = parse_qpt(pot, q, None, t)
    delta = _delta(pot, q, t)
    return u.Q(delta, pot.units["length"]) if as_quantity else delta


@dispatch
def staeckel_fudge_delta(
    pot: AbstractPotential, w: gc.AbstractPhaseSpaceCoordinate, /
) -> Any:
    """Focal distance of a phase-space coordinate or orbit."""
    q, _, t = parse_w(pot, w)
    return u.Q(_delta(pot, q, t), pot.units["length"])


class StaeckelFudge(eqx.Module):
    """Actions, angles and frequencies by the Staeckel fudge.

    The Staeckel fudge (Binney 2012), for `actions_angles_freqs`, treats the
    potential as if it were separable in prolate spheroidal coordinates with
    focal distance Δ, and evaluates the action integrals of Sanders (2012),
    eqs. A1 and A3-A12, by Gauss-Legendre quadrature, following gala. For a
    potential that is Staeckel in those coordinates (Kuzmin-Kutuzov with
    Δ² = a² - c²) the results are its exact actions, angles and frequencies.

    It works point by point: ``q``, ``p`` of shape (..., 3) with ``t``
    broadcast against the batch shape, or a phase-space coordinate or orbit
    ``w``. ``pot`` must be axisymmetric about the z axis and even in z: one
    that declares a symmetry without rotation about z raises `ValueError`,
    and one that declares none is assumed axisymmetric.

    Parameters
    ----------
    delta : Quantity[length] or Array, shape (...)
        The focal distance Δ, broadcast against the batch shape, e.g. from
        `staeckel_fudge_delta` per point, or its median over an orbit (see
        there). One Δ per orbit of shape (N, T) has shape (N, 1)
        (``keepdims=True``); note that Δ of shape (N, 1) against ``q`` of
        shape (N, 3) broadcasts to (N, N). A bare array is in ``pot.units``.
        Δ ≤ 0 uses gala's near-spherical fallback, Δ = 1e-4 r. Traced: under
        `jax.jit` a new Δ of the same shape and dtype does not recompile.

    Notes
    -----
    The result has actions (J_R, J_φ = L_z, J_z), angles (θ_R, θ_φ, θ_z) in
    [0, 2π) and frequencies (Ω_R, Ω_φ, Ω_z), each of shape (..., 3), and
    ``info`` None. They are Quantities if any input is one, ``delta``
    included, and always for ``w``. Unbound and invalid points, a
    non-finite Δ or ``t``, Δ ≤ 0 at the origin (where the fallback is 0),
    and orbits held on the z axis inside the foci give NaN for all but J_φ.

    - Tested bounds. Kuzmin-Kutuzov at its own Δ: J_R, J_z and Ω match a
      30-digit mpmath evaluation of the same integrals to rtol 1e-8, and the
      angles along an integrated orbit advance as Ω t to 1e-6 rad. Isochrone
      with Δ = 0, on orbits with pericentre at least 0.15 of the apocentre:
      actions and frequencies match the exact transform to 1e-6 of their
      largest component, angles to 1e-6 rad.
    - gala's and agama's fudge at the same Δ (Miyamoto-Nagai and
      `~galax.potential.MilkyWayPotential2022`) agree to 1e-4 of each
      action's and 1e-5 of each frequency's largest value over the tested
      orbits, and to 3e-5 rad. Both pick their Gauss-Legendre order per
      orbit; this method always uses 32.
      galpy's ``actionAngleStaeckel`` agrees on Kuzmin-Kutuzov; in other
      potentials its fudge holds a different coordinate fixed, and differs.
    - In other potentials the actions are approximate. Along the tested
      disk orbits, with Δ the orbit's median `staeckel_fudge_delta`, J_R
      varies by under 10% (Miyamoto-Nagai) and 3% (MilkyWayPotential2022)
      and J_z by under 1%.
    - XLA drops the angle quadrature when only the actions are used.
    - An orbit that does not reach the plane (I₃ < 0) covers [ν_min, ν_max]
      once per z period, so its J_z is (1/π) ∫ p dν over that range, where
      an orbit that crosses the plane has (2/π) ∫ p dν from 0. J_z so jumps
      by a factor of 2 across I₃ = 0, a separatrix.
    - Undefined angles follow the isochrone rule of `actions_angles_freqs`,
      gradients included: θ_R = 0 on a circular orbit, with zero gradient;
      θ_z by its ψ = π/2 rule on a planar orbit, whose gradient follows the
      in-plane phase and is zero out of the plane. At L_z = 0, θ_φ is the
      longitude of the ascending node. Ω_z on a planar orbit is its limit
      as J_z → 0 (gala gives 0).
    - The ν integrals are taken at z ≥ 0, so Φ is assumed even in z, as in
      gala.
    - An orbit that passes within Δ of the centre is described as one
      crossing the focal segment, and its J_z and Ω_z are those of that
      family: with Δ = 0 that is an isochrone orbit with pericentre inside
      1e-4 r. Where |L_z| is so small that ν_max rounds to Δ², Ω_φ is that
      of L_z = 0, and θ_φ can differ by π from its value at L_z = 0, which
      adds the ascending node. An orbit held on
      the z axis inside the foci (R = 0 and v_R = 0) keeps λ = Δ², and its
      frequencies are undefined in these coordinates.
    - Orbits whose pericentre is small against their apocentre lose
      accuracy, at any Δ. There λ_min comes within a small fraction of the
      λ range of Δ², and 32 Gauss-Legendre points in θ do not resolve the
      integrand next to that turning point. J_R, Ω_φ and θ_φ are affected,
      and when Δ is small against the orbit (Δ ≤ 0, or a near-spherical
      potential) Ω_z and θ_z too. The error broadly grows as the pericentre
      shrinks, though not monotonically. On the tested Kuzmin-Kutuzov
      orbits with |L_z| = 0.01 kpc² Myr⁻¹, J_R is within 3e-5 and Ω_φ
      within 1e-3 of mpmath. On the tested isochrone orbit at Δ = 0 with
      pericentre at 0.023 of its apocentre, the actions are within 1e-5,
      the frequencies within 1e-4 and the angles within 1e-4 rad of the
      exact transform. More eccentric orbits, such as halo orbits with a
      pericentre of a kpc or less and an apocentre of tens of kpc, can do
      worse than these bounds. On orbits near the z axis ν_max
      comes close to Δ² instead, and J_z loses accuracy the same way: on
      the tested orbit through R = 0.3 kpc, z = 4 kpc with
      |L_z| = 1e-3 kpc² Myr⁻¹, J_z and Ω_φ are within 1e-5 of mpmath.
    - jit and vmap work. Pass one flat batch rather than an outer `jax.vmap`:
      the near-shell, near-planar and ν_min passes are computed on the
      lanes that need them, which an outer vmap undoes.
    - First derivatives (forward and reverse) are supported, with respect
      to ``q``, ``p``, ``delta`` and the potential's parameters. Second
      derivatives (`jax.hessian`, a jvp of a grad) are wrong: the turning
      points are solved on frozen inputs and only their first-order
      tangents are reattached.
    - float64 only: enable ``jax_enable_x64``. ``q`` and ``p`` both float32
      raise `TypeError`; Δ is promoted to float64.

    References
    ----------
    Binney J., 2012, MNRAS, 426, 1324.
    Sanders J. L., 2012, MNRAS, 426, 128.
    gala's ``find_actions_staeckel_fudge``
    (https://github.com/adrn/gala/pull/649).

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp
    >>> import galax.actionangle as ga
    >>> pot = gp.KuzminKutuzovPotential(m_tot=u.Q(1e11, "Msun"), a=u.Q(3.0, "kpc"),
    ...                                 c=u.Q(1.0, "kpc"), units="galactic")
    >>> res = ga.actions_angles_freqs(pot, u.Q([8.0, 0, 1.0], "kpc"),
    ...                               u.Q([10.0, 180, 30], "km/s"), u.Q(0.0, "Myr"),
    ...                               ga.StaeckelFudge(u.Q(8.0**0.5, "kpc")))
    >>> res.actions.shape, str(res.actions.unit), str(res.freqs.unit), res.info
    ((3,), 'kpc2 / Myr', 'rad / Myr', None)
    """  # noqa: RUF002

    delta: Any


# Declared symmetries with rotation about z; NONE (undeclared) runs too.
_AXISYMMETRIC = frozenset(
    {
        SpatialSymmetry.NONE,
        SpatialSymmetry.SPHERICAL,
        SpatialSymmetry.ZROTATION,
        SpatialSymmetry.ZROTATION_ZREFLECTION,
    }
)


@jax.jit
def _flat(pot: Any, w6: Array, delta: Array, t: Array) -> tuple[Array, Array, Array]:
    """`staeckel_aaf` of a flat batch, with Delta <= 0 sent to 1e-4 r."""
    r = safe_sqrt(jnp.sum(w6[:, :3] ** 2, axis=-1))
    # a non-finite Delta or t gives D2 = NaN (NaN out) from safe placeholders,
    # so neither phi(R, z, t) nor Delta**2 puts NaN into a gradient
    ok = jnp.isfinite(delta) & jnp.isfinite(t)
    t, delta = jnp.where(ok, t, 0.0), jnp.where(ok, delta, 1.0)
    delta = jnp.where(delta <= 0, 1e-4 * r, delta)
    phiz = phi_rz(jax.tree.map(jax.lax.stop_gradient, pot))
    d2 = jnp.where(ok, delta * delta, jnp.nan)
    return staeckel_aaf(phi_rz(pot), phiz, w6, d2, t)


def _aaf(
    pot: AbstractPotential, q: Array, p: Array, t: Array, delta: Any
) -> tuple[Array, Array, Array]:
    """Batched `_flat` on bare arrays in ``pot.units``; ``q``, ``p`` (..., 3)."""
    if pot.spatial_symmetry not in _AXISYMMETRIC:  # static
        msg = (
            "the Staeckel fudge needs a potential symmetric under rotation about z;"
            f" {type(pot).__name__} declares {pot.spatial_symmetry!r}"
        )
        raise ValueError(msg)
    delta = _ustrip(pot.units, "length", delta)
    batch = jnp.broadcast_shapes(t.shape, delta.shape)
    w6 = jnp.broadcast_to(jnp.concat([q, p], axis=-1), (*batch, 6)).reshape(-1, 6)
    flat = [jnp.broadcast_to(x, batch).reshape(-1) for x in (delta, t)]
    out = _flat(pot, w6, *flat)
    return tuple(x.reshape(*batch, 3) for x in out)


@dispatch
def actions_angles_freqs(
    pot: AbstractPotential, q: Any, p: Any, t: Any, method: StaeckelFudge, /
) -> ActionsAnglesFrequencies:
    """By the Staeckel fudge, from positions, velocities and time."""
    q, p, t, as_quantity = parse_qpt(pot, q, p, t)
    as_quantity = as_quantity or isinstance(method.delta, u.AbstractQuantity)
    return wrap_result(*_aaf(pot, q, p, t, method.delta), pot, as_quantity)


@dispatch
def actions_angles_freqs(
    pot: AbstractPotential, w: gc.AbstractPhaseSpaceCoordinate, method: StaeckelFudge, /
) -> ActionsAnglesFrequencies:
    """By the Staeckel fudge, of a phase-space coordinate or orbit."""
    q, p, t = parse_w(pot, w)
    return wrap_result(*_aaf(pot, q, p, t, method.delta), pot, as_quantity=True)
