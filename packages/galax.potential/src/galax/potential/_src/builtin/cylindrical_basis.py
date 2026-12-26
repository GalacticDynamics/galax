"""Azimuthal-harmonic expansion with tables on a meridional (R, z) grid."""

__all__ = ["CylindricalBasisPotential"]

import functools as ft
from dataclasses import KW_ONLY

from jaxtyping import Array
from typing import Any, final

import equinox as eqx
import interpax
import jax

import quaxed.numpy as jnp
import unxt as u
from xmmutablemap import ImmutableMap

import galax.potential.custom_types as gt
from galax.potential._src.base import default_constants
from galax.potential._src.base_single import AbstractSinglePotential
from galax.potential._src.builtin.multipole import _outer_harmonic_sum
from galax.potential._src.harmonic.spline import eval_hermite_2d, fit_quintic_d2
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.utils import ustrip_float


@final
class CylindricalBasisPotential(AbstractSinglePotential):
    r"""Azimuthal-harmonic expansion whose meridional basis is tabulated.

    .. math::

        \Phi(R, z, \phi, t) = \sum_{n, m} \left[ S_{nm}(t)\, \cos m\phi
            + T_{nm}(t)\, \sin m\phi \right] \Phi_{nm}(R, z)

    with the tables :math:`\Phi_{nm}` known at the nodes of an :math:`(R, z)`
    grid. This is the cylindrical sibling of `SphericalBasisPotential`
    and galax's counterpart of agama's ``CylSpline``. It takes either layout:

    - EXP's cylindrical basis: :math:`\Phi_{nm}` are the basis functions and
      :math:`S_{nm}, T_{nm}` its coefficients. EXP keeps separate cos and sin
      tables, so each set takes its own ``n``, with :math:`T = 0` on the cos
      tables and :math:`S = 0` on the sin tables.
    - A potential's azimuthal harmonics, as agama's ``CylSpline`` stores them:
      ``n = 0`` holds the cos tables and ``n = 1`` the sin tables, with
      :math:`S = [1, 0]` and :math:`T = [0, 1]` for every ``m``. This is what
      `from_grid` builds when no coefficients are passed.

    **Interpolation.** Each table is a :math:`C^2` bicubic spline in
    :math:`u = \operatorname{asinh}(R / a_R)` and
    :math:`v = \operatorname{asinh}(z / a_z)`. When `from_grid` is also given
    the tables :math:`\partial_R \Phi_{nm}` and :math:`\partial_z \Phi_{nm}`,
    each table is instead the :math:`C^2` biquintic spline through the values
    and those derivatives, built like agama's ``CylSpline`` with three
    differences: it is applied to the raw harmonics; its splines in :math:`u`
    run across the axis, which agama treats as an end, under the axis rules
    below; and the mixed derivative :math:`\partial_u \partial_v` at each
    node is taken from the spline across the shorter cell where agama
    averages two estimates. On a Miyamoto-Nagai
    disk at 41 x 81 nodes (log-spaced to 100 kpc, with :math:`a_R = 1` kpc
    and :math:`a_z = 0.3` kpc), over :math:`R < 80` kpc and :math:`|z| < 15`
    kpc, the biquintic's potential and force errors are under 1e-6 and 1e-4
    and its median hessian error under 5e-4, against 5e-5, 2e-3 and 1e-2 for
    the bicubic from values alone. A force bound rtol means
    :math:`|\Delta F| \le 2 \times 10^{-13}\,\mathrm{kpc/Myr^2} + \mathrm{rtol}\,|F|`:
    the force goes to zero at the centre, where round-off sets its error. The
    hessian is worst near the outer edge of the grid. The sum is
    linear in the tables, so time-dependent coefficients need no refit: a
    snapshot series is one potential.

    **The axis.** A harmonic of a smooth potential goes as :math:`R^m` near
    :math:`R = 0`. `from_grid` sets the m >= 1 tables to zero on the axis and
    gives the splines zero slope there for m != 1 and zero curvature for
    m = 1; with derivative tables, each harmonic gets the parity of
    :math:`R^m` across the axis, and on the axis the given
    :math:`\partial_R \Phi_{nm}` is replaced by the slope of the values'
    spline and the m >= 1 :math:`\partial_z \Phi_{nm}` by 0. So the
    potential, gradient and hessian are
    finite and accurate on the axis and next to it.

    **Outside the grid** (:math:`R > R_\max`, or :math:`z` beyond either end
    of the grid) each table continues as an exterior multipole,
    :math:`\sum_{l \le l_\mathrm{ext}} W_{nlm} (r / r_0)^{-(l+1)} Y_l^m`, with
    :math:`r_0` the radius of the largest sphere inside the grid and :math:`W_{nlm}`
    least-squares fitted to the table on the grid boundary, as agama's
    ``CylSpline`` does. Harmonics with :math:`m > l_\mathrm{ext}` have no
    exterior part. The fit sees only the mass inside the grid and is not
    exact, so the potential and force jump at the grid boundary: little when
    the grid holds the mass, by percents when a few percent lies outside. The
    series converges only outside a sphere that holds the mass, so a grid
    much flatter than the mass (``z`` ending well inside ``R_max``) gives a
    poor exterior above and below it.

    Build one with `from_grid`, which fits the knot derivatives and the
    exterior coefficients, rather than by passing them directly.

    Examples
    --------
    A Miyamoto-Nagai disk, tabulated on a grid, reproduces the analytic
    potential:

    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.potential as gp
    >>> mn = gp.MiyamotoNagaiPotential(m_tot=u.Q(1e11, "Msun"), a=u.Q(3.0, "kpc"),
    ...                                b=u.Q(0.3, "kpc"), units="galactic")
    >>> R = jnp.concat([jnp.zeros(1), jnp.geomspace(0.01, 100.0, 80)])
    >>> z = jnp.concat([jnp.zeros(1), jnp.geomspace(0.01, 100.0, 80)])
    >>> RR, zz = jnp.meshgrid(R, z, indexing="ij")
    >>> xyz = jnp.stack([RR, jnp.zeros_like(RR), zz], axis=-1)
    >>> table = mn.potential(u.Q(xyz, "kpc"), 0.0)[..., None, None]  # n = m = 0
    >>> pot = gp.CylindricalBasisPotential.from_grid(
    ...     u.Q(R, "kpc"), u.Q(z, "kpc"), table, jnp.ones((1, 1)), jnp.zeros((1, 1)),
    ...     R_scale=u.Q(1.0, "kpc"), z_scale=u.Q(0.3, "kpc"), units="galactic")
    >>> x = u.Q([8.0, 1.0, 0.5], "kpc")
    >>> bool(jnp.isclose(pot.potential(x, 0.0), mn.potential(x, 0.0),
    ...                  rtol=2e-6, atol=u.Q(0.0, "kpc2/Myr2")))
    True

    """

    R_knots: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="length",
        doc="Cylindrical-radius knots, from 0 and strictly increasing.",
    )
    z_knots: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="length", doc="Height knots, strictly increasing."
    )
    R_scale: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="length", doc=r"Scale :math:`a_R` of the radial map."
    )
    z_scale: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="length", doc=r"Scale :math:`a_z` of the vertical map."
    )
    Phi_nm: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="specific energy",
        doc=r"Tables :math:`\Phi_{nm}`, shape ``(n_R, n_z, n_max+1, m_max+1)``.",
    )
    Phi_nm_derivs: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="specific energy",
        doc=r"Knot derivatives :math:`\partial_u^a \partial_v^b \Phi_{nm}`, "
        r"``(a, b) != (0, 0)`` in row-major order, shape "
        r"``(k^2 - 1, n_R, n_z, n_max+1, m_max+1)``: ``k = 2`` (bicubic) or "
        r"``k = 3`` (biquintic).",
    )
    W_nlm: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="specific energy",
        doc="Exterior multipole of each table, shape ``(n_max+1, l_ext+1, m_max+1)``.",
    )
    Snm: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="dimensionless",
        doc=r"Coefficients of the :math:`\cos m\phi` terms, "
        "shape ``(n_max+1, m_max+1)``.",
    )
    Tnm: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="dimensionless",
        doc=r"Coefficients of the :math:`\sin m\phi` terms, "
        "shape ``(n_max+1, m_max+1)``.",
    )

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )

    def __check_init__(self) -> None:
        t0 = u.Q(0.0, "Gyr")
        R, z = self.R_knots(t0), self.z_knots(t0)
        if R.ndim != 1 or z.ndim != 1 or R.shape[0] < 4 or z.shape[0] < 4:
            msg = (
                "R_knots and z_knots must be 1-D with at least 4 entries, "
                f"got shapes {R.shape} and {z.shape}."
            )
            raise ValueError(msg)
        table = self.Phi_nm(t0).shape
        if len(table) != 4 or table[:2] != (R.shape[0], z.shape[0]):
            msg = (
                "Phi_nm must have shape (n_R, n_z, n_max+1, m_max+1) with "
                f"n_R = {R.shape[0]}, n_z = {z.shape[0]}; got {table}."
            )
            raise ValueError(msg)
        for name in ("Snm", "Tnm"):
            got = getattr(self, name)(t0).shape
            if got != table[2:]:
                msg = f"{name} must have shape {table[2:]}, got {got}."
                raise ValueError(msg)
        d = self.Phi_nm_derivs(t0).shape
        if d not in ((3, *table), (8, *table)):
            msg = f"Phi_nm_derivs must have shape (3 or 8, *{table}), got {d}."
            raise ValueError(msg)
        W = self.W_nlm(t0).shape
        if len(W) != 3 or (W[0], W[2]) != table[2:]:
            msg = f"W_nlm must have shape (n_max+1, l_ext+1, m_max+1), got {W}."
            raise ValueError(msg)
        if isinstance(R.value, jax.core.Tracer) or isinstance(z.value, jax.core.Tracer):
            return
        if R.value[0] != 0 or not bool(jnp.all(jnp.diff(R.value) > 0)):
            msg = "R_knots must start at 0 and be strictly increasing."
            raise ValueError(msg)
        if not (bool(jnp.all(jnp.diff(z.value) > 0)) and z.value[0] < 0 < z.value[-1]):
            msg = "z_knots must be strictly increasing, from below 0 to above it."
            raise ValueError(msg)

    @classmethod
    def from_grid(
        cls,
        R_knots: Any,
        z_knots: Any,
        Phi_nm: Any,
        Snm: Any = None,
        Tnm: Any = None,
        /,
        *,
        dPhi_dR: Any = None,
        dPhi_dz: Any = None,
        R_scale: Any = None,
        z_scale: Any = None,
        l_ext: int = 8,
        units: Any,
        **kwargs: Any,
    ) -> "CylindricalBasisPotential":
        r"""Build from tables at grid nodes, fitting the spline and the exterior.

        Call it outside `jax.jit`: it checks and branches on the knot values.
        `jax.vmap` and `jax.grad` through the tables work.

        Parameters
        ----------
        R_knots, z_knots
            Grid nodes (length). ``R_knots`` starts at 0. If ``z_knots`` starts
            at 0, the tables are taken as even in :math:`z` and mirrored to
            :math:`z < 0`, as agama does.
        Phi_nm
            Tables (specific energy), shape ``(n_R, n_z, n_max+1, m_max+1)``:
            indexed by ``R`` first, so build them with
            ``jnp.meshgrid(..., indexing="ij")``.
        Snm, Tnm
            Coefficients, shape ``(n_max+1, m_max+1)``, any parameter (including
            a time-dependent one). Leave both out when ``Phi_nm`` holds a
            potential's own harmonics: ``n_max + 1 = 2``, with the cos tables at
            ``n = 0`` and the sin tables at ``n = 1``.
        dPhi_dR, dPhi_dz
            Optional tables of :math:`\partial_R \Phi_{nm}` and
            :math:`\partial_z \Phi_{nm}` (acceleration), same shape as
            ``Phi_nm``; EXP's force tables are their negatives. Give both or
            neither. On the axis, ``dPhi_dR`` comes from the values' spline
            (zero except for m = 1) and the m >= 1 ``dPhi_dz`` is zero; neither
            is read from the tables.
        R_scale, z_scale
            Scales of the maps :math:`u = \operatorname{asinh}(R / a_R)` and
            :math:`v = \operatorname{asinh}(z / a_z)` (length). ``R_scale``
            defaults to the middle ``R_knots`` node, ``z_scale`` to
            ``R_scale``. EXP's vertical map (its default ``cmapz = 1``) is
            :math:`v` with :math:`a_z` its ``hcyl``.
        l_ext
            Highest degree of the exterior multipole.
        units, **kwargs
            Go to the constructor (``units``, ``constants``).

        """
        if (dPhi_dR is None) != (dPhi_dz is None):
            msg = "give both dPhi_dR and dPhi_dz, or neither"
            raise ValueError(msg)
        units = u.unitsystem(units)
        R = ustrip_float(units["length"], R_knots)
        z = ustrip_float(units["length"], z_knots)
        f = ustrip_float(units["specific energy"], Phi_nm)
        if f.shape[:2] != (R.shape[0], z.shape[0]) or f.ndim != 4:  # before the fits
            msg = (
                "Phi_nm must have shape (n_R, n_z, n_max+1, m_max+1) with "
                f"n_R = {R.shape[0]}, n_z = {z.shape[0]}; got {f.shape}."
            )
            raise ValueError(msg)
        a_R = (
            R[R.shape[0] // 2]
            if R_scale is None
            else ustrip_float(units["length"], R_scale)
        )
        a_z = a_R if z_scale is None else ustrip_float(units["length"], z_scale)
        if not bool(jnp.all(jnp.stack([a_R, a_z]) > 0)):
            msg = f"R_scale and z_scale must be positive, got {a_R} and {a_z}."
            raise ValueError(msg)
        if Snm is None and Tnm is None:
            if f.shape[2] != 2:
                msg = (
                    "without Snm and Tnm, Phi_nm must hold n = 0 (cos) and n = 1 (sin)"
                )
                raise ValueError(msg)
            Snm = jnp.zeros(f.shape[2:], f.dtype).at[0].set(1.0)
            Tnm = jnp.zeros(f.shape[2:], f.dtype).at[1].set(1.0)
        elif Snm is None or Tnm is None:
            msg = "give both Snm and Tnm, or neither"
            raise ValueError(msg)

        # One dtype, so float64 knots or scales never meet float32 tables in a
        # scatter.
        fR = fz = None
        dt = jnp.result_type(R, z, f, a_R, a_z)
        if dPhi_dR is not None:
            fR = ustrip_float(units["acceleration"], dPhi_dR)
            fz = ustrip_float(units["acceleration"], dPhi_dz)
            dt = jnp.result_type(dt, fR, fz)
            fR, fz = fR.astype(dt), fz.astype(dt)
        R, z, f = R.astype(dt), z.astype(dt), f.astype(dt)
        a_R, a_z = jnp.asarray(a_R, dtype=dt), jnp.asarray(a_z, dtype=dt)
        if z[0] == 0:  # even in z: mirror, with dPhi/dz odd
            z = jnp.concat([-z[:0:-1], z])
            f = jnp.concat([f[:, :0:-1], f], axis=1)
            if fR is not None and fz is not None:
                fR = jnp.concat([fR[:, :0:-1], fR], axis=1)
                fz = jnp.concat([-fz[:, :0:-1], fz.at[:, 0].set(0.0)], axis=1)

        f = f.at[0, ..., 1:].set(0.0)  # the m >= 1 harmonics vanish on the axis
        derivs = _fit_knot_derivatives(R, z, a_R, a_z, f, fR, fz)
        W = _fit_exterior(R, z, f, l_ext)
        return cls(
            R_knots=u.Q(R, units["length"]),
            z_knots=u.Q(z, units["length"]),
            R_scale=u.Q(a_R, units["length"]),
            z_scale=u.Q(a_z, units["length"]),
            Phi_nm=u.Q(f, units["specific energy"]),
            Phi_nm_derivs=u.Q(derivs, units["specific energy"]),
            W_nlm=u.Q(W, units["specific energy"]),
            Snm=Snm,
            Tnm=Tnm,
            units=units,
            **kwargs,
        )

    @ft.partial(jax.jit)
    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        xyz = ustrip_float(self.units["length"], xyz)
        if jnp.ndim(t) > 0:  # a time per position: coefficients differ per time
            return jnp.vectorize(self._potential, signature="(3),()->()")(xyz, t)  # type: ignore[no-any-return]
        return _potential(self.params(t), xyz)


# ===================================================================


def _potential(p: gt.Params, xyz: gt.BBtSz3, /) -> gt.BBtSz0:
    Rk, zk = p["R_knots"], p["z_knots"]
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]

    # R and the direction (cos phi, sin phi), with finite derivatives near the
    # axis, where the axis polynomial below replaces the grid branch. Autodiff
    # through R loses digits there as eps a_R / R, and the polynomial is off by
    # O(R / a_R); the switch at sqrt(eps) a_R balances the two.
    R2 = x * x + y * y
    near = jnp.sqrt(jnp.finfo(R2.dtype).eps) * p["R_scale"]
    axis = near * near > R2
    R_safe = jnp.sqrt(jnp.where(axis, 1.0, R2))
    R = jnp.where(axis, 0.0, R_safe)
    c, s = x / R_safe, y / R_safe

    # Inside the grid: the Hermite patches, queried at a point clamped onto the
    # grid so that the unused branch stays finite outside it.
    inside = (Rk[-1] >= R) & (z >= zk[0]) & (z <= zk[-1])
    a_R, a_z = p["R_scale"], p["z_scale"]
    # Clamped with `where`, not `clip`, which halves the gradient at a tie.
    z_in = jnp.where(z < zk[0], zk[0], jnp.where(z > zk[-1], zk[-1], z))
    v = jnp.arcsinh(z_in / a_z)
    u_k, v_k = jnp.arcsinh(Rk / a_R), jnp.arcsinh(zk / a_z)
    d = p["Phi_nm_derivs"]
    k = 2 if d.shape[0] == 3 else 3
    nodes = jnp.concat([p["Phi_nm"][None], d]).reshape(k, k, *d.shape[1:])
    uq = jnp.arcsinh(jnp.where(Rk[-1] < R, Rk[-1], R) / a_R)
    tables = eval_hermite_2d(u_k, v_k, nodes, uq, v)  # (*batch, n, m)
    S, T = p["Snm"], p["Tnm"]
    C_m = jnp.einsum("...nm,nm->...m", tables, S)
    S_m = jnp.einsum("...nm,nm->...m", tables, T)
    cos_m, sin_m = jnp.ones_like(c), jnp.zeros_like(s)
    grid = C_m[..., 0]
    for m in range(1, C_m.shape[-1]):  # cos m phi, sin m phi by recurrence
        cos_m, sin_m = c * cos_m - s * sin_m, s * cos_m + c * sin_m
        grid = grid + C_m[..., m] * cos_m + S_m[..., m] * sin_m

    # At the axis the direction is undefined and autodiff through R cannot see
    # the limits of the m <= 2 terms, so near it the potential is its
    # second-order Taylor polynomial in (x, y) instead.
    on_axis = _axis_polynomial(p, u_k[:2], v_k, nodes[:, :, :2, ..., :3], x, y, v)
    grid = jnp.where(axis, on_axis, grid)

    # Outside: the fitted exterior multipole, queried at a point off the grid
    # (and away from the origin) wherever the grid branch is used.
    W = p["W_nlm"]
    n_l = W.shape[1]
    S_lm = _pad_m(jnp.einsum("nm,nlm->lm", S, W), n_l)
    T_lm = _pad_m(jnp.einsum("nm,nlm->lm", T, W), n_l)
    r0 = _r0(Rk, zk)
    far = jnp.stack([2 * Rk[-1], 0.0 * Rk[-1], 0.0 * Rk[-1]])
    q = jnp.where(inside[..., None], far, xyz) / r0
    outer = _outer_harmonic_sum(S_lm, T_lm, q, jnp.ones(n_l, dtype=bool))
    return jnp.where(inside, grid, outer)  # type: ignore[no-any-return]


def _axis_polynomial(
    p: gt.Params, u_k: Array, v_k: Array, nodes: Array, x: Array, y: Array, v: Array, /
) -> Array:
    r"""Second-order Taylor polynomial of the grid potential about the axis.

    .. math::

        C_0 + C_1' x + S_1' y + \tfrac12 \left[ C_0'' (x^2 + y^2)
            + C_2'' (x^2 - y^2) + 2 S_2'' x y \right]

    with :math:`C_m, S_m` the contracted harmonics and primes their
    :math:`R`-derivatives at :math:`R = 0`, all functions of :math:`z`. In
    :math:`u = \operatorname{asinh}(R/a_R)`, :math:`\partial_R = a_R^{-1}
    \partial_u` and :math:`\partial_R^2 = a_R^{-2} \partial_u^2` at
    :math:`R = 0`, taken from the first cell's patch. ``nodes`` holds the
    first two ``R`` knots and the ``m <= 2`` harmonics. Higher harmonics vanish
    to this order for a smooth potential; whatever :math:`R^2` part the
    splines of ``m >= 3`` keep is dropped.
    """
    a_R = p["R_scale"]
    zero, one = jnp.zeros_like(v), jnp.ones_like(v)

    def g(uq: Array) -> Array:
        return eval_hermite_2d(u_k, v_k, nodes, uq, v)

    def dg(uq: Array) -> Array:
        return jax.jvp(g, (uq,), (one,))[1]  # type: ignore[no-any-return]

    f0 = g(zero)
    df0, d2f0 = jax.jvp(dg, (zero,), (one,))

    def contract(a: Array, coeffs: Array) -> Array:
        return _pad_m(jnp.einsum("...nm,nm->...m", a, coeffs[:, :3]), 3)

    C, dC, d2C = (contract(a, p["Snm"]) for a in (f0, df0 / a_R, d2f0 / a_R**2))
    dS, d2S = (contract(a, p["Tnm"]) for a in (df0 / a_R, d2f0 / a_R**2))
    return (
        C[..., 0]
        + dC[..., 1] * x
        + dS[..., 1] * y
        + 0.5 * (d2C[..., 0] * (x * x + y * y) + d2C[..., 2] * (x * x - y * y))
        + d2S[..., 2] * x * y
    )


def _pad_m(a: Array, n: int, /) -> Array:
    """Give the last (``m``) axis exactly ``n`` entries, cutting or zero-padding."""
    a = a[..., :n]
    return jnp.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, n - a.shape[-1])])  # type: ignore[no-any-return]


def _r0(R: Array, z: Array, /) -> Array:
    """Radius of the largest sphere about the origin inside the grid."""
    return jnp.minimum(jnp.minimum(R[-1], z[-1]), -z[0])  # type: ignore[no-any-return]


def _fit_knot_derivatives(
    R: Array,
    z: Array,
    a_R: Array,
    a_z: Array,
    f: Array,
    fR: Array | None,
    fz: Array | None,
    /,
) -> Array:
    r"""Knot derivatives of ``f``, as `CylindricalBasisPotential.Phi_nm_derivs`.

    From values alone, the bicubic spline's
    :math:`(\partial_v, \partial_u, \partial_{uv})`, with not-a-knot ends
    and, at :math:`R = 0`, the end condition a harmonic of a smooth potential
    needs, :math:`\Phi_m = O(R^m)`: zero slope for :math:`m \ne 1` and zero
    curvature for :math:`m = 1`.

    With ``fR, fz``, the biquintic of agama's ``CylSpline``
    (``QuinticSpline2d::setupWoutMixedDeriv``): second derivatives along each
    axis from quintic splines of the values and the given slopes
    (`fit_quintic_d2`), the mixed ones from natural cubic splines of those,
    averaged where agama averages them, but for :math:`f_{uv}`, which comes
    from the spline across the shorter cell. Splines in :math:`u` run over the
    grid mirrored to :math:`R < 0` with each quantity's parity, so the axis is an
    interior row. agama does not mirror: there the axis is an end. On the axis
    :math:`f_u` comes from the values' spline, :math:`f_v` is 0 for m >= 1 and
    :math:`f_{uv}` is kept only for m = 1.
    """
    u_k, v_k = jnp.arcsinh(R / a_R), jnp.arcsinh(z / a_z)
    m = jnp.arange(f.shape[-1])

    def d_du(a: Array) -> Array:
        zero = jnp.zeros(a.shape[1:], dtype=a.dtype)
        slope0, curv0 = (
            interpax.approx_df(u_k, a, "cubic2", 0, bc_type=((k, zero), "not-a-knot"))
            for k in (1, 2)
        )
        return jnp.where(m == 1, curv0, slope0)  # type: ignore[no-any-return]

    def d_dv(a: Array) -> Array:
        return interpax.approx_df(v_k, a, "cubic2", 1, bc_type="not-a-knot")  # type: ignore[no-any-return]

    if fR is None or fz is None:
        fu = d_du(f)
        return jnp.stack([d_dv(f), fu, d_dv(fu)])  # type: ignore[no-any-return]
    # dR/du = sqrt(R^2 + a_R^2) and dz/dv = sqrt(z^2 + a_z^2). On the axis only
    # m = 0 has a value and so a z-slope, and only m = 1 an R-slope. The given
    # dPhi/dR is not used there: that slope comes from the values' spline, as
    # agama's exports write dPhi/dR = 0 on the axis for m = 1 too.
    fu = fR * jnp.sqrt(R**2 + a_R**2)[:, None, None, None]
    fu = fu.at[0].set(d_du(f)[0])
    fv = (fz * jnp.sqrt(z**2 + a_z**2)[None, :, None, None]).at[0].multiply(m == 0)

    n_R = R.shape[0]
    uu = jnp.concat([-u_k[:0:-1], u_k])
    even = jnp.where(m % 2 == 0, 1, -1).astype(f.dtype)  # parity of f in R

    def cubic(x: Array, a: Array) -> tuple[Array, Array]:
        """Slope and curvature at the knots of the natural cubic spline (axis 0)."""
        # Natural ends, with zeros of a's dtype: interpax's "natural" and
        # CubicSpline build float64 ones, which leak into float32 tables.
        zero = (2, jnp.zeros(a.shape[1:], a.dtype))
        d = interpax.approx_df(x, a, "cubic2", 0, bc_type=(zero, zero))
        h = jnp.diff(x).reshape(-1, *(1,) * (a.ndim - 1))
        da = a[1:] - a[:-1]
        left = (6 * da / h - 4 * d[:-1] - 2 * d[1:]) / h  # at each cell's left knot
        return d, jnp.concat([left, jnp.zeros_like(left[:1])])  # natural: 0 at end

    def in_u(fit: Any, parity: Array, *arrays: Array) -> Any:
        """Run ``fit`` over the mirrored grid: a value, then maybe its slope."""
        signs = (parity, -parity)[: len(arrays)]
        mirrored = [
            jnp.concat([sg * a[:0:-1], a]) for sg, a in zip(signs, arrays, strict=True)
        ]
        out = fit(uu, *mirrored)
        return jax.tree.map(lambda o: o[n_R - 1 :], out)

    def in_v(fit: Any, *arrays: Array) -> Any:
        out = fit(v_k, *(jnp.moveaxis(a, 1, 0) for a in arrays))
        return jax.tree.map(lambda o: jnp.moveaxis(o, 0, 1), out)

    # Step 1, along u: f_uu; and from the cubic of f_v, f_uv and f_uuv.
    fuu = in_u(fit_quintic_d2, even, f, fu)
    fuv_1, fuuv_1 = in_u(cubic, even, fv)
    # Step 2, along v: f_vv; from the cubic of f_u, f_uv and f_uvv; from the
    # cubic of f_uu, f_uuv and f_uuvv.
    fvv = in_v(fit_quintic_d2, f, fv)
    fuv_2, fuvv_2 = in_v(cubic, fu)
    fuuv_2, fuuvv_2 = in_v(cubic, fuu)
    # Step 3, along u: from the cubic of f_vv, f_uvv and f_uuvv.
    fuvv_3, fuuvv_3 = in_u(cubic, even, fvv)

    # agama's choice per node: an estimate is dropped where its spline ends
    # (the outer R row for splines in u, the z ends for splines in v). Where
    # f_u or f_v is 0 along a whole line, some mixed derivatives are set to 0
    # too; the where() chain below says which.
    ub = (jnp.arange(n_R) == n_R - 1)[:, None, None, None]
    vb = jnp.isin(jnp.arange(z.shape[0]), jnp.array([0, z.shape[0] - 1]))
    vb = vb[None, :, None, None]
    u_flat = jnp.all(fu == 0, axis=1, keepdims=True)  # f_u = 0 for all z
    v_flat = jnp.all(fv == 0, axis=0, keepdims=True)  # f_v = 0 for all R

    # Where agama averages the two f_uv estimates, take the one from the spline
    # across the shorter cell: next to the axis far from the plane the u cells
    # can be 10-100 times shorter than the v cells, as on the test grids, and
    # there the average's error reached the size of the hessian. A node's cell
    # is the mean of its two spacings (one-sided at the ends), as jnp.gradient
    # takes it; a tie takes the u spline.
    shorter_u = (
        jnp.gradient(uu)[n_R - 1 :, None, None, None]
        <= jnp.gradient(v_k)[:, None, None]
    )
    fuv = jnp.where((ub & ~vb) | ~shorter_u, fuv_2, fuv_1)
    fuv = jnp.where(~ub & vb, fuv_1, jnp.where(u_flat | v_flat, 0.0, fuv))
    # On the axis f_u, and so f_uv, vanish but for m = 1. The mirrored spline
    # of an odd m >= 3 has a slope there, which the z-end rows above keep.
    fuv = fuv.at[0].multiply(m == 1)
    fuuv = jnp.where(vb, fuuv_1, jnp.where(v_flat, 0.0, fuuv_2))
    fuvv = jnp.where(ub, jnp.where(vb, 0.0, fuvv_2), jnp.where(u_flat, 0.0, fuvv_3))
    fuuvv = jnp.where(
        ub,
        jnp.where(vb, 0.0, fuuvv_2),
        jnp.where(vb, fuuvv_3, 0.5 * (fuuvv_2 + fuuvv_3)),
    )
    return jnp.stack([fv, fvv, fu, fuv, fuvv, fuu, fuuv, fuuvv])  # type: ignore[no-any-return]


def _fit_exterior(R: Array, z: Array, f: Array, l_ext: int, /) -> Array:
    r"""Least-squares exterior multipole of each table on the grid boundary.

    For each ``m`` and table ``n``, the coefficients :math:`W_{nlm}`,
    :math:`m \le l \le l_\mathrm{ext}`, of
    :math:`\sum_l W_{nlm} (r/r_0)^{-(l+1)} \Re Y_l^m` best matching the table
    at the boundary nodes in the plane :math:`\phi = 0`. The same coefficients
    serve the sin terms, since :math:`\Im Y_l^m` at :math:`\phi` is
    :math:`\Re Y_l^m` at :math:`\phi - \pi/(2m)`.
    """
    n_R, n_z = f.shape[:2]
    # Each corner once, in the R_max column.
    iR = jnp.concat([jnp.arange(n_R - 1), jnp.arange(n_R - 1), jnp.full(n_z, n_R - 1)])
    iz = jnp.concat(
        [jnp.zeros(n_R - 1, int), jnp.full(n_R - 1, n_z - 1), jnp.arange(n_z)]
    )
    r0 = _r0(R, z)
    q = jnp.stack([R[iR], jnp.zeros_like(R[iR]), z[iz]], axis=-1) / r0
    n_l = l_ext + 1
    live = jnp.ones(n_l, dtype=bool)
    zero = jnp.zeros((n_l, n_l), dtype=q.dtype)
    # The design matrix, (points, l, m), from the evaluator itself.
    design = jax.jacfwd(lambda S: _outer_harmonic_sum(S, zero, q, live))(zero)
    data = f[iR, iz]  # (points, n, m)
    W = jnp.zeros((f.shape[2], n_l, f.shape[3]), dtype=f.dtype)
    for m in range(min(n_l, f.shape[3])):
        sol = jax.numpy.linalg.lstsq(design[:, m:, m], data[:, :, m])[0]  # (l, n)
        W = W.at[:, m:, m].set(sol.T)
    return W  # type: ignore[no-any-return]
