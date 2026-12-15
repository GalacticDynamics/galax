r"""Private module that defines `MultipolePotential`, its base class and its functions.

The public API is the three classes `galax.potential.MultipoleInnerPotential`,
`galax.potential.MultipoleOuterPotential` and `galax.potential.MultipolePotential`.
They have no public module of functions. The inner and the outer expansions are
in `multipoleinner` and `multipoleouter`; they share the base class, the zero
`density`, the `laplacian`, and `inner_sum` or `outer_sum`, defined here.

Every term of the expansions is a solid harmonic, so each potential solves
Laplace's equation and its density is exactly zero. The classes describe a field.
They carry no mass that produces it, and ``density`` and ``laplacian`` return
zero. The inner expansion, with terms that grow as
:math:`s^l`, is the field in a region that is produced by mass outside the
region. For a distant perturber its :math:`l = 2` terms are the tidal field, its
:math:`l = 1` terms a uniform acceleration and its :math:`l = 0` term a
constant. The outer expansion, with terms that fall as :math:`s^{-(l+1)}`, is
the field outside a bounded source, with the monopole, the dipole and the higher
moments of the source as its :math:`l = 0, 1, 2, \ldots` terms. The combined
class holds both and describes the shell between the mass inside it and the
mass outside it. Both parts are expansions about the origin of the coordinate
frame.

Add the expansion to a host potential that carries the mass, as in
``host + perturbation``, which is a `galax.potential.CompositePotential`. If the
host already carries the monopole of the source, leave the :math:`l = 0` outer
coefficient zero, or the monopole is counted twice. The coefficients usually
come from the perturber's own potential, expanded about the region of interest.
Describing the perturber through its own potential is generally the better
formalism, and these classes hold the resulting expansion. Each class docstring
has an example.
"""

__all__ = [
    # classes
    "AbstractMultipolePotential",
    "MultipolePotential",
    # functions
    "density",
    "gradient",
    "hessian",
    "laplacian",
    "potential",
    "scaled_radius_and_direction",
]  # `inner_sum` and `outer_sum` are shared with the other modules, not public

import functools as ft
from dataclasses import KW_ONLY

from typing import Any, final

import equinox as eqx
import jax
import numpy as np
from equinox import field
from jax.custom_derivatives import SymbolicZero

import quaxed.numpy as jnp
import unxt as u

import galax.potential.custom_types as gt
from galax.potential._src.base_single import (
    AbstractSinglePotential,
    LaplacianFromDensityMixin,
)
from galax.potential._src.harmonic.ylm import iter_solid_harmonics, iter_Ylm
from galax.potential._src.kernels import (
    cartesian_gradient,
    cartesian_hessian,
    poisson_laplacian,
)
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.utils import safe_vector_norm, ustrip_float


class AbstractMultipolePotential(LaplacianFromDensityMixin, AbstractSinglePotential):
    r"""Abstract Multipole Potential.

    Each term :math:`r^l Y_{lm}(\theta,\phi)` ("inner") and :math:`r^{-(l+1)}
    Y_{lm}(\theta,\phi)` ("outer") is a *solid harmonic*: an exact,
    source-free solution of Laplace's equation, :math:`\nabla^2 \Phi = 0`,
    for every :math:`l, m` (Binney & Tremaine 2008, *Galactic Dynamics*, 2nd
    ed., Sec. 2.4). Since :math:`\nabla^2` is linear, any sum of such terms
    — inner, outer, or both, as used by the concrete subclasses — is
    itself source-free away from the origin. So the density is exactly zero
    everywhere these potentials are evaluated (:math:`r>0`); all of the
    represented mass sits, formally, at :math:`r=0` (for outer/mixed terms)
    or at infinity (for inner terms only).

    The maximum degree ``l_max`` is a static field. The coefficient tables have
    shape ``(l_max + 1, l_max + 1)``, and the module functions read
    :math:`l_\mathrm{max}` back from that shape, so the two cannot disagree.
    """

    m_tot: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="mass", doc="Total mass."
    )

    r_s: AbstractParameter = ParameterField(dimensions="length", doc="Scale radius.")  # type: ignore[assignment]

    _: KW_ONLY
    l_max: int = field(static=True)

    @ft.partial(jax.jit, inline=True)
    def _density(self, xyz: gt.BBtQorVSz3, _: gt.BBtQorVSz0, /) -> gt.BBtFloatSz0:
        # The density is zero and reads only the shape and dtype of `xyz`.
        return density({}, xyz)  # type: ignore[no-any-return]


@final
class MultipolePotential(AbstractMultipolePotential):
    r"""Multipole inner and outer expansion potential.

    The potential of a source-free expansion in solid harmonics, with a
    regular part that grows with radius and a singular part that falls with
    radius. With :math:`s = r / r_s` and the orthonormal spherical harmonics
    :math:`Y_l^m(\theta, \phi)`, it is

    .. math::

        \Phi(r,\theta,\phi) = \frac{G m_{\mathrm{tot}}}{r_s}
            \sum_{l=0}^{l_\mathrm{max}} \sum_{m=0}^{l}
            \Big[ \big(s^l\, IS_{lm} + s^{-(l+1)}\, OS_{lm}\big)
                  \,\mathrm{Re}\,Y_l^m
                + \big(s^l\, IT_{lm} + s^{-(l+1)}\, OT_{lm}\big)
                  \,\mathrm{Im}\,Y_l^m \Big],

    where :math:`\mathrm{Re}\,Y_l^m \propto P_l^m(\cos\theta)\cos m\phi` and
    :math:`\mathrm{Im}\,Y_l^m \propto P_l^m(\cos\theta)\sin m\phi`. Here
    :math:`m_{\mathrm{tot}}` is a mass, :math:`r_s` a length and :math:`G` the
    gravitational constant, so :math:`G m_{\mathrm{tot}} / r_s` has the units
    of a potential and the four coefficient tables ``ISlm``, ``ITlm``,
    ``OSlm`` and ``OTlm`` are dimensionless. Each is an array of shape
    ``(l_max + 1, l_max + 1)``; only the entries with :math:`m \le l` are used.
    The kernel functions of this module take :math:`l_\mathrm{max}` from that
    shape. The harmonics are the orthonormal ones with the
    Condon-Shortley phase, the same as ``mpmath.spherharm`` and
    ``scipy.special.sph_harm_y`` [BT08Multipole]_.

    Every term is a solid harmonic, so :math:`\nabla^2 \Phi = 0` for
    :math:`r > 0` and the density is exactly zero there. The mass of the
    model sits formally at the origin (the outer terms) and at infinity (the
    inner terms).

    The combined expansion holds both parts and describes the shell between the
    mass inside it, which produces the outer part, and the mass outside it, which
    produces the inner part. The class carries no mass, so add it to a host
    potential that carries the mass, as in ``host + perturbation``, which is a
    `~galax.potential.CompositePotential`. If the host already carries the
    monopole of the interior mass, leave ``OSlm[0, 0]`` zero, or the monopole is
    counted twice. The coefficients usually come from the perturber's own
    potential, expanded about the region of interest, and describing the
    perturber through its own potential is generally the better formalism. This
    class holds the resulting expansion.

    Notes
    -----
    The inner terms are polynomials in :math:`x, y, z`, as in
    :class:`~galax.potential.MultipoleInnerPotential`, and are exact at the
    origin. The outer terms diverge there, because :math:`s^{-(l+1)} \to \infty`,
    so the value and its derivatives at or very near the origin are not
    meaningful when any outer coefficient is non-zero. A degree whose outer
    coefficients are all zero adds nothing there, in the value, in position
    derivatives of every order and in reverse-mode derivatives with respect to
    the other parameters (the derivative with respect to one of its
    coefficients is :math:`G m_\mathrm{tot} / r_s \, s^{-(l+1)} Y_l^m`, as it
    should be). So with zero outer tables the class equals the inner expansion
    at and near the origin too. Forward-mode derivatives with respect to the
    outer tables, such as ``jax.hessian`` over the tables and the position
    together, carry the zero coefficients' tangents and can be NaN there, and
    so can every other derivative from the same forward pass. Differentiate
    the other parameters with the tables held fixed.

    Derivatives come from the ladder relations of the solid harmonics: the
    position derivative of a degree-:math:`l` term is a sum of terms of degree
    :math:`l - 1` (inner) or :math:`l + 1` (outer). A derivative of total
    order :math:`k`, in the position or in :math:`r_s`, of an outer term of
    degree :math:`l` carries :math:`s^{-(l+1+k)}`, computed in units of
    :math:`r_s`, and overflows once :math:`s` drops below about
    :math:`10^{-38/(l+1+k)}` in float32 or :math:`10^{-308/(l+1+k)}` in
    float64, whatever the size of the final derivative: for the float32
    Hessian of an :math:`l = 2` term near :math:`3 \times 10^{-8}`. In float32
    the derivative of the gradient with respect to the outer tables overflows
    once :math:`G m_{\mathrm{tot}} / r_s^2` reaches about :math:`10^{38}` in
    code units (:math:`G m_{\mathrm{tot}} / r_s \approx 10^{33}` for
    :math:`r_s = 10^{-5}`). Physical values are far below that.

    The outer terms' direction is carried by the Cartesian unit vector rather
    than by :math:`(\theta, \phi)`, so the gradient and Hessian are finite on
    the :math:`z` axis. The ``l_max`` argument of the class is static, and the
    cost grows as :math:`l_\mathrm{max}^2`.

    References
    ----------
    .. [BT08Multipole] Binney, J., & Tremaine, S. (2008). Galactic Dynamics,
       2nd ed. Princeton University Press, Sec. 2.4.

    Examples
    --------
    >>> import numpy as np
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> host = gp.HernquistPotential(
    ...     m_tot=u.Q(1e12, "Msun"), r_s=u.Q(15, "kpc"), units="galactic")
    >>> S = np.zeros((3, 3))
    >>> S[2, 0] = 1.0
    >>> expansion = gp.MultipolePotential(
    ...     m_tot=u.Q(1e11, "Msun"), r_s=u.Q(50, "kpc"), l_max=2,
    ...     ISlm=S, ITlm=np.zeros((3, 3)), OSlm=S, OTlm=np.zeros((3, 3)),
    ...     units="galactic")
    >>> pot = host + expansion
    >>> type(pot).__name__
    'CompositePotential'

    The expansion adds its own acceleration to the host, and its density is
    zero.

    >>> x = u.Q([8.0, 0.0, 3.0], "kpc")
    >>> t = u.Q(0.0, "Gyr")
    >>> a = pot.acceleration(x, t) - host.acceleration(x, t)
    >>> bool(np.allclose(a.value, expansion.acceleration(x, t).value, rtol=1e-3))
    True
    >>> bool(expansion.density(x, t).value == 0)
    True
    """

    ISlm: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="dimensionless",
        doc=r"Inner spherical harmonic coefficients for the $\cos(m \phi)$ terms.",
    )

    ITlm: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="dimensionless",
        doc=r"Inner Spherical harmonic coefficients for the $\sin(m \phi)$ terms.",
    )

    OSlm: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="dimensionless",
        doc=r"Outer spherical harmonic coefficients for the $\cos(m \phi)$ terms.",
    )

    OTlm: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="dimensionless",
        doc=r"Outer Spherical harmonic coefficients for the $\sin(m \phi)$ terms.",
    )

    def __check_init__(self) -> None:
        shape = (self.l_max + 1, self.l_max + 1)
        t = u.Q(0.0, "Gyr")
        iss, its = self.ISlm(t).shape, self.ITlm(t).shape
        oss, ots = self.OSlm(t).shape, self.OTlm(t).shape
        # Check shapes match expected
        msg = "I/OSlm and I/OTlm must have the shape (l_max + 1, l_max + 1)."
        pred = (iss != shape) or (its != shape) or (oss != shape) or (ots != shape)
        _ = eqx.error_if(t, pred, msg)

    @ft.partial(jax.jit)
    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtFloatSz0:
        # Parse inputs
        xyz = ustrip_float(self.units["length"], xyz)

        # Compute
        params = self.params(t)
        return potential(params, xyz)  # type: ignore[no-any-return]


# ===================================================================


@ft.partial(jax.jit)
def density(p: gt.Params, xyz: gt.Sz3, /) -> gt.FloatSz0:
    r"""Density of a multipole expansion: exactly zero.

    Every term is a solid harmonic, :math:`\nabla^2 \Phi = 0` for :math:`r > 0`,
    so there is no mass away from the origin. The same function is the
    ``density`` of the inner, outer and combined multipole kernels.

    For float32 and float64 positions and parameters the dtype is the one that
    ``potential`` has for the same inputs. An integer position is first made
    the default float type, and the result is then promoted with the arrays in
    ``p`` by JAX's rules.
    """
    dtype = jnp.result_type(jnp.result_type(xyz, float), *jax.tree.leaves(p))
    return jnp.zeros(xyz.shape[:-1], dtype=dtype)  # type: ignore[no-any-return]


@ft.partial(jax.jit)
def potential(p: gt.Params, xyz: gt.Sz3, /) -> gt.FloatSz0:
    r"""Potential of the combined inner and outer multipole expansion.

    .. math::

        \Phi = \frac{G m_{\mathrm{tot}}}{r_s}
            \sum_{l=0}^{l_\mathrm{max}} \sum_{m=0}^{l}
            \Big[ \big(s^l\, IS_{lm} + s^{-(l+1)}\, OS_{lm}\big)
                  \,\mathrm{Re}\,Y_l^m
                + \big(s^l\, IT_{lm} + s^{-(l+1)}\, OT_{lm}\big)
                  \,\mathrm{Im}\,Y_l^m \Big]

    with :math:`s = r / r_s`. The maximum degree is read from the coefficient
    shape, :math:`l_\mathrm{max} =` ``p["ISlm"].shape[0] - 1``. The function
    works on one point of shape ``(3,)``. Without runtime typechecking a
    leading batch ``(..., 3)`` also works, as the class uses it, but it is not
    part of the contract.
    """
    return inner_sum(p, xyz, p["ISlm"], p["ITlm"]) + outer_sum(
        p, xyz, p["OSlm"], p["OTlm"]
    )


def inner_sum(p: gt.Params, xyz: gt.Sz3, S: jax.Array, T: jax.Array, /) -> gt.FloatSz0:
    r"""Sum the inner terms :math:`s^l Y_l^m`, times :math:`G m_\mathrm{tot} / r_s`.

    The tables are indexed ``[..., l, m]``, so a leading batch of times works,
    and the maximum degree is the number of rows minus one. A table with fewer
    columns than rows raises a shape error. Each term is a regular solid
    harmonic from `iter_solid_harmonics`, and derivatives of every order come
    from the ladder relations, through `_harmonic_sum_jvp`.
    """
    q = xyz / jnp.expand_dims(p["r_s"], -1)
    S, T = _float_tables(S, T, q)
    summed = _inner_harmonic_sum(S, T, q)
    return p["G"] * p["m_tot"] / p["r_s"] * summed


def outer_sum(p: gt.Params, xyz: gt.Sz3, S: jax.Array, T: jax.Array, /) -> gt.FloatSz0:
    r"""Sum the outer terms :math:`s^{-(l+1)} Y_l^m`, with the same prefactor.

    The tables are indexed as in `inner_sum`. A degree whose coefficients are
    all zero adds exactly zero, in the value and in position derivatives of
    every order.
    """
    q = xyz / jnp.expand_dims(p["r_s"], -1)
    S, T = _float_tables(S, T, q)
    n = S.shape[-2]
    tri = np.tri(n, dtype=bool)
    live = jnp.any(tri & ((S[..., :n] != 0) | (T[..., :n] != 0)), axis=-1)
    # The formula's s = r / r_s is signed, and |q|^-(l+1) Y(q / |q|) differs
    # from s^-(l+1) Y(x / |x|) by sign(r_s) at every l.
    summed = jnp.sign(p["r_s"]) * _outer_harmonic_sum(S, T, q, live)
    return p["G"] * p["m_tot"] / p["r_s"] * summed  # type: ignore[no-any-return]


def _float_tables(
    S: jax.Array, T: jax.Array, q: jax.Array, /
) -> tuple[jax.Array, jax.Array]:
    """Check the table shapes and give them the float dtype of the computation.

    The ladder coefficients take the tables' dtype, so integer or float32
    tables with float64 positions, or a strongly typed float64 scale radius,
    would round them. A Python-float scale radius is weakly typed and does
    not count.
    """
    if S.shape[-1] < S.shape[-2] or T.shape[-1] < T.shape[-2]:
        msg = f"tables need at least as many columns as rows, got {S.shape}, {T.shape}"
        raise ValueError(msg)
    dtype = jnp.result_type(S, T, q, float)
    return S.astype(dtype), T.astype(dtype)


@jax.custom_jvp
def _inner_harmonic_sum(S: jax.Array, T: jax.Array, q: jax.Array, /) -> jax.Array:
    r"""Sum :math:`S_{lm} \mathrm{Re}\,R_l^m(q) + T_{lm} \mathrm{Im}\,R_l^m(q)`."""
    terms = [
        S[..., l, m] * re + T[..., l, m] * im
        for l, m, re, im in iter_solid_harmonics(S.shape[-2] - 1, q)
    ]
    return jnp.sum(jnp.stack(terms), axis=0)  # type: ignore[no-any-return]


@jax.custom_jvp
def _outer_harmonic_sum(
    S: jax.Array, T: jax.Array, q: jax.Array, live: jax.Array, /
) -> jax.Array:
    r"""Sum :math:`|q|^{-(l+1)} (S_{lm} \mathrm{Re} Y_l^m + T_{lm} \mathrm{Im} Y_l^m)`.

    Only the degrees where ``live[..., l]`` is true are added, so a degree
    with zero coefficients stays zero near the origin, where
    :math:`|q|^{-(l+1)}` overflows. Position derivatives shift ``live`` with
    the degree; the derivative in the tables adds every degree.
    """
    s, uvec = scaled_radius_and_direction(q, jnp.ones((), dtype=q.dtype))
    l_max = S.shape[-2] - 1
    degrees: list[list[jax.Array]] = [[] for _ in range(l_max + 1)]
    for l, m, re, im in iter_Ylm(l_max, uvec):
        degrees[l].append(S[..., l, m] * re + T[..., l, m] * im)
    terms = [
        jnp.where(live[..., l], sum(d) * s ** (-l - 1), 0)
        for l, d in enumerate(degrees)
    ]
    return jnp.sum(jnp.stack(terms), axis=0)  # type: ignore[no-any-return]


def _ladder_coefficients(l_max: int, step: int) -> tuple[np.ndarray, ...]:
    r"""Give the ladder coefficients of :math:`\partial_z` and :math:`\partial_\pm`.

    With :math:`\partial_\pm = \partial_x \pm i \partial_y`, the regular
    harmonics (``step = -1``) obey, with :math:`c = \sqrt{(2l+1)/(2l-1)}`,

    .. math::

        \partial_z R_l^m = c \sqrt{(l-m)(l+m)} R_{l-1}^m, \quad
        \partial_+ R_l^m = c \sqrt{(l-m)(l-m-1)} R_{l-1}^{m+1}, \quad
        \partial_- R_l^m = -c \sqrt{(l+m)(l+m-1)} R_{l-1}^{m-1},

    and the irregular :math:`I_l^m = r^{-(l+1)} Y_l^m` (``step = +1``), with
    :math:`c = \sqrt{(2l+1)/(2l+3)}`,

    .. math::

        \partial_z I_l^m = -c \sqrt{(l+1-m)(l+1+m)} I_{l+1}^m, \quad
        \partial_+ I_l^m = c \sqrt{(l+m+1)(l+m+2)} I_{l+1}^{m+1}, \quad
        \partial_- I_l^m = -c \sqrt{(l-m+1)(l-m+2)} I_{l+1}^{m-1}.

    Indexed ``[l, m]`` by the term they act on, for :math:`-1 \le m \le
    l_\mathrm{max} + 2`, and zero where the term does not exist.
    """
    l = np.arange(l_max + 1)[:, None]
    m = np.arange(-1, l_max + 3)[None, :]
    ok = np.abs(m) <= l
    if step < 0:
        c = np.sqrt((2 * l + 1) / np.maximum(2 * l - 1, 1))
        z, up, dn = (l - m) * (l + m), (l - m) * (l - m - 1), -(l + m) * (l + m - 1)
    else:
        c = np.sqrt((2 * l + 1) / (2 * l + 3))
        z, up, dn = (
            -(l + 1 - m) * (l + 1 + m),
            (l + m + 1) * (l + m + 2),
            -(l - m + 1) * (l - m + 2),
        )
    return tuple(
        np.where(ok, c * np.sign(k) * np.sqrt(np.abs(k)), 0) for k in (z, up, dn)
    )


def _ladder(S: jax.Array, T: jax.Array, step: int) -> tuple[jax.Array, jax.Array]:
    r"""Tables of the :math:`x, y, z` derivatives of the sum, on a new axis ``-3``.

    The sum is :math:`\mathrm{Re} \sum_{m \ge 0} W_{lm} R_l^m` with
    :math:`W = S - iT`, or the same over :math:`m` from :math:`-l` to :math:`l`
    with :math:`V_m = W_m / 2` for :math:`m > 0`, :math:`V_0 = S_0` and
    :math:`V_{-m} = (-1)^m \bar{V}_m`. The derivatives move each term one degree,
    by `_ladder_coefficients`, and the result is folded back to :math:`S, T`.
    """
    l_max = S.shape[-2] - 1
    n_out = l_max + 1 + step  # rows of the derivative's tables
    tri = np.tri(l_max + 1, dtype=bool)
    w = jnp.where(tri, S[..., : l_max + 1] - 1j * T[..., : l_max + 1], 0)
    v = jnp.where(np.arange(l_max + 1) == 0, w.real, w / 2)
    pad = [(0, 0)] * (v.ndim - 1)
    v = jnp.pad(v, [*pad, (1, 2)])  # m = -1 .. l_max + 2
    v = v.at[..., 0].set(-jnp.conj(v[..., 2]))
    cz, cup, cdn = (c.astype(S.dtype) for c in _ladder_coefficients(l_max, step))
    k = n_out  # columns of the output, m' = 0 .. n_out - 1
    dz = cz[:, 1 : k + 1] * v[..., 1 : k + 1]
    dup = cup[:, 0:k] * v[..., 0:k]  # from m' - 1
    ddn = cdn[:, 2 : k + 2] * v[..., 2 : k + 2]  # from m' + 1
    out = jnp.stack([(dup + ddn) / 2, (dup - ddn) / 2j, dz], axis=-3)
    if step < 0:
        out = out[..., 1:, :]
    else:
        out = jnp.pad(out, [*pad[:-1], (0, 0), (1, 0), (0, 0)])
    out = jnp.concat([out[..., :1], 2 * out[..., 1:]], axis=-1)
    return out.real, -out.imag


def _harmonic_sum_jvp(
    f: Any, step: int, primals: tuple[jax.Array, ...], tangents: tuple[Any, ...]
) -> tuple[jax.Array, jax.Array]:
    S, T, q, *live = primals  # `live` only for the outer sum
    dS, dT, dq, *_ = tangents
    parts = []
    if not (isinstance(dS, SymbolicZero) and isinstance(dT, SymbolicZero)):
        dS = jnp.zeros_like(S) if isinstance(dS, SymbolicZero) else dS
        dT = jnp.zeros_like(T) if isinstance(dT, SymbolicZero) else dT
        every = [jnp.ones_like(x) for x in live]
        parts.append(f(dS, dT, q, *every))  # the sum is linear in the tables
    if not isinstance(dq, SymbolicZero) and S.shape[-2] + step > 0:
        gS, gT = _ladder(S, T, step)
        shifted = [
            jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(1, 0)])[..., None, :] for x in live
        ]
        parts.append(jnp.sum(f(gS, gT, q[..., None, :], *shifted) * dq, axis=-1))
    out = f(*primals)
    return out, sum(parts, jnp.zeros_like(out))


_inner_harmonic_sum.defjvp(
    ft.partial(_harmonic_sum_jvp, _inner_harmonic_sum, -1), symbolic_zeros=True
)
_outer_harmonic_sum.defjvp(
    ft.partial(_harmonic_sum_jvp, _outer_harmonic_sum, +1), symbolic_zeros=True
)


# Derived quantities, built from the kernels above.
laplacian = poisson_laplacian(density)
gradient = cartesian_gradient(potential)
hessian = cartesian_hessian(potential)


# ===== Helper functions =====


def scaled_radius_and_direction(
    q: gt.BtSz3, r_s: gt.Sz0, /
) -> tuple[gt.BtFloatSz0, gt.BtSz3]:
    r"""Split Cartesian positions into :math:`r/r_s` and a unit direction.

    .. math::

        r = \sqrt{x^2 + y^2 + z^2}, \qquad \hat{q} = q / r

    The angular dependence is carried by the Cartesian unit vector rather than
    by :math:`(\theta, \phi)`: ``atan2(y, x)`` has gradient
    :math:`-y/(x^2+y^2)`, which is :math:`0/0` on the whole z-axis, so any
    :math:`m \ge 1` term built from it has NaN Cartesian derivatives there.

    The scaled radius uses `safe_vector_norm`, which floors ``r`` at
    ``sqrt(finfo(dtype).tiny)`` -- around 1e-154 in float64. Without that,
    :math:`\hat{q} = q/r` is ``0/0`` at the origin and the value itself, not
    just its derivatives, comes back NaN.

    The *direction* needs a larger floor than the radius does. The second
    derivative of :math:`q/r` carries a :math:`1/r^3` term, and at
    :math:`r \sim 10^{-154}` that cubes straight past the bottom of float64
    and evaluates to ``inf``, so the hessian is NaN even though the value and
    the gradient are finite. Flooring the direction's denominator at
    ``tiny**(1/3)`` keeps :math:`r^3` representable.

    That floor does perturb the direction for sufficiently small non-zero
    :math:`|q|`: measured in float64, ``q / r`` is bit-identical with and
    without it down to :math:`|q| \sim 10^{-90}` and starts to differ by
    :math:`10^{-95}`. Both floors therefore sit some eighty orders of
    magnitude below any physical position, but "unchanged everywhere except
    the origin" would be too strong a claim. The returned ``s`` is unaffected
    either way, since it is built from the ``r`` that is not floored for the
    direction.
    """
    r = safe_vector_norm(q)
    # `tiny**(2/3)` inside the square root floors `r` itself at `tiny**(1/3)`.
    cube_safe = jnp.finfo(jnp.promote_types(q.dtype, float)).tiny ** (2 / 3)
    r_dir = jnp.sqrt(jnp.sum(jnp.square(q), axis=-1) + cube_safe)
    return r / r_s, q / r_dir[..., None]
