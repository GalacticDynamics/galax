"""Private module that defines `MultipoleInnerPotential` and its functions.

The public API is `galax.potential.MultipoleInnerPotential`, which has no public
module of functions. The overview of what the multipole classes are and how to
use them is in the module docstring of `galax.potential._src.builtin.multipole`.
The base class, the zero ``density``, the ``laplacian``,
`scaled_radius_and_direction` and `solid_harmonic_sum` are shared with the other
multipole modules and live in `galax.potential._src.builtin.multipole`.
"""

__all__ = [
    # class
    "MultipoleInnerPotential",
    # functions
    "density",
    "gradient",
    "hessian",
    "laplacian",
    "potential",
]

import functools as ft

from typing import final

import equinox as eqx
import jax

import quaxed.numpy as jnp
import unxt as u

import galax.potential.custom_types as gt
from .multipole import (
    AbstractMultipolePotential,
    density,
    laplacian,
    solid_harmonic_sum,
)
from galax.potential._src.kernels import (
    cartesian_gradient,
    cartesian_hessian,
)
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.utils import ustrip_float


@final
class MultipoleInnerPotential(AbstractMultipolePotential):
    r"""Multipole inner expansion potential.

    The potential of a source-free expansion in solid harmonics that grow with
    radius, as for the field inside a cavity. With :math:`s = r / r_s` and the
    orthonormal spherical harmonics :math:`Y_l^m(\theta, \phi)`, it is

    .. math::

        \Phi(r,\theta,\phi) = \frac{G m_{\mathrm{tot}}}{r_s}
            \sum_{l=0}^{l_\mathrm{max}} \sum_{m=0}^{l}
            s^l \left( S_{lm}\,\mathrm{Re}\,Y_l^m
                     + T_{lm}\,\mathrm{Im}\,Y_l^m \right),

    where :math:`\mathrm{Re}\,Y_l^m \propto P_l^m(\cos\theta)\cos m\phi` and
    :math:`\mathrm{Im}\,Y_l^m \propto P_l^m(\cos\theta)\sin m\phi`. Here
    :math:`m_{\mathrm{tot}}` is a mass, :math:`r_s` a length and :math:`G` the
    gravitational constant, so :math:`G m_{\mathrm{tot}} / r_s` has the units
    of a potential and the tables ``Slm`` and ``Tlm`` are dimensionless. Each
    is an array of shape ``(l_max + 1, l_max + 1)``, and only the entries with
    :math:`m \le l` are used. The kernel functions of this module take
    :math:`l_\mathrm{max}` from that shape. The harmonics are the orthonormal
    ones with the Condon-Shortley phase, the same as ``mpmath.spherharm`` and
    ``scipy.special.sph_harm_y`` [BT08MultipoleInner]_.

    Every term is a solid harmonic, so :math:`\nabla^2 \Phi = 0` for all
    :math:`r` and the density is exactly zero. The :math:`l = 0` term is the
    constant :math:`G m_{\mathrm{tot}} S_{00} / (r_s \sqrt{4\pi})`, and the
    :math:`l = 1` terms are linear in :math:`x, y, z`, a uniform field.

    The inner expansion is the field in a region that is produced by mass outside
    the region. For a distant perturber the :math:`l = 2` terms are its tidal
    field, the :math:`l = 1` terms a uniform acceleration and the :math:`l = 0`
    term a constant. The class carries no mass, so add it to a host potential that
    carries the mass, as in ``host + perturbation``, which is a
    `~galax.potential.CompositePotential`. The coefficients usually come from the
    perturber's own potential, expanded about the region of interest, and
    describing the perturber through its own potential is generally the better
    formalism. This class holds the resulting expansion.

    Notes
    -----
    The potential is a polynomial in :math:`x, y, z` of degree
    :math:`l_\mathrm{max}`, so its value is smooth everywhere, including the
    origin and the :math:`z` axis. The gradient and the Hessian are by automatic
    differentiation, and they are exact and finite on the :math:`z` axis.

    At the exact origin the gradient and the Hessian are wrong. The direction
    :math:`\vec{q}/r` is floored there, so they are not the derivatives of the
    polynomial: in float64 they differ from the true values (the Hessian of an
    :math:`l = 2` term is not the traceless tidal tensor), and in float32 the
    Hessian is NaN. The tidal field at the centre of a host is the main use of
    this class, so evaluate the gradient and the Hessian a small step away from
    the origin, for example :math:`10^{-3} r_s` in each coordinate. This is a
    known limitation and a fix is planned.

    For :math:`l_\mathrm{max} \ge 1` the potential generically grows without
    bound at large radius, so it models the field in a limited region around the
    origin. It is not the potential of an isolated system.

    For the field outside the sources use
    :class:`~galax.potential.MultipoleOuterPotential`, and for both together
    :class:`~galax.potential.MultipolePotential`.

    References
    ----------
    .. [BT08MultipoleInner] Binney, J., & Tremaine, S. (2008). Galactic
       Dynamics, 2nd ed. Princeton University Press, Sec. 2.4.

    Examples
    --------
    >>> import numpy as np
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> host = gp.HernquistPotential(
    ...     m_tot=u.Q(1e12, "Msun"), r_s=u.Q(15, "kpc"), units="galactic")
    >>> S = np.zeros((3, 3))
    >>> S[2, 0] = 1.0
    >>> expansion = gp.MultipoleInnerPotential(
    ...     m_tot=u.Q(1e11, "Msun"), r_s=u.Q(50, "kpc"), l_max=2,
    ...     Slm=S, Tlm=np.zeros((3, 3)), units="galactic")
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

    Slm: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="dimensionless",
        doc=r"Spherical harmonic coefficients for the $\cos(m \phi)$ terms.",
    )

    Tlm: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="dimensionless",
        doc=r"Spherical harmonic coefficients for the $\sin(m \phi)$ terms.",
    )

    def __check_init__(self) -> None:
        shape = (self.l_max + 1, self.l_max + 1)
        t = u.Q(0.0, "Gyr")
        s_shape, t_shape = self.Slm(t).shape, self.Tlm(t).shape
        # TODO: check shape across time.
        msg = (
            "Slm and Tlm must have the shape (l_max + 1, l_max + 1). "
            f"Slm shape: {s_shape}, Tlm shape: {t_shape}"
        )
        _ = eqx.error_if(t, jnp.logical_or(s_shape != shape, t_shape != shape), msg)

    @ft.partial(jax.jit)
    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtFloatSz0:
        # Parse inputs
        xyz = ustrip_float(self.units, "length", xyz)

        # Compute
        params = self.params(t)
        return potential(params, xyz)  # type: ignore[no-any-return]


# ===================================================================


@ft.partial(jax.jit)
def potential(p: gt.Params, xyz: gt.Sz3, /) -> gt.FloatSz0:
    r"""Potential of the inner multipole expansion.

    .. math::

        \Phi = \frac{G m_{\mathrm{tot}}}{r_s}
            \sum_{l=0}^{l_\mathrm{max}} \sum_{m=0}^{l}
            s^l \left( S_{lm}\,\mathrm{Re}\,Y_l^m
                     + T_{lm}\,\mathrm{Im}\,Y_l^m \right)

    with :math:`s = r / r_s`. The maximum degree is read from the coefficient
    shape, :math:`l_\mathrm{max} =` ``p["Slm"].shape[0] - 1``. The function
    works on one point of shape ``(3,)``. Without runtime typechecking a
    leading batch ``(..., 3)`` also works, as the class uses it, but it is not
    part of the contract.
    """
    return solid_harmonic_sum(p, xyz, (p["Slm"], p["Tlm"], lambda l: l))


# `density` is the exact zero shared by the multipole modules (see
# `galax.potential._src.builtin.multipole.density`), imported above.
# Derived quantities, built from the kernels above.
gradient = cartesian_gradient(potential)
hessian = cartesian_hessian(potential)
