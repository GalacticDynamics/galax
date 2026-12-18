"""Private module that defines `HarmonicOscillatorPotential` and its functions.

The public API is `galax.potential.harmonicoscillator`.
"""

__all__ = [
    # class
    "HarmonicOscillatorPotential",
    # functions
    "density",
    "gradient",
    "hessian",
    "laplacian",
    "potential",
]

import functools as ft
from dataclasses import KW_ONLY

from typing import Annotated, final

import equinox as eqx
import jax

import quaxed.numpy as jnp
import unxt as u
from xmmutablemap import ImmutableMap

import galax.potential.custom_types as gt
from galax.potential._src.base import default_constants
from galax.potential._src.base_single import AbstractSinglePotential
from galax.potential._src.kernels import cartesian_gradient, cartesian_hessian
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.powers import Powers
from galax.potential._src.symmetry import SpatialSymmetry
from galax.potential._src.utils import ustrip_float


@final
class HarmonicOscillatorPotential(AbstractSinglePotential):
    r"""Harmonic oscillator potential.

    The potential of a three-dimensional harmonic oscillator,

    $$
    \Phi(\mathbf{q}, t) = \frac{1}{2} \sum_i (\omega_i(t)\, q_i)^2,
    $$

    where $q_i$ are the Cartesian coordinates and $\omega_i$ the
    frequencies. `omega` is a scalar, shared by all axes, or a vector with one
    frequency per axis. The potential is isotropic only for a scalar `omega`,
    so the class asserts only the reflection symmetry in each coordinate plane.

    The density follows from Poisson's equation, $\nabla^2 \Phi = 4 \pi G
    \rho$, and is uniform,

    $$
    \rho = \frac{1}{4 \pi G} \sum_i \omega_i^2.
    $$

    The density needs the gravitational constant, so it fails with a
    `ValueError` if `constants` has no `"G"`; the Laplacian does not.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.HarmonicOscillatorPotential(omega=u.Q(1, "1 / Myr"),
    ...                                      units="galactic")
    >>> pot
    HarmonicOscillatorPotential(
      units=unitsystem(...),
      constants=ImmutableMap({'G': ...}),
      omega=Constant(value=Quantity(weak_i64[], unit='1 / Myr'))
    )

    >>> q = u.Q([1.0, 0, 0], "kpc")
    >>> t = u.Q(0, "Gyr")

    >>> pot.potential(q, t)
    Q(0.5, 'kpc2 / Myr2')

    >>> pot.density(q, t)
    Q(5.30693121e+10, 'solMass / kpc3')

    A vector `omega` gives one frequency per axis.

    >>> pot = gp.HarmonicOscillatorPotential(omega=u.Q([1.0, 2.0, 3.0], "1 / Myr"),
    ...                                      units="galactic")
    >>> pot.potential(u.Q([1.0, 1.0, 1.0], "kpc"), t)
    Q(7., 'kpc2 / Myr2')

    """

    omega: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="frequency", doc="The frequency."
    )

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )

    spatial_symmetry = SpatialSymmetry.PLANE_REFLECTION
    """`SpatialSymmetry.PLANE_REFLECTION`: the potential is even in $x$, $y$ and $z$."""

    @ft.partial(jax.jit)
    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        # Parse inputs
        xyz = ustrip_float(self.units["length"], xyz)

        # Compute
        params = self.params(t)
        return potential(params, xyz)  # type: ignore[no-any-return]

    @ft.partial(jax.jit)
    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtFloatSz0:
        # Parse inputs
        xyz = ustrip_float(self.units["length"], xyz)

        # Compute
        params = self.params(t)
        return density(params, xyz)  # type: ignore[no-any-return]


# ====================================================================


@ft.partial(jax.jit)
def potential(
    p: gt.Params, xyz: gt.Sz3, /
) -> Annotated[gt.Sz0, Powers(length=2, other=3)]:
    r"""Potential of the harmonic oscillator.

    $$
    \Phi(\mathbf{q}) = \frac{1}{2} \sum_i (\omega_i\, q_i)^2
    $$

    where $\omega_i$ is `p["omega"]`, a scalar or a vector of three
    frequencies.

    Without runtime typechecking a leading batch of points also works, but it is
    not part of the contract.
    """
    _result = 0.5 * jnp.sum(jnp.square(p["omega"] * xyz), axis=-1)
    return _result  # type: ignore[no-any-return]


@ft.partial(jax.jit)
def laplacian(
    p: gt.Params, xyz: gt.Sz3, /
) -> Annotated[gt.FloatSz0, Powers(length=3, other=2)]:
    r"""Laplacian of the harmonic oscillator potential, uniform in space.

    $$
    \nabla^2 \Phi = \sum_i \omega_i^2
    $$

    A scalar `omega` is shared by all three axes, as in `potential`. The
    result does not need the gravitational constant.

    Without runtime typechecking a leading batch of points also works, but it is
    not part of the contract.
    """
    # `xyz` enters only through its shape and dtype.
    omega = p["omega"] * jnp.ones_like(xyz)
    return jnp.sum(omega**2, axis=-1)  # type: ignore[no-any-return]


@ft.partial(jax.jit)
def density(
    p: gt.Params, xyz: gt.Sz3, /
) -> Annotated[gt.FloatSz0, Powers(length=4, other=3)]:
    r"""Density of the harmonic oscillator, uniform in space.

    $$
    \rho = \frac{1}{4 \pi G} \sum_i \omega_i^2
    $$

    The result needs `p["G"]`, which is missing when the potential was built
    with `constants={}`; then this raises a `ValueError`.

    Without runtime typechecking a leading batch of points also works, but it is
    not part of the contract.
    """
    if "G" not in p:
        msg = "the density needs the gravitational constant 'G' in `constants`"
        raise ValueError(msg)
    return laplacian(p, xyz) / (4 * jnp.pi * p["G"])  # type: ignore[no-any-return]


# Derived quantities, built from the kernels above.
gradient = cartesian_gradient(potential, powers=Powers(length=2, other=2))
hessian = cartesian_hessian(potential, powers=Powers(length=3, other=2))
