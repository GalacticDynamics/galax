"""Private module with the shared parts of the MN3 disk potentials.

The classes and their functions are in `mn3exponential` and `mn3sech2`.
"""

__all__ = [
    "AbstractMN3Potential",
    "component_params",
]

import abc
from dataclasses import KW_ONLY

from jaxtyping import Array
from typing import Any, Final

import equinox as eqx
import numpy as np

import quaxed.numpy as jnp
import unxt as u
from unxt.unitsystems import dimensionless
from xmmutablemap import ImmutableMap

import galax.potential.custom_types as gt
from . import miyamotonagai as mn
from galax.potential._src.base import default_constants
from galax.potential._src.base_single import (
    AbstractSinglePotential,
    LaplacianFromDensityMixin,
)
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.symmetry import Symmetry

MN3_K_POS_DENS: Final = np.array(
    [
        [0.0036, -0.0330, 0.1117, -0.1335, 0.1749],
        [-0.0131, 0.1090, -0.3035, 0.2921, -5.7976],
        [-0.0048, 0.0454, -0.1425, 0.1012, 6.7120],
        [-0.0158, 0.0993, -0.2070, -0.7089, 0.6445],
        [-0.0319, 0.1514, -0.1279, -0.9325, 2.6836],
        [-0.0326, 0.1816, -0.2943, -0.6329, 2.3193],
    ]
)
MN3_K_NEG_DENS: Final = np.array(
    [
        [-0.0090, 0.0640, -0.1653, 0.1164, 1.9487],
        [0.0173, -0.0903, 0.0877, 0.2029, -1.3077],
        [-0.0051, 0.0287, -0.0361, -0.0544, 0.2242],
        [-0.0358, 0.2610, -0.6987, -0.1193, 2.0074],
        [-0.0830, 0.4992, -0.7967, -1.2966, 4.4441],
        [-0.0247, 0.1718, -0.4124, -0.5944, 0.7333],
    ]
)
MN3_B_COEFFS_EXP: Final = np.array([-0.269, 1.08, 1.092])
MN3_B_COEFFS_SECH2: Final = np.array([-0.033, 0.262, 0.659])


def component_params(
    m_tot: Any,
    h_R: Any,
    hzR: Any,
    b_coeffs: Any,
    positive_density: bool,  # noqa: FBT001
    dtype: Any,
    /,
) -> tuple[Any, Any, Any]:
    """Return the masses, ``a`` values and ``b`` of the three components.

    ``hzR`` is ``h_z / h_R``, a dimensionless number. The fit tables are cast to
    ``dtype``, so a float32 input gives a float32 result.
    """
    K = jnp.asarray(MN3_K_POS_DENS if positive_density else MN3_K_NEG_DENS, dtype=dtype)
    # get b / h_R with fitting functions:
    b_hR = jnp.asarray(b_coeffs, dtype=dtype) @ jnp.array(
        [hzR**3, hzR**2, hzR], dtype=dtype
    )
    param_vec = K @ jnp.vander(b_hR[None], N=5)[0]
    # use the fitting function to get the Miyamoto-Nagai component parameters
    return param_vec[:3] * m_tot, param_vec[3:] * h_R, b_hR * h_R


class AbstractMN3Potential(LaplacianFromDensityMixin, AbstractSinglePotential):
    """A base class for sums of three Miyamoto-Nagai disk potentials."""

    m_tot: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="mass", doc="Total mass of the potential."
    )

    h_R: AbstractParameter = ParameterField(  # type: ignore[assignment] # noqa: N815
        dimensions="length", doc="Radial (exponential) scale length."
    )

    h_z: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="length", doc="The vertical scale height."
    )

    positive_density: bool = eqx.field(default=False, static=True)
    """
    If ``True``, the density will be positive everywhere, but is only a good
    approximation of the exponential density within about 5 disk scale lengths. If
    ``False``, the density will be negative in some regions, but is a better
    approximation out to about 7 or 8 disk scale lengths.
    """

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )

    symmetry = Symmetry.ZROTATION_ZREFLECTION
    """`Symmetry.ZROTATION_ZREFLECTION`: the density depends on $R$ and $|z|$."""

    @property
    @abc.abstractmethod
    def _b_coeffs(self) -> Array:
        """The coefficients to use for computing b / h_R."""
        raise NotImplementedError  # pragma: no cover

    def _get_mn_components(
        self, t: gt.BBtQorVSz0, /, dtype: Any = float
    ) -> tuple[
        mn.MiyamotoNagaiPotential, mn.MiyamotoNagaiPotential, mn.MiyamotoNagaiPotential
    ]:
        hR = self.h_R(t)
        hzR = (self.h_z(t) / hR).ustrip(dimensionless)
        mn_ms, mn_as, mn_b = component_params(
            self.m_tot(t), hR, hzR, self._b_coeffs, self.positive_density, dtype
        )
        return (
            mn.MiyamotoNagaiPotential(
                m_tot=mn_ms[0],
                a=mn_as[0],
                b=mn_b,
                units=self.units,
                constants=self.constants,
            ),
            mn.MiyamotoNagaiPotential(
                m_tot=mn_ms[1],
                a=mn_as[1],
                b=mn_b,
                units=self.units,
                constants=self.constants,
            ),
            mn.MiyamotoNagaiPotential(
                m_tot=mn_ms[2],
                a=mn_as[2],
                b=mn_b,
                units=self.units,
                constants=self.constants,
            ),
        )
