"""Private module with the shared parts of the MN3 disk potentials.

The classes and their functions are in `mn3exponential` and `mn3sech2`.
"""

__all__ = ["AbstractMN3Potential", "components"]

from dataclasses import KW_ONLY

from typing import Any, Final

import equinox as eqx
import numpy as np

import quaxed.numpy as jnp
import unxt as u
from xmmutablemap import ImmutableMap

import galax.potential.custom_types as gt
from galax.potential._src.base import default_constants
from galax.potential._src.base_single import (
    AbstractSinglePotential,
    LaplacianFromDensityMixin,
)
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.symmetry import SpatialSymmetry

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


def components(
    p: gt.Params,
    b_coeffs: Any,
    positive_density: bool,  # noqa: FBT001
    dtype: Any,
    /,
) -> list[gt.Params]:
    """Return the Miyamoto-Nagai parameters of the three components of ``p``.

    ``p`` has the keys ``G``, ``m_tot``, ``h_R`` and ``h_z``. The fit tables are
    cast to ``dtype``, so a float32 input gives a float32 result.
    """
    K = jnp.asarray(MN3_K_POS_DENS if positive_density else MN3_K_NEG_DENS, dtype=dtype)
    hzR = p["h_z"] / p["h_R"]
    # get b / h_R with fitting functions:
    b_hR = jnp.asarray(b_coeffs, dtype=dtype) @ jnp.array(
        [hzR**3, hzR**2, hzR], dtype=dtype
    )
    # use the fitting function to get the Miyamoto-Nagai component parameters
    param_vec = K @ jnp.vander(b_hR[None], N=5)[0]
    ms, as_ = param_vec[:3] * p["m_tot"], param_vec[3:] * p["h_R"]
    b = b_hR * p["h_R"]
    return [{"G": p["G"], "m_tot": ms[i], "a": as_[i], "b": b} for i in range(3)]


class AbstractMN3Potential(LaplacianFromDensityMixin, AbstractSinglePotential):
    """A base class for sums of three Miyamoto-Nagai disk potentials."""

    m_tot: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="mass",
        doc=(
            "Mass of the exponential disk that the three components approximate."
            " The masses of the components sum to `m_tot` times a factor that"
            " depends on `h_z / h_R` and `positive_density`."
        ),
    )

    h_R: AbstractParameter = ParameterField(  # type: ignore[assignment] # noqa: N815
        dimensions="length", doc="Radial (exponential) scale length."
    )

    h_z: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="length", doc="The vertical scale height."
    )

    positive_density: bool = eqx.field(default=False, static=True)
    """Choose the fit table of the density; the class description says how."""

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )

    spatial_symmetry = SpatialSymmetry.ZROTATION_ZREFLECTION
    """`SpatialSymmetry.ZROTATION_ZREFLECTION`: the density depends on $R$ and $|z|$."""
