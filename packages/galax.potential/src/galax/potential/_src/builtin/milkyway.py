"""galax: Galactic Dynamix in Jax."""

__all__ = [
    "BovyMWPotential2014",
    "LM10Potential",
    "MilkyWayPotential",
    "MilkyWayPotential2022",
]


from dataclasses import KW_ONLY

from typing import final

import equinox as eqx

import unxt as u
from xmmutablemap import ImmutableMap

from .const import SQRT2
from .hernquist import HernquistPotential
from .lmj09logarithmic import LMJ09LogarithmicPotential
from .miyamotonagai import MiyamotoNagaiPotential
from .mn3sech2 import MN3Sech2Potential
from .nfw import NFWPotential
from .powerlawcutoff import PowerLawCutoffPotential
from galax.potential._src.base import default_constants
from galax.potential._src.base_multi import AbstractPreCompositedPotential

# ===================================================================


@final
class BovyMWPotential2014(AbstractPreCompositedPotential):
    """``MWPotential2014`` from Bovy (2015).

    An implementation of the ``MWPotential2014``
    `from galpy <https://galpy.readthedocs.io/en/latest/potential.html>`_
    and described in `Bovy (2015)
    <https://ui.adsabs.harvard.edu/#abs/2015ApJS..216...29B/abstract>`_.

    This potential consists of a spherical bulge and dark matter halo, and a
    Miyamoto-Nagai disk component.

    Parameters
    ----------
    units : `~gala.units.UnitSystem` (optional)
        Set of non-reducible units that specify (at minimum) the
        length, mass, time, and angle units.
    disk : dict (optional)
        Parameters to be passed to the :class:`~gala.potential.MiyamotoNagaiPotential`.
    bulge : dict (optional)
        Parameters to be passed to the :class:`~gala.potential.PowerLawCutoffPotential`.
    halo : dict (optional)
        Parameters to be passed to the :class:`~gala.potential.NFWPotential`.

    Note: in subclassing, order of arguments must match order of potential
    components added at bottom of init.

    Examples
    --------
    >>> import unxt as u
    """

    disk: MiyamotoNagaiPotential = eqx.field(
        default_factory=lambda: MiyamotoNagaiPotential(
            m_tot=u.Q(68_193_902_782.346756, "Msun"),
            a=u.Q(3.0, "kpc"),
            b=u.Q(280, "pc"),
            units="galactic",
        ),
        converter=MiyamotoNagaiPotential.from_,
    )
    bulge: PowerLawCutoffPotential = eqx.field(
        default_factory=lambda: PowerLawCutoffPotential(
            m_tot=u.Q(4501365375.06545, "Msun"),
            alpha=1.8,
            r_c=u.Q(1.9, "kpc"),
            units="galactic",
        ),
        converter=PowerLawCutoffPotential.from_,
    )
    halo: NFWPotential = eqx.field(
        default_factory=lambda: NFWPotential(
            m=u.Q(4.3683325e11, "Msun"),
            r_s=u.Q(16, "kpc"),
            units="galactic",
        ),
        converter=NFWPotential.from_,
    )
    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(
        default=u.unitsystems.galactic, static=True, converter=u.unitsystem
    )
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )


@final
class LM10Potential(AbstractPreCompositedPotential):
    """Law & Majewski (2010) Milky Way mass model.

    The Galactic potential used by Law and Majewski (2010) to represent the
    Milky Way as a three-component sum of disk, bulge, and halo.

    The disk potential is an axisymmetric
    :class:`~galax.potential.MiyamotoNagaiPotential`, the bulge potential is a
    spherical :class:`~galax.potential.HernquistPotential`, and the halo
    potential is a triaxial :class:`~galax.potential.LMJ09LogarithmicPotential`.

    Default parameters are fixed to those found in LM10 by fitting N-body
    simulations to the Sagittarius stream.

    Parameters
    ----------
    units : `~galax.units.UnitSystem` (optional)
        Set of non-reducible units that specify (at minimum) the length, mass,
        time, and angle units.
    disk : dict (optional)
        Parameters to be passed to the
        :class:`~galax.potential.MiyamotoNagaiPotential`.
    bulge : dict (optional)
        Parameters to be passed to the
        :class:`~galax.potential.HernquistPotential`.
    halo : dict (optional)
        Parameters to be passed to the
        :class:`~galax.potential.LMJ09LogarithmicPotential`.

    Note: in subclassing, order of arguments must match order of potential
    components added at bottom of init.
    """

    disk: MiyamotoNagaiPotential = eqx.field(
        default_factory=lambda: MiyamotoNagaiPotential(
            m_tot=u.Q(1e11, "Msun"),
            a=u.Q(6.5, "kpc"),
            b=u.Q(0.26, "kpc"),
            units="galactic",
        ),
        converter=MiyamotoNagaiPotential.from_,
    )
    bulge: HernquistPotential = eqx.field(
        default_factory=lambda: HernquistPotential(
            m_tot=u.Q(3.4e10, "Msun"),
            r_s=u.Q(0.7, "kpc"),
            units="galactic",
        ),
        converter=HernquistPotential.from_,
    )
    halo: LMJ09LogarithmicPotential = eqx.field(
        default_factory=lambda: LMJ09LogarithmicPotential(
            v_c=u.Q(SQRT2 * 121.858, "km / s"),
            r_s=u.Q(12.0, "kpc"),
            q1=1.38,
            q2=1.0,
            q3=1.36,
            phi=u.Q(97, "degree"),
            units="galactic",
        ),
        converter=LMJ09LogarithmicPotential.from_,
    )
    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(
        default=u.unitsystems.galactic, static=True, converter=u.unitsystem
    )
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )


@final
class MilkyWayPotential(AbstractPreCompositedPotential):
    """Milky Way mass model.

    A simple mass-model for the Milky Way consisting of a spherical nucleus and
    bulge, a Miyamoto-Nagai disk, and a spherical NFW dark matter halo.

    The disk model is taken from `Bovy (2015)
    <https://ui.adsabs.harvard.edu/#abs/2015ApJS..216...29B/abstract>`_ - if you
    use this potential, please also cite that work.

    The default halo and nucleus parameters are fixed by fitting to a
    compilation of mass measurements of the Milky Way, from 10 pc to 200 kpc.

    Parameters
    ----------
    units : `~unxt.AbstractUnitSystem` (optional)
        Set of non-reducible units.
    disk : dict (optional)
        Parameters to be passed to the :class:`~galax.potential.MiyamotoNagaiPotential`.
    bulge : dict (optional)
        Parameters to be passed to the :class:`~galax.potential.HernquistPotential`.
    halo : dict (optional)
        Parameters to be passed to the :class:`~galax.potential.NFWPotential`.
    nucleus : dict (optional)
        Parameters to be passed to the :class:`~galax.potential.HernquistPotential`.

    Note: in subclassing, order of arguments must match order of potential
    components added at bottom of init.
    """

    disk: MiyamotoNagaiPotential = eqx.field(
        default_factory=lambda: MiyamotoNagaiPotential(
            m_tot=u.Q(6.8e10, "Msun"),
            a=u.Q(3.0, "kpc"),
            b=u.Q(0.28, "kpc"),
            units="galactic",
        ),
        converter=MiyamotoNagaiPotential.from_,
    )
    halo: NFWPotential = eqx.field(
        default_factory=lambda: NFWPotential(
            m=u.Q(5.4e11, "Msun"), r_s=u.Q(15.62, "kpc"), units="galactic"
        ),
        converter=NFWPotential.from_,
    )
    bulge: HernquistPotential = eqx.field(
        default_factory=lambda: HernquistPotential(
            m_tot=u.Q(5e9, "Msun"), r_s=u.Q(1.0, "kpc"), units="galactic"
        ),
        converter=HernquistPotential.from_,
    )
    nucleus: HernquistPotential = eqx.field(
        default_factory=lambda: HernquistPotential(
            m_tot=u.Q(1.71e9, "Msun"), r_s=u.Q(70, "pc"), units="galactic"
        ),
        converter=HernquistPotential.from_,
    )
    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(
        default=u.unitsystems.galactic, static=True, converter=u.unitsystem
    )
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )


@final
class MilkyWayPotential2022(AbstractPreCompositedPotential):
    """Milky Way mass model.

    A mass-model for the Milky Way consisting of a spherical nucleus and bulge,
    a 3-component sum of Miyamoto-Nagai disks to represent an exponential disk,
    and a spherical NFW dark matter halo.

    The disk's radial scale length, 2.6 kpc, and vertical scale height, 0.3 kpc,
    are the values in the review of `Bland-Hawthorn & Gerhard (2016)
    <https://doi.org/10.1146/annurev-astro-081915-023441>`_, as adopted by `Hunt
    et al. (2022) <https://doi.org/10.1093/mnrasl/slac082>`_. Bland-Hawthorn &
    Gerhard give 0.3 kpc for an exponential vertical profile, and the model uses
    it as the scale height of its sech² profile, which makes the disk thinner.
    The bulge is the same as in :class:`~galax.potential.MilkyWayPotential`.

    The default disk mass and the halo and nucleus parameters are fixed by
    fitting to a compilation of mass measurements of the Milky Way, from 10 pc
    to 200 kpc, in which the circular velocity curve of `Eilers et al. (2019)
    <https://doi.org/10.3847/1538-4357/aaf648>`_ inside 15 kpc replaces the
    three measurements near the Sun.

    Parameters
    ----------
    units : `~unxt.AbstractUnitSystem` (optional)
        Set of non-reducible units.
    disk : dict (optional)
        Parameters to be passed to the
        :class:`~galax.potential.MN3Sech2Potential`.
    bulge : dict (optional)
        Parameters to be passed to the
        :class:`~galax.potential.HernquistPotential`.
    halo : dict (optional)
        Parameters to be passed to the :class:`~galax.potential.NFWPotential`.
    nucleus : dict (optional)
        Parameters to be passed to the
        :class:`~galax.potential.HernquistPotential`.

    Note: in subclassing, order of arguments must match order of potential
    components added at bottom of init.
    """

    disk: MN3Sech2Potential = eqx.field(
        default_factory=lambda: MN3Sech2Potential(
            m_tot=u.Q(4.7717e10, "Msun"),
            h_R=u.Q(2.6, "kpc"),
            h_z=u.Q(0.3, "kpc"),
            positive_density=True,
            units="galactic",
        ),
        converter=MN3Sech2Potential.from_,
    )
    halo: NFWPotential = eqx.field(
        default_factory=lambda: NFWPotential(
            m=u.Q(5.5427e11, "Msun"),
            r_s=u.Q(15.626, "kpc"),
            units="galactic",
        ),
        converter=NFWPotential.from_,
    )
    bulge: HernquistPotential = eqx.field(
        default_factory=lambda: HernquistPotential(
            m_tot=u.Q(5e9, "Msun"), r_s=u.Q(1.0, "kpc"), units="galactic"
        ),
        converter=HernquistPotential.from_,
    )
    nucleus: HernquistPotential = eqx.field(
        default_factory=lambda: HernquistPotential(
            m_tot=u.Q(1.8142e9, "Msun"),
            r_s=u.Q(68.8867, "pc"),
            units="galactic",
        ),
        converter=HernquistPotential.from_,
    )
    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(
        default=u.unitsystems.galactic, static=True, converter=u.unitsystem
    )
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )
