""":mod:`galax.potential`.

Most built-in potentials have a module of plain functions named for the class in
lower case without ``Potential``, e.g. :mod:`galax.potential.plummer` for
``PlummerPotential``. The functions take the parameters ``p = pot.params(t)``
and bare arrays in the unit system of the potential. They work on one point at
a time (``r`` and ``t`` scalars, ``xyz`` of shape ``(3,)``); use ``jax.vmap``
for batches. Spherical modules take ``(p, r)`` for ``potential``, ``density``,
``laplacian``, ``mass_enclosed``, ``dpotential_dr`` and ``d2potential_dr2``, and
``(p, xyz)`` for ``gradient`` and ``hessian``. Non-spherical modules take
``(p, xyz)`` for ``potential``, ``density``, ``laplacian``, ``gradient`` and
``hessian``; ``monarietal2016bar`` adds a trailing scalar ``t``.
``galax.potential.plummer.potential(p, r)`` is a different function from the
dispatched ``galax.potential.potential(pot, xyz, t)``. At the origin a
spherical ``gradient`` is 0 and a spherical ``hessian`` is ``laplacian(p, 0) / 3``
times the identity (``+inf`` on the diagonal for a cusp, never NaN inside the
``laplacian``'s note). Functions of ``r`` expect ``r > 0``. A class keeps the
base-class autodiff for the ``gradient`` and ``hessian`` that a shared helper
builds, except ``ZhaoPotential``, ``gNFWPotential`` (``gradient`` only) and
``NullPotential``, whose classes override them.
"""

__all__ = [
    # Modules
    "axisymmetricgaussian",
    "burkert",
    "gaussian",
    "gnfw",
    "hardcutoffnfw",
    "harmonic",
    "harmonicoscillator",
    "henonheiles",
    "hernquist",
    "io",
    "isochrone",
    "jaffe",
    "kepler",
    "kuzmin",
    "kuzminkutuzov",
    "leesutotriaxialnfw",
    "lmj09logarithmic",
    "logarithmic",
    "longmuralibar",
    "miyamotonagai",
    "mn3exponential",
    "mn3sech2",
    "monarietal2016bar",
    "multipole_profile",
    "nfw",
    "null",
    "ops",
    "papers",
    "params",
    "plot",
    "plummer",
    "powerlawcutoff",
    "precision",
    "satoh",
    "scf",
    "solvers",
    "stoneostriker15",
    "triaxialgaussian",
    "triaxialhernquist",
    "triaxialnfw",
    "uniformacceleration",
    "zhao",
    # ABCs
    "AbstractMassModel",
    "AbstractDensity",
    "AbstractSingleDensity",
    "AbstractPotential",
    "AbstractSinglePotential",
    "AbstractCompositePotential",
    # density
    "DensityOf",
    "density_of",
    "TransformedDensity",
    # solvers
    "AbstractSolvedPotential",
    "PotentialProblem",
    "SolvedPotential",
    "solve",
    # symmetry
    "SpatialSymmetry",
    "TimeSymmetry",
    # composite
    "CompositePotential",
    # builtin
    "LongMuraliBarPotential",
    "MonariEtAl2016BarPotential",
    "KuzminPotential",
    "KuzminKutuzovPotential",
    "MiyamotoNagaiPotential",
    "MN3ExponentialPotential",
    "MN3Sech2Potential",
    "HarmonicOscillatorPotential",
    "HenonHeilesPotential",
    "SatohPotential",
    "LMJ09LogarithmicPotential",
    "LogarithmicPotential",
    "AbstractMultipolePotential",
    "AbstractMultipoleProfilePotential",
    "MultipoleInnerPotential",
    "MultipoleOuterPotential",
    "MultipolePotential",
    "MultipoleProfilePotential",
    "AxisymmetricGaussianPotential",
    "GaussianPotential",
    "GaussianDensity",
    "TriaxialGaussianPotential",
    "LeeSutoTriaxialNFWPotential",
    "NFWPotential",
    "NFWDensity",
    "TriaxialNFWPotential",
    "NullPotential",
    "UniformAccelerationPotential",
    "BurkertPotential",
    "BurkertDensity",
    "HernquistPotential",
    "HernquistDensity",
    "IsochronePotential",
    "IsochroneDensity",
    "JaffePotential",
    "JaffeDensity",
    "KeplerPotential",
    "PlummerPotential",
    "PlummerDensity",
    "PowerLawCutoffPotential",
    "PowerLawCutoffDensity",
    "StoneOstriker15Potential",
    "CoredTruncatedIsothermalDensity",
    "TriaxialHernquistPotential",
    "HardCutoffNFWPotential",
    "HardCutoffNFWDensity",
    "gNFWPotential",
    "gNFWDensity",
    "flattened_gnfw_halo",
    "ZhaoPotential",
    "ZhaoDensity",
    "SCFPotential",
    "SphericalBasisPotential",
    "CylindricalBasisPotential",
    "AbstractSphericalHarmonicExpansionPotential",
    "AbstractRadialBasisExpansionPotential",
    # Pre-composited
    "AbstractPreCompositedPotential",
    "BovyMWPotential2014",
    "LM10Potential",
    "MilkyWayPotential",
    "MilkyWayPotential2022",
    # xfm
    "AbstractTransformed",
    "AbstractTransformedPotential",
    "FlattenedInThePotential",
    "ScaledPotential",
    "TransformedPotential",
    "TriaxialInThePotential",
    "TranslatedPotential",
    # funcs
    "potential",
    "gradient",
    "laplacian",
    "density",
    "hessian",
    "acceleration",
    "tidal_tensor",
    "local_circular_velocity",
    "spherical_mass_enclosed",
    "potential_energy",
    "total_energy",
    "dpotential_dr",
    "d2potential_dr2",
]

from . import (
    axisymmetricgaussian,
    burkert,
    gaussian,
    gnfw,
    hardcutoffnfw,
    harmonic,
    harmonicoscillator,
    henonheiles,
    hernquist,
    io,
    isochrone,
    jaffe,
    kepler,
    kuzmin,
    kuzminkutuzov,
    leesutotriaxialnfw,
    lmj09logarithmic,
    logarithmic,
    longmuralibar,
    miyamotonagai,
    mn3exponential,
    mn3sech2,
    monarietal2016bar,
    multipole_profile,
    nfw,
    null,
    ops,
    papers,
    params,
    plot,
    plummer,
    powerlawcutoff,
    precision,
    satoh,
    scf,
    solvers,
    stoneostriker15,
    triaxialgaussian,
    triaxialhernquist,
    triaxialnfw,
    uniformacceleration,
    zhao,
)
from ._src.api import (
    acceleration,
    d2potential_dr2,
    density,
    dpotential_dr,
    gradient,
    hessian,
    laplacian,
    local_circular_velocity,
    potential,
    potential_energy,
    spherical_mass_enclosed,
    tidal_tensor,
    total_energy,
)
from ._src.base import AbstractDensity, AbstractPotential
from ._src.base_multi import (
    AbstractCompositePotential,
    AbstractPreCompositedPotential,
)
from ._src.base_single import AbstractSinglePotential
from ._src.builtin import (
    AbstractMultipolePotential,
    AbstractMultipoleProfilePotential,
    AbstractRadialBasisExpansionPotential,
    AbstractSphericalHarmonicExpansionPotential,
    AxisymmetricGaussianPotential,
    BovyMWPotential2014,
    BurkertDensity,
    BurkertPotential,
    CoredTruncatedIsothermalDensity,
    CylindricalBasisPotential,
    GaussianDensity,
    GaussianPotential,
    HardCutoffNFWDensity,
    HardCutoffNFWPotential,
    HarmonicOscillatorPotential,
    HenonHeilesPotential,
    HernquistDensity,
    HernquistPotential,
    IsochroneDensity,
    IsochronePotential,
    JaffeDensity,
    JaffePotential,
    KeplerPotential,
    KuzminKutuzovPotential,
    KuzminPotential,
    LeeSutoTriaxialNFWPotential,
    LM10Potential,
    LMJ09LogarithmicPotential,
    LogarithmicPotential,
    LongMuraliBarPotential,
    MilkyWayPotential,
    MilkyWayPotential2022,
    MiyamotoNagaiPotential,
    MN3ExponentialPotential,
    MN3Sech2Potential,
    MonariEtAl2016BarPotential,
    MultipoleInnerPotential,
    MultipoleOuterPotential,
    MultipolePotential,
    MultipoleProfilePotential,
    NFWDensity,
    NFWPotential,
    NullPotential,
    PlummerDensity,
    PlummerPotential,
    PowerLawCutoffDensity,
    PowerLawCutoffPotential,
    SatohPotential,
    SCFPotential,
    SphericalBasisPotential,
    StoneOstriker15Potential,
    TriaxialGaussianPotential,
    TriaxialHernquistPotential,
    TriaxialNFWPotential,
    UniformAccelerationPotential,
    ZhaoDensity,
    ZhaoPotential,
    flattened_gnfw_halo,
    gNFWDensity,
    gNFWPotential,
)
from ._src.composite import CompositePotential
from ._src.density import AbstractSingleDensity, DensityOf, density_of
from ._src.mass_model import AbstractMassModel
from ._src.solvers import (
    AbstractSolvedPotential,
    PotentialProblem,
    SolvedPotential,
    solve,
)
from ._src.symmetry import SpatialSymmetry, TimeSymmetry
from ._src.xfm import (
    AbstractTransformed,
    AbstractTransformedPotential,
    FlattenedInThePotential,
    ScaledPotential,
    TransformedDensity,
    TransformedPotential,
    TranslatedPotential,
    TriaxialInThePotential,
)
from .setup_package import load_interop_plugins

# Register functions by module import
# isort: split
from ._src import register_funcs
from ._src.solvers import register as _register_solvers

# Cleanup
del register_funcs, _register_solvers

# Interoperability with third-party libraries. Importing a registered module is
# what performs its `plum` dispatch registration; entry points let separately
# installed distributions extend `galax.potential` without it knowing they exist.
load_interop_plugins("galax.potential.interop")

del load_interop_plugins
