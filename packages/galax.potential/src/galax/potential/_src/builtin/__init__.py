"""Built-in Potential classes.

This module is private API.
See the public API in `galax.potential`.

"""

# The `# type: ignore`s: the star imports also carry each module's function set,
# and `mass_enclosed` is a `jax.jit` function in some and a kernel-factory
# result in others. Nothing reads these names from here (see `galax.potential.<name>`).
from .burkert import *
from .example import *
from .flattened_gnfw import flattened_gnfw_halo as flattened_gnfw_halo
from .gaussian import *
from .hernquist import *  # type: ignore[assignment]
from .isochrone import *  # type: ignore[assignment]
from .jaffe import *  # type: ignore[assignment]
from .kepler import *  # type: ignore[assignment]
from .kuzmin import *
from .kuzminkutuzov import *
from .logarithmic import *
from .longmurali import *
from .milkyway import *
from .miyamotonagai import *
from .mn3 import *
from .monari2016 import *

# Not `import *`: `multipole.__all__` also carries the function set and
# `scaled_radius_and_direction`, which are not potentials. The functions stay
# reachable through the public `galax.potential.multipole`, and
# `scaled_radius_and_direction` through `galax.potential._src.builtin.multipole`.
from .multipole import (
    AbstractMultipolePotential as AbstractMultipolePotential,
    MultipolePotential as MultipolePotential,
)

# Not `import *`: `multipole_profile.__all__` also carries the projection,
# Poisson, build and evaluation functions, which are not potentials. They stay
# reachable through the public `galax.potential.multipole_profile`.
from .multipole_profile import (
    AbstractMultipoleProfilePotential as AbstractMultipoleProfilePotential,
    MultipoleProfilePotential as MultipoleProfilePotential,
)
from .multipoleinner import MultipoleInnerPotential as MultipoleInnerPotential
from .multipoleouter import MultipoleOuterPotential as MultipoleOuterPotential
from .nfw import *
from .null import *
from .plummer import *
from .powerlawcutoff import *
from .satoh import *

# Not `import *`: `scf.__all__` also carries the basis functions and the
# coefficient fitter, which are not potentials. They stay reachable through
# the public `galax.potential.scf`.
from .scf import SCFPotential as SCFPotential
from .sph_expansion import (
    AbstractRadialBasisExpansionPotential as AbstractRadialBasisExpansionPotential,
    AbstractSphericalHarmonicExpansionPotential as AbstractSphericalHarmonicExpansionPotential,  # noqa: E501
)
from .stoneostriker15 import *
from .tabulated_basis import *
from .zhao import *
