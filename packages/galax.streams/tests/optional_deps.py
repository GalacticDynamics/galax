"""Optional-dependency probes for the `galax.streams` tests.

Deliberately independent of `galax.interop.*`: probe the foreign libraries
directly so a missing optional distribution cannot break test collection.
"""

__all__ = ["OptDeps"]

from optional_dependencies import OptionalDependencyEnum
from optional_dependencies.utils import chain_checks, get_version, is_installed


class OptDeps(OptionalDependencyEnum):  # type: ignore[misc]
    """Libraries the `galax.streams` tests compare against."""

    GALA = chain_checks(get_version("gala"), is_installed("gala.dynamics"))
