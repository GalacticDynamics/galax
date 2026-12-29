"""What a simulation returns."""

__all__ = ["Result"]

from typing import Any

import equinox as eqx


class Result(eqx.Module):
    """What a simulation returns.

    Parameters
    ----------
    groups
        The solution of each group, by name. `result[name]` looks one up.
    hosts
        The table of the massive groups' paths, which a later simulation can
        read, or None when there are no massive groups.
    info
        How the simulation went.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import galax.integrate as gi

    >>> result = gi.Result({"lmc": jnp.ones((1, 3))}, hosts=None, info=None)
    >>> result["lmc"]
    Array([[1., 1., 1.]], dtype=float64)

    """

    groups: dict[str, Any]
    hosts: Any
    info: Any

    def __getitem__(self, name: str) -> Any:
        """Return the solution of the group called `name`."""
        if name not in self.groups:
            msg = f"no group {name!r}; the groups are {sorted(self.groups)}"
            raise KeyError(msg)
        return self.groups[name]
