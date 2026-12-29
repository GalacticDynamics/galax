"""Tests of what a simulation returns."""

import jax.numpy as jnp
import pytest

import galax.integrate as gi


def test_result_item_access() -> None:
    """A group is looked up by name, and a wrong name lists the right ones."""
    path = jnp.zeros((1, 3))
    out = gi.Result({"gcs": path}, hosts=None, info=None)
    assert out["gcs"] is path
    with pytest.raises(KeyError, match="gcs"):
        out["gc"]
