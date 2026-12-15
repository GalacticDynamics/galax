"""Tests for the `Powers` note on a kernel's return annotation."""

import sys
import textwrap

from jaxtyping import install_import_hook
from typing import Annotated

import jax
import pytest

import quaxed.numpy as jnp

import galax.potential as gp
import galax.potential.custom_types as gt


def test_dtype_bound():
    """The bound leaves two decades under the normal range of the dtype."""
    assert gp.dtype_bound(jnp.float32) == 35
    assert gp.dtype_bound(jnp.float64) == 305


def test_powers_of_reads_jitted_annotation():
    """`powers_of` finds the note through `jax.jit`."""

    @jax.jit
    def f(p, r) -> Annotated[gt.FloatSz0, gp.Powers(length=3)]:
        return r

    assert gp.powers_of(f) == gp.Powers(length=3)


def test_powers_of_none_without_note():
    """A function without a note gives `None`, annotated or not."""
    assert gp.powers_of(jax.jit(lambda _, r: r)) is None

    def g(p, r) -> gt.FloatSz0:
        return r

    assert gp.powers_of(g) is None


def test_annotation_passes_beartype_hook(tmp_path, monkeypatch):
    """A noted kernel runs under the beartype import hook and keeps its note."""
    pytest.importorskip("beartype")

    (tmp_path / "noted_kernel.py").write_text(
        textwrap.dedent(
            """
            from typing import Annotated
            import jax
            import jax.numpy as jnp
            from jaxtyping import Array, Float, Real
            import galax.potential as gp

            @jax.jit
            def potential(
                p: dict, r: Real[Array, ""], /
            ) -> Annotated[Float[Array, ""], gp.Powers(length=2)]:
                return -p["G"] * p["m"] / jnp.sqrt(r**2 + p["r_s"] ** 2)
            """
        )
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    with install_import_hook("noted_kernel", "beartype.beartype"):
        import noted_kernel

    try:
        assert gp.powers_of(noted_kernel.potential) == gp.Powers(length=2)
        p = {"G": 1.0, "m": 1.0, "r_s": 1.0}
        assert jnp.allclose(noted_kernel.potential(p, jnp.asarray(0.0)), -1.0)
    finally:
        sys.modules.pop("noted_kernel", None)
