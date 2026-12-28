"""Fixtures for the potential tests."""

import ctypes
import sys

from collections.abc import Callable, Iterator

import jax
import mpmath as mp
import pytest


@pytest.fixture(autouse=True)
def _mp_precision(request: pytest.FixtureRequest) -> Iterator[None]:
    """Run each test at the mpmath precision of its module, then restore it.

    A test module sets ``MP_DPS`` (default 30). ``mp.mp.dps`` is global, so a
    test that set it for good would change the references that another module
    builds later in the same process.
    """
    with mp.workdps(getattr(request.module, "MP_DPS", 30)):
        yield


@pytest.fixture(scope="session")
def drop_compiled_programs() -> Callable[[], None]:
    """Return a function that drops the jit caches and trims freed memory.

    A worker otherwise keeps every executable it compiled and glibc keeps the
    freed pages, which let two workers use over 14 GB of a CI runner's 16 GB.
    """

    def drop() -> None:
        jax.clear_caches()
        if sys.platform == "linux":  # malloc_trim is glibc only; musl lacks it
            getattr(ctypes.CDLL(None), "malloc_trim", lambda _: 0)(0)

    return drop


@pytest.fixture(autouse=True, scope="module")
def _drop_after_module(drop_compiled_programs: Callable[[], None]) -> Iterator[None]:
    """Drop the compiled programs after each module."""
    yield
    drop_compiled_programs()
