"""Tiny EXP files, written by the tests themselves.

The basis is the Hernquist SCF basis (G = M = a = 1), tabulated in EXP's
``SLGridSph`` cache layout: with ``ef = sqrt(ev) phi_nl / Phi_0`` the
cache's basis at the knots is ``galax.potential.scf.phi_nl``, up to the loader's
linear interpolation of the model's potential (about 1e-5), so a loaded
expansion can be checked against `galax.potential.SCFPotential`.
"""

import pathlib

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import h5py
import numpy as np
import pytest

import quaxed.numpy as jnp

import galax.interop.expcode as gxe
import galax.potential as gp
from galax.potential.scf import phi_nl


class Run(NamedTuple):
    cache: pathlib.Path
    model: pathlib.Path
    coefs: pathlib.Path
    values: np.ndarray  # (nt, (lmax+1)(lmax+2)/2, nmax), complex
    knots: np.ndarray  # the cache's radii

    def load(self, **kw: Any) -> gp.AbstractPotential:
        return gxe.load_spherical(
            cache=self.cache, model=self.model, coefs=self.coefs, **kw
        )


def write_model(path: pathlib.Path) -> None:
    """Write a Hernquist model file in EXP's ``SphericalModelTable`` format."""
    r = np.geomspace(1e-4, 1e4, 2000)
    rows = np.stack(
        [r, 1 / (2 * np.pi * r * (1 + r) ** 3), r**2 / (1 + r) ** 2, -1 / (1 + r)], -1
    )
    with path.open("w") as f:
        f.write("! Hernquist, G = M = a = 1\n# r rho M Phi\n")
        f.write(f"{len(r)}\n")
        np.savetxt(f, rows)


def write_cache(
    path: pathlib.Path,
    *,
    lmax: int,
    nmax: int,
    cmap: int = 1,
    attrs: dict[str, Any] | None = None,
) -> np.ndarray:
    """Write an `SLGridSph` cache whose basis is the Hernquist SCF basis.

    Returns the knot radii, placed as EXP places them for `cmap`.
    """
    numr, rmin, rmax = 400, 1e-3, 1e3
    # EXP reads rmapping under its old name, scale, first (`ReadH5Cache`).
    a = (attrs or {}).get("scale") or (attrs or {}).get("rmapping") or 1.0
    if cmap == 1:
        xi = np.linspace((rmin - a) / (rmin + a), (rmax - a) / (rmax + a), numr)
        r = a * (1 + xi) / (1 - xi)
    elif cmap == 2:
        r = np.geomspace(rmin, rmax, numr)
    else:
        r = np.linspace(rmin, rmax, numr)
    phi = np.asarray(phi_nl(nmax - 1, lmax, jnp.asarray(r)))  # (n, l, r)
    header = {
        "geometry": "sphere",
        "forceID": "SLGridSph",
        "Version": "1.0",
        "model": "model.txt",
        "lmax": lmax,
        "nmax": nmax,
        "numr": numr,
        "cmap": cmap,
        "rmin": rmin,
        "rmax": rmax,
        "rmapping": 1.0,
        "diverge": 0,
        "dfac": 1.0,
    } | (attrs or {})
    with h5py.File(path, "w") as f:
        for k, v in header.items():
            if v is not None:
                f.attrs[k] = v
        for l in range(lmax + 1):
            g = f.create_group(f"Harmonic/{l}")
            ev = np.arange(1.0, nmax + 1)[:, None]  # the shape EXP writes
            g["ev"] = ev
            g["ef"] = phi[:, l, :] * -(1 + r) * np.sqrt(ev)  # sqrt(ev) phi_nl / Phi_0
    return r


def write_coefs(
    path: pathlib.Path,
    values: np.ndarray,
    times: Sequence[float],
    *,
    lmax: int,
    centers: np.ndarray | None = None,
    rotations: np.ndarray | None = None,
    units: Sequence[tuple[str, str, float]] | None = None,
    scale: float = 1.0,
    version: bool = True,
    config: str = "",
) -> None:
    """Write an HDF5 coefficient file in EXP's current spherical layout."""
    with h5py.File(path, "w") as f:
        f.attrs.update(
            name="halo",
            lmax=lmax,
            nmax=values.shape[-1],
            scale=scale,
            config=config,
            geometry="sphere",
            forceID="SphereSL",  # the N-body code's; pyEXP writes ""
        )
        if version:
            f.attrs["CoefficientOutputVersion"] = "1.0"
        f["count"] = len(times)
        if units is not None:
            f["Units"] = np.array(
                units, dtype=[("name", "S16"), ("unit", "S16"), ("value", "<f4")]
            )
        for i, t in enumerate(times):
            g = f.create_group(f"snapshots/{i:08d}")
            g.attrs["Time"] = t
            g.attrs["Center"] = np.zeros((3, 1)) if centers is None else centers[i]
            g.attrs["Rotation"] = np.eye(3) if rotations is None else rotations[i]
            g["coefficients"] = values[i]


def _random_coefs(lmax: int, nmax: int, nt: int, seed: int = 0) -> np.ndarray:
    """Random complex coefficients, real for ``m = 0`` as EXP stores them."""
    rng = np.random.default_rng(seed)
    shape = (nt, (lmax + 1) * (lmax + 2) // 2, nmax)
    values = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    _, ms = np.tril_indices(lmax + 1)
    values[:, ms == 0] = values[:, ms == 0].real
    return values


@pytest.fixture
def random_coefs() -> Callable[..., np.ndarray]:
    """`_random_coefs`, for tests that build their own coefficients."""
    return _random_coefs


@pytest.fixture
def make_run(tmp_path: pathlib.Path) -> Callable[..., Run]:
    """Write a model, a cache and coefficients into ``tmp_path``."""

    def make(
        *,
        lmax: int = 2,
        nmax: int = 3,
        times: Sequence[float] = (0.0,),
        values: np.ndarray | None = None,
        cache_attrs: dict[str, Any] | None = None,
        cmap: int = 1,
        **coef_kw: Any,
    ) -> Run:
        cache, model, coefs = (
            tmp_path / n for n in ("cache.h5", "model.txt", "coefs.h5")
        )
        values = _random_coefs(lmax, nmax, len(times)) if values is None else values
        write_model(model)
        knots = write_cache(cache, lmax=lmax, nmax=nmax, cmap=cmap, attrs=cache_attrs)
        write_coefs(coefs, values, times, lmax=lmax, **coef_kw)
        return Run(cache, model, coefs, values, knots)

    return make
