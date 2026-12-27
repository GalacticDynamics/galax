"""Tiny EXP files, written by the tests themselves.

The spherical basis is the Hernquist SCF basis (G = M = a = 1), tabulated in EXP's
``SLGridSph`` cache layout: with ``ef = sqrt(ev) phi_nl / Phi_0`` the
cache's basis at the knots is ``galax.potential.scf.phi_nl``, up to the loader's
linear interpolation of the model's potential (about 1e-5), so a loaded
expansion can be checked against `galax.potential.SCFPotential`.

The cylindrical basis is a set of closed-form harmonics (`disk_table`) on the
grid of EXP's ``EmpCylSL`` cache, so a loaded expansion can be checked against
their sum.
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
    header: dict[str, Any],
    centers: np.ndarray | None = None,
    rotations: np.ndarray | None = None,
    units: Sequence[tuple[str, str, float]] | None = None,
    version: bool = True,
    config: str = "",
) -> None:
    """Write an HDF5 coefficient file in EXP's current layout.

    ``header`` holds the root attributes that depend on the geometry.
    """
    with h5py.File(path, "w") as f:
        f.attrs.update(nmax=values.shape[-1], config=config, **header)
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
        scale: float = 1.0,
        **coef_kw: Any,
    ) -> Run:
        cache, model, coefs = (
            tmp_path / n for n in ("cache.h5", "model.txt", "coefs.h5")
        )
        values = _random_coefs(lmax, nmax, len(times)) if values is None else values
        write_model(model)
        knots = write_cache(cache, lmax=lmax, nmax=nmax, cmap=cmap, attrs=cache_attrs)
        header = {
            "name": "halo",
            "lmax": lmax,
            "scale": scale,
            "geometry": "sphere",
            "forceID": "SphereSL",  # the N-body code's; pyEXP writes ""
        }
        write_coefs(coefs, values, times, header=header, **coef_kw)
        return Run(cache, model, coefs, values, knots)

    return make


# ---------------------------------------------------------------------------
# Cylindrical


class DiskRun(NamedTuple):
    cache: pathlib.Path
    coefs: pathlib.Path
    values: np.ndarray  # (nt, mmax+1, nmax), complex
    R: np.ndarray  # the cache's grid
    z: np.ndarray
    same_tables: bool

    def load(self, **kw: Any) -> gp.AbstractPotential:
        return gxe.load_cylindrical(cache=self.cache, coefs=self.coefs, **kw)

    def direct_sum(self, values: np.ndarray, *, g: float = 1.0) -> Callable[..., Any]:
        """EXP's sum over the closed-form tables, as a function of position."""

        def phi(x: Any) -> Any:
            R, az = jnp.hypot(x[0], x[1]), jnp.arctan2(x[1], x[0])
            total = 0.0
            for (m, n), c in np.ndenumerate(values):
                cos = disk_table(R, x[2], m, n)
                sin = disk_table(R, x[2], m, n, sine=not self.same_tables)
                total += c.real * cos * jnp.cos(m * az) + c.imag * sin * jnp.sin(m * az)
            return g * total

        return phi


def disk_table(R: Any, z: Any, m: int, n: int, *, sine: bool = False) -> Any:
    """Order-``m`` harmonic of a Miyamoto-Nagai-like disk, ``O(R^m)`` on the axis.

    The odd ``n`` are odd in ``z``, like the last functions of EXP's basis. The
    sine tables differ from the cosine ones, as EXP's do for an elliptical model disk.
    """
    a = 1.0 + 0.5 * n + 0.25 * sine
    h = a + jnp.sqrt(z**2 + 0.3**2)
    table = -(R**m) / (R**2 + h**2) ** (m + 0.5)
    return table * z / h if n % 2 else table


def write_disk_cache(
    path: pathlib.Path,
    *,
    mmax: int,
    nmax: int,
    cmapr: int = 1,
    cmapz: int = 1,
    same_tables: bool = False,
    attrs: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Write an `EmpCylSL` cache holding `disk_table`; return its grid.

    The force and density tables are left out: the loader must not need them.
    """
    numx, numy, rmax, a, h = 112, 96, 40.0, 1.5, 0.3
    top = rmax / np.sqrt(2) * a
    if cmapr > 0:
        xi = np.linspace(*((r - a) / (r + a) for r in (1e-3 * a, top)), numx + 1)
        R = a * (1 + xi) / (1 - xi)
    else:
        R = np.linspace(1e-3 * a, top, numx + 1)
    if cmapz == 1:
        z = h * np.sinh(np.linspace(-1, 1, numy + 1) * np.arcsinh(top / h))
    elif cmapz == 2:
        y = np.linspace(-1, 1, numy + 1) * top / np.hypot(top, h)
        z = h * y / np.sqrt(1 - y**2)
    else:
        z = np.linspace(-top, top, numy + 1)
    header = {
        "geometry": "cylinder",
        "forceID": "Cylinder",
        "Version": "1.1",
        "mmax": mmax,
        "nmax": nmax,
        "numx": numx,
        "numy": numy,
        "cmapr": cmapr,
        "cmapz": cmapz,
        "rmin": 1e-3,
        "rmax": rmax,
        "ascl": a,
        "hscl": h,
    } | (attrs or {})
    with h5py.File(path, "w") as f:
        f.attrs.update({k: v for k, v in header.items() if v is not None})
        for group, c, m0 in (("Cosine", "C", 0), ("Sine", "S", 1)):
            for m in range(m0, mmax + 1):
                for n in range(nmax):
                    sine = c == "S" and not same_tables
                    table = disk_table(R[:, None], z[None, :], m, n, sine=sine)
                    table = np.array(table)
                    if m > 0:  # as EXP does, though its neighbours are not 0
                        table[0, numy // 2] = 0
                    f[f"{group}/{m}/{n}/pot{c}"] = table
    return R, z


@pytest.fixture
def make_disk(tmp_path: pathlib.Path) -> Callable[..., DiskRun]:
    """Write a cylindrical cache and coefficients into ``tmp_path``."""

    def make(
        *,
        mmax: int = 2,
        nmax: int = 2,
        times: Sequence[float] = (0.0,),
        values: np.ndarray | None = None,
        same_tables: bool = False,
        cache_kw: dict[str, Any] | None = None,
        **coef_kw: Any,
    ) -> DiskRun:
        cache, coefs = tmp_path / "disk_cache.h5", tmp_path / "disk_coefs.h5"
        if values is None:
            rng = np.random.default_rng(0)
            shape = (len(times), mmax + 1, nmax)
            values = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        R, z = write_disk_cache(
            cache, mmax=mmax, nmax=nmax, same_tables=same_tables, **(cache_kw or {})
        )
        header = {
            "name": "disk",
            "mmax": mmax,
            "geometry": "cylinder",
            "forceID": "Cylinder",  # the N-body code's; pyEXP writes ""
        }
        write_coefs(coefs, values, times, header=header, **coef_kw)
        return DiskRun(cache, coefs, values, R, z, same_tables)

    return make
