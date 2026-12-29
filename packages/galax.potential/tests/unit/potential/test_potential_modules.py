"""Conformance tests for the public per-potential modules.

Each module ``galax.potential.<name>`` must follow the contract in
``docs/reference/potential/kernel-contract.md``: bare arrays in the potential's unit
system, ``p = pot.params(t)``, single-point kernels. To add
a module, append one instance to `INSTANCES`.
"""

import ast
import dataclasses
import functools as ft
import importlib
import inspect
import itertools
import textwrap

from collections.abc import Callable
from types import MappingProxyType, ModuleType

import jax
import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
from galax.potential._src.powers import G_RANGE, axis_stretch, dimension_kind

G = "galactic"
M = u.Q(1e12, "Msun")
RS = u.Q(5, "kpc")

# At least one instance per module. Constructor arguments follow
# `test_symmetry.BUILTINS`. Length parameters avoid 1 kpc, where an exponent
# error (b**2 -> b**2.002) would not show.
INSTANCES: list[gp.AbstractSinglePotential] = [
    gp.PlummerPotential(m_tot=M, r_s=RS, units=G),
    gp.ZhaoPotential(m=M, r_s=RS, alpha=0.5, beta=4.0, gamma=1.0, units=G),
    # Cored: its origin hessian is the finite `laplacian(p, 0) / 3`.
    gp.ZhaoPotential(m=M, r_s=RS, alpha=0.5, beta=4.0, gamma=0.0, units=G),
    gp.BurkertPotential(m=M, r_s=RS, units=G),
    gp.GaussianPotential(m_tot=M, r_s=RS, units=G),
    gp.HardCutoffNFWPotential(m=M, r_s=RS, r_t=u.Q(20, "kpc"), units=G),
    gp.HernquistPotential(m_tot=M, r_s=RS, units=G),
    gp.IsochronePotential(m_tot=M, r_s=RS, units=G),
    gp.JaffePotential(m_tot=M, r_s=RS, units=G),
    gp.KeplerPotential(m_tot=M, units=G),
    gp.NFWPotential(m=M, r_s=RS, units=G),
    gp.PowerLawCutoffPotential(m_tot=M, alpha=1.5, r_c=RS, units=G),
    gp.StoneOstriker15Potential(m_tot=M, r_c=u.Q(0.8, "kpc"), r_h=RS, units=G),
    gp.gNFWPotential(m=M, r_s=RS, gamma=0.5, units=G),
    # gamma > 1: the gradient's jvp at the origin must still be 0.
    gp.gNFWPotential(m=M, r_s=RS, gamma=1.5, units=G),
    gp.KuzminPotential(m_tot=M, r_s=RS, units=G),
    gp.KuzminKutuzovPotential(m_tot=M, a=RS, c=u.Q(1, "kpc"), units=G),
    gp.LongMuraliBarPotential(
        m_tot=M,
        a=RS,
        b=u.Q(1.2, "kpc"),
        c=u.Q(0.7, "kpc"),  # b != c, so that a swap of the two shows
        alpha=u.Q(0.3, "rad"),
        units=G,
    ),
    gp.MiyamotoNagaiPotential(m_tot=M, a=RS, b=u.Q(1.3, "kpc"), units=G),
    gp.MonariEtAl2016BarPotential(
        alpha=u.Q(0.01, ""),
        R0=u.Q(8.0, "kpc"),
        v0=u.Q(220.0, "km/s"),
        phi_b=u.Q(25, "deg"),
        Omega=u.Q(52.2, "km/(s kpc)"),
        units=G,
    ),
    gp.SatohPotential(m_tot=M, a=RS, b=u.Q(1.3, "kpc"), units=G),
    gp.LeeSutoTriaxialNFWPotential(m=M, r_s=RS, a1=1.0, a2=0.8, a3=0.6, units=G),
    # q1 != q2, so that a swap of the two shows.
    gp.AxisymmetricGaussianPotential(m_tot=M, r_s=RS, q2=0.7, units=G),
    gp.TriaxialGaussianPotential(m_tot=M, r_s=RS, q1=0.9, q2=0.6, units=G),
    # A non-default order, so that every generic test also runs at it.
    gp.TriaxialGaussianPotential(
        m_tot=M, r_s=RS, q1=0.9, q2=0.6, integration_order=12, units=G
    ),
    gp.TriaxialNFWPotential(m=M, r_s=RS, q1=0.9, q2=0.6, units=G),
    # A vector `omega` makes the potential anisotropic, a scalar one isotropic.
    gp.HarmonicOscillatorPotential(omega=u.Q([1.0, 2.0, 3.0], "1/Myr"), units=G),
    gp.HarmonicOscillatorPotential(omega=u.Q(2.0, "1/Myr"), units=G),
    gp.HenonHeilesPotential(
        coeff=u.Q(0.7, "1/kpc"), timescale=u.Q(1.5, "Myr"), units=G
    ),
    gp.NullPotential(units=G),
    gp.UniformAccelerationPotential(a=u.Q([1e-3, -2e-3, 5e-4], "kpc/Myr2"), units=G),
    gp.LogarithmicPotential(v_c=u.Q(220.0, "km/s"), r_s=RS, units=G),
    gp.LMJ09LogarithmicPotential(
        v_c=u.Q(220.0, "km/s"),
        r_s=RS,
        q1=0.9,
        q2=0.8,
        q3=0.6,
        phi=u.Q(0.3, "rad"),
        units=G,
    ),
    gp.TriaxialHernquistPotential(m_tot=M, r_s=RS, q1=0.9, q2=0.7, units=G),
    # The two fit tables of the density, and both vertical profiles.
    gp.MN3ExponentialPotential(m_tot=M, h_R=RS, h_z=u.Q(0.4, "kpc"), units=G),
    gp.MN3Sech2Potential(m_tot=M, h_R=RS, h_z=u.Q(0.4, "kpc"), units=G),
    gp.MN3ExponentialPotential(
        m_tot=M, h_R=RS, h_z=u.Q(0.4, "kpc"), positive_density=True, units=G
    ),
    gp.MN3Sech2Potential(
        m_tot=M, h_R=RS, h_z=u.Q(0.4, "kpc"), positive_density=True, units=G
    ),
]

# Modules whose `density` a helper builds by autodiff: the class keeps the
# base-class default, which is the same computation.
HELPER_DENSITY: set[str] = {"triaxialhernquist"}
# Modules whose `mass_enclosed` is not the integral of `4 pi r^2 density`.
# Kepler: point mass, so the density is a delta.
NO_MASS_QUADRATURE: set[str] = {"kepler"}
# Modules whose kernels take a trailing time argument.
TIME_EXPLICIT: set[str] = {"monarietal2016bar"}
# A time at which Omega * t != 0 for the rotating bar.
T = 37.0
# Modules in `galax.potential.__all__` that are not a per-potential module.
NOT_PER_POTENTIAL = {
    "harmonic",
    "io",
    "multipole_profile",
    "ops",
    "papers",
    "params",
    "solvers",
    "plot",
    "precision",
    "scf",
}

RADIAL = (
    "potential",
    "density",
    "laplacian",
    "mass_enclosed",
    "dpotential_dr",
    "d2potential_dr2",
)
VECTOR = ("gradient", "hessian")
FULL = ("potential", "density", "laplacian", "gradient", "hessian")

XYZ = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [0.3, 0.2, 0.1]])


def module_name(pot: gp.AbstractSinglePotential) -> str:
    """Lowercased class name without ``Potential``."""
    return type(pot).__name__.removesuffix("Potential").lower()


def module_for(pot: gp.AbstractSinglePotential) -> ModuleType:
    """Return the public module ``galax.potential.<name>`` of ``pot``."""
    return importlib.import_module(f"galax.potential.{module_name(pot)}")


def is_radial(pot: gp.AbstractSinglePotential, name: str) -> bool:
    return pot.spatial_symmetry == gp.SpatialSymmetry.SPHERICAL and name in RADIAL


def scale_key(p: dict) -> str:
    """Name of the parameter that scales the potential: a mass, ``v_c``, or ``G``.

    ``NullPotential`` has no such parameter, so ``G`` stands in for it.
    """
    return next((k for k in ("m_tot", "m", "v_c") if k in p), "G")


def extra(pot: gp.AbstractSinglePotential, t: float = T) -> tuple[float, ...]:
    """Return the trailing ``t`` argument of a time-explicit module."""
    return (t,) if module_name(pot) in TIME_EXPLICIT else ()


def static_kwargs(pot, fn):
    """Return the static keyword parameters of ``fn``, set to the values of ``pot``."""
    params = inspect.signature(fn).parameters.values()
    return {q.name: getattr(pot, q.name) for q in params if q.kind is q.KEYWORD_ONLY}


def point_fn(pot, name):
    """``module.<name>`` as a function of one point ``xyz`` of shape ``(3,)``."""
    fn, p, ex = getattr(module_for(pot), name), pot.params(T), extra(pot)
    kw = static_kwargs(pot, fn)
    if is_radial(pot, name):
        return lambda x: fn(p, jnp.linalg.norm(x), *ex, **kw)
    return lambda x: fn(p, x, *ex, **kw)


def ids(pots):
    """Return module names, a count appended to the second and later of one."""
    names = [module_name(pot) for pot in pots]
    return [f"{n}{names[:i].count(n) or ''}" for i, n in enumerate(names)]


@pytest.fixture(params=INSTANCES, ids=ids(INSTANCES))
def pot(request):
    return request.param


# ---------------------------------------------------------------------------


def test_module_exists_and_exports_contract(pot):
    module = module_for(pot)
    assert getattr(module, type(pot).__name__) is type(pot)

    spherical = pot.spatial_symmetry == gp.SpatialSymmetry.SPHERICAL
    radial = RADIAL if spherical else ()
    names = (*radial, *VECTOR) if spherical else FULL
    assert set(names) <= set(module.__all__)

    timed = module_name(pot) in TIME_EXPLICIT
    for name in names:
        point = "r" if is_radial(pot, name) else "xyz"
        want = ("p", point, *(("t",) if timed else ()))
        params = inspect.signature(getattr(module, name)).parameters.values()
        # Keyword-only parameters are the static ones, after the positional.
        positional = [x for x in params if x.kind is not x.KEYWORD_ONLY]
        assert tuple(x.name for x in positional) == want, name
        assert all(
            x.kind in (x.POSITIONAL_ONLY, x.POSITIONAL_OR_KEYWORD) for x in positional
        ), name
        # Each one is a field of the class, with the value the class passes.
        kwonly = {x.name for x in params} - {x.name for x in positional}
        assert all(hasattr(pot, n) for n in kwonly), name


# Modules whose `gradient` and `hessian` are annotated as one point, `xyz` of shape
# (3,), with no batch axis. The kuzmin and leesutotriaxialnfw functions still carry
# the generic batch annotation and are not covered here.
ONE_POINT_MODULES = (
    "harmonicoscillator",
    "henonheiles",
    "null",
    "logarithmic",
    "lmj09logarithmic",
    "triaxialhernquist",
    "gnfw",
    "mn3exponential",
    "mn3sech2",
    "uniformacceleration",
)


@pytest.mark.parametrize("function", ["gradient", "hessian"])
@pytest.mark.parametrize("name", ONE_POINT_MODULES)
def test_signatures_take_one_point(name, function):
    """The annotation of ``xyz`` is one point ``(3,)``: no batch axis in it."""
    fn = getattr(importlib.import_module(f"galax.potential.{name}"), function)
    annotation = str(inspect.signature(fn).parameters["xyz"].annotation)
    assert "3" in annotation
    assert "batch" not in annotation


def test_instances_cover_per_potential_modules():
    """Every per-potential module in `galax.potential.__all__` has an instance."""
    public = {
        n
        for n in gp.__all__
        if isinstance(getattr(gp, n), ModuleType) and n not in NOT_PER_POTENTIAL
    }
    assert public == {module_name(pot) for pot in INSTANCES}


@pytest.mark.parametrize("shape", [(3,), (2, 3, 3), (0, 3)], ids=str)
@pytest.mark.parametrize("name", FULL)
def test_class_matches_vmap(pot, name, shape):
    xyz = jnp.resize(XYZ, shape) if 0 not in shape else jnp.zeros(shape)
    got = getattr(pot, name)(xyz, T)
    batch = xyz.shape[:-1]
    flat = xyz.reshape(-1, 3)
    want = jax.vmap(point_fn(pot, name))(flat)
    want = want.reshape(*batch, *want.shape[1:])
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=1e-10)


def test_autodiff_reference(pot):
    module, p, ex = module_for(pot), pot.params(T), extra(pot)
    spherical = pot.spatial_symmetry == gp.SpatialSymmetry.SPHERICAL
    phi = point_fn(pot, "potential")  # a function of xyz, through the norm

    for xyz in XYZ:
        np.testing.assert_allclose(
            point_fn(pot, "gradient")(xyz), jax.grad(phi)(xyz), rtol=1e-8
        )
        hess = jax.hessian(phi)(xyz)
        np.testing.assert_allclose(point_fn(pot, "hessian")(xyz), hess, rtol=1e-8)
        # Where the laplacian is exactly 0 (a thin disk, a point mass, outside a
        # bar) the hessian trace is round-off, a few 1e-16 of the largest entry.
        np.testing.assert_allclose(
            point_fn(pot, "laplacian")(xyz),
            jnp.trace(hess),
            rtol=1e-8,
            atol=1e-12 * np.abs(hess).max(),
        )

        point = jnp.linalg.norm(xyz) if spherical else xyz
        kw = static_kwargs(pot, module.potential)
        jit = ft.partial(jax.jit, static_argnames=tuple(kw))
        g = jit(jax.grad(module.potential, 1))(p, point, *ex, **kw)
        h = jit(jax.hessian(module.potential, 1))(p, point, *ex, **kw)
        assert jnp.all(jnp.isfinite(g))
        assert jnp.all(jnp.isfinite(h))

    if not spherical:
        return

    radii = jnp.linalg.norm(XYZ, axis=-1)
    nodes, weights = np.polynomial.legendre.leggauss(64)
    if module_name(pot) not in NO_MASS_QUADRATURE:
        for r in radii:
            # s = r u^2: a density like r^-1.5 gives an integrand s^0.5, which
            # Gauss-Legendre in s converges slowly on; in u it is analytic.
            u_ = (nodes + 1) / 2
            s = r * u_**2
            integral = jnp.sum(
                weights * 4 * jnp.pi * s**2 * module.density(p, s) * r * u_
            )
            np.testing.assert_allclose(module.mass_enclosed(p, r), integral, rtol=1e-8)

    # r = 30 kpc is outside the cutoff radius of 20 kpc. Not in the quadrature
    # above: the density jump at r_t breaks Gauss-Legendre convergence.
    if module_name(pot) == "hardcutoffnfw":
        radii = jnp.concat([radii, jnp.array([30.0])])
    for r in radii:
        np.testing.assert_allclose(
            module.dpotential_dr(p, r),
            p["G"] * module.mass_enclosed(p, r) / r**2,
            rtol=1e-10,
        )


# Off-centre radii (kpc), >= 0.1 r_s and away from HardCutoffNFW's r_t = 20.
RADII = (0.5, 1.7, 3.0, 7.0, 30.0)


def test_d2potential_dr2_poisson_identity(pot):
    """``Phi'' = 4 pi G rho - 2 Phi'/r`` (Poisson in radial form), and ``(Phi')'``."""
    if pot.spatial_symmetry != gp.SpatialSymmetry.SPHERICAL:
        pytest.skip("radial kernels only")
    module, p = module_for(pot), pot.params(0.0)
    d1, d2 = module.dpotential_dr, module.d2potential_dr2
    for r in map(jnp.asarray, RADII):
        poisson = 4 * jnp.pi * p["G"] * module.density(p, r) - 2 * d1(p, r) / r
        # Measured error <= 2.5e-14 on every spherical module; 1e-9 leaves
        # a margin of 4e4.
        np.testing.assert_allclose(d2(p, r), poisson, rtol=1e-9, err_msg=f"r={r}")
        # Central difference: truncation and roundoff, <= 1.2e-9 measured.
        h = 1e-5 * r
        fd = (d1(p, r + h) - d1(p, r - h)) / (2 * h)
        np.testing.assert_allclose(d2(p, r), fd, rtol=1e-6, err_msg=f"r={r}")


def test_origin(pot):
    """Spherical origin rule: gradient 0, hessian `laplacian(p, 0) / 3 * I`."""
    if pot.spatial_symmetry != gp.SpatialSymmetry.SPHERICAL:
        pytest.skip("origin handling is a spherical-kernel contract")
    module, p, x0 = module_for(pot), pot.params(0.0), jnp.zeros(3)
    key = scale_key(p)

    def at_origin(fn):
        """``fn(p, 0)`` as a function of the mass parameter."""
        return lambda m: fn({**p, key: m}, x0)

    assert np.array_equal(module.gradient(p, x0), np.zeros(3))
    # The outer `where` discards the tangent; the inner one keeps NaN out of
    # reverse mode and the parameter derivative.
    assert np.array_equal(jax.jacfwd(module.gradient, 1)(p, x0), np.zeros((3, 3)))
    assert np.all(np.isfinite(jax.jacrev(module.gradient, 1)(p, x0)))
    assert np.all(np.isfinite(jax.jacfwd(at_origin(module.gradient))(p[key])))

    h0 = np.asarray(module.hessian(p, x0))
    assert not np.any(np.isnan(h0))
    np.testing.assert_array_equal(h0[~np.eye(3, dtype=bool)], 0)

    if np.isfinite(module.density(p, jnp.zeros(()))):
        # A core: Phi'/r -> Phi''(0), read off the transverse entry nearby.
        near = module.hessian(p, jnp.array([1e-6, 0.0, 0.0]))[1, 1]
        np.testing.assert_allclose(np.diag(h0), near, rtol=1e-6)
        assert np.all(np.isfinite(jax.jacrev(module.hessian, 1)(p, x0)))
        assert np.all(np.isfinite(jax.jacfwd(at_origin(module.hessian))(p[key])))
    else:
        assert np.all(np.diag(h0) == np.inf)


def test_origin_hessian_without_jit(pot):
    """No NaN at the origin even when nothing rewrites `inf * 0` (`disable_jit`)."""
    if pot.spatial_symmetry != gp.SpatialSymmetry.SPHERICAL:
        pytest.skip("origin handling is a spherical-kernel contract")
    module, p = module_for(pot), pot.params(0.0)

    with jax.disable_jit():
        h0 = np.asarray(module.hessian(p, jnp.zeros(3)))

    assert not np.any(np.isnan(h0))
    np.testing.assert_array_equal(h0[~np.eye(3, dtype=bool)], 0)


def test_param_gradient(pot):
    p, ex = pot.params(T), extra(pot)
    key = scale_key(p)
    if key == "G":
        pytest.skip("no scale parameter")
    module, xyz = module_for(pot), XYZ[0]
    kw = static_kwargs(pot, module.gradient)

    def via_module(m):
        return module.gradient({**p, key: m}, xyz, *ex, **kw).sum()

    def via_class(m):
        return dataclasses.replace(pot, **{key: m}).gradient(xyz, T).sum()

    got = jax.grad(via_module)(p[key])
    assert jnp.isfinite(got)
    np.testing.assert_allclose(got, jax.grad(via_class)(p[key]), rtol=1e-10)


def as_float32(tree):
    """Cast every floating leaf of ``tree`` to float32."""

    def cast(a):
        return a.astype(jnp.float32) if jnp.issubdtype(a.dtype, jnp.floating) else a

    return jax.tree.map(cast, tree)


def kernels(pot) -> dict[str, Callable]:
    """Return the contract functions of ``pot``'s module, by name.

    The modules' other exports, such as ``rho0_of_m``, convert parameters and
    take no position, so they have no float-range note.
    """
    spherical = pot.spatial_symmetry == gp.SpatialSymmetry.SPHERICAL
    names = (*RADIAL, *VECTOR) if spherical else FULL
    module = module_for(pot)
    return {name: getattr(module, name) for name in names}


def rescaled(pot, *, length, mass, time):
    """``pot`` in units where lengths, masses and times are that many times larger.

    The units are ``kpc / length``, ``Msun / mass`` and ``Myr / time``.
    """
    usys = u.unitsystem(
        u.unit(float(1 / length) * u.unit("kpc")),
        u.unit(float(1 / mass) * u.unit("Msun")),
        u.unit(float(1 / time) * u.unit("Myr")),
        "rad",
    )
    kw = {
        f.name: getattr(pot, f.name)
        for f in dataclasses.fields(pot)
        if f.name not in ("units", "constants")
    }
    return type(pot)(**kw, units=usys)


def point_max(a):
    """Return the largest ``|entry|`` at each point along axis 0."""
    a = np.abs(np.asarray(a, np.float64))
    return a.reshape(len(a), -1).max(axis=1)


def assert_f32_matches(got, want, *, rtol, err_msg=""):
    """Float32 ``got`` matches float64 ``want``, point by point along axis 0.

    At each point the absolute floor is the larger of the smallest normal
    float32 and ``rtol`` times that point's largest entry. So a value float32
    cannot hold passes when float32 gives 0, and the outer term of a Hessian
    near a core may cancel below float32 resolution.
    """
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    assert np.array_equal(np.isfinite(got), np.isfinite(want)), err_msg
    finite = np.isfinite(want)
    assert np.array_equal(got[~finite], want[~finite]), err_msg
    got, want = np.where(finite, got, 0.0), np.where(finite, want, 0.0)
    floor = np.maximum(np.finfo(np.float32).tiny, rtol * point_max(want))
    floor = floor.reshape((-1,) + (1,) * (want.ndim - 1))
    err = np.abs(got - want)
    ok = err <= rtol * np.abs(want) + floor
    if not ok.all():
        i = np.unravel_index(np.argmax(err - rtol * np.abs(want) - floor), err.shape)
        msg = f"{err_msg} at index {i}: float32 {got[i]:.6e}, float64 {want[i]:.6e}"
        raise AssertionError(msg)


# Float32 precision losses that don't depend on the unit system, measured for
# the instances above. They are follow-ups. Each entry is the range of radii,
# in kpc, where float32 is within the test tolerance along `F32_DIRECTION`.
KNOWN_F32_LOSSES: dict[tuple[str, str], tuple[float, float]] = {
    # The relative error grows toward the centre (r_s = 5 kpc).
    ("nfw", "d2potential_dr2"): (0.03, np.inf),
    ("hardcutoffnfw", "d2potential_dr2"): (0.03, np.inf),
    # gamma = 1: the relative error grows toward the centre.
    ("zhao", "d2potential_dr2"): (0.25, np.inf),
    # From a few a off the bar's long axis (a = 5 kpc), where the terms of the
    # density cancel far out.
    ("longmuralibar", "density"): (0.0, 10.0),
    ("longmuralibar", "laplacian"): (0.0, 10.0),
    # The exp factor underflows float32 while the density is still a normal
    # number, far out.
    ("gaussian", "density"): (0.0, 40.0),
    ("axisymmetricgaussian", "density"): (0.0, 40.0),
    ("triaxialgaussian", "density"): (0.0, 40.0),
    ("powerlawcutoff", "density"): (0.0, 40.0),
}

# Losses only at the edge of the note. These densities fall off like a Gaussian
# in r, below the scale the note bounds. At the edge the result leaves float32's
# range a few scale radii out, so the test checks them to 3 scale radii (15 kpc).
EDGE_F32_LOSSES = KNOWN_F32_LOSSES | {
    ("gaussian", "density"): (0.0, 15.0),
    ("gaussian", "laplacian"): (0.0, 15.0),
    ("axisymmetricgaussian", "density"): (0.0, 15.0),
    ("axisymmetricgaussian", "laplacian"): (0.0, 15.0),
    ("triaxialgaussian", "density"): (0.0, 15.0),
    ("triaxialgaussian", "laplacian"): (0.0, 15.0),
    ("powerlawcutoff", "density"): (0.0, 15.0),
    ("powerlawcutoff", "laplacian"): (0.0, 15.0),
}

F32_RADII = np.logspace(-3, 3, 17)  # kpc
F32_DIRECTION = jnp.array([2.0, 3.0, 6.0]) / 7
F32_RTOL = 1e-4


def evaluate_at(pot, fns, p, radii, t, position=F32_DIRECTION):
    """``fns`` of ``pot``'s module at ``radii``, as a dict of stacked arrays.

    The points lie along the unit vector ``position``.
    """
    ex = extra(pot, t)
    position = jnp.asarray(position)
    out = {}
    for name, fn in fns.items():
        kw = static_kwargs(pot, fn)
        if is_radial(pot, name):
            out[name] = jax.vmap(lambda r, fn=fn, kw=kw: fn(p, r, *ex, **kw))(radii)
        else:
            out[name] = jax.vmap(
                lambda r, fn=fn, kw=kw: fn(p, r * position.astype(r.dtype), *ex, **kw)
            )(radii)
    return out


def f32_vs_f64(pot, fns, p64, r64, t, mode="traced", position=F32_DIRECTION):
    """``(float32, float64)`` results of ``fns`` at ``r64``, as `evaluate_at` dicts.

    ``traced`` passes the parameters as an argument of the jitted function,
    ``closed`` closes over them, so XLA can fold them as constants.
    """
    p32, r32 = as_float32(p64), r64.astype(jnp.float32)
    t32 = jnp.float32(t) if module_name(pot) in TIME_EXPLICIT else t
    if mode == "traced":
        got = traced(pot, fns, position)(p32, r32, t32)
    else:
        got = jax.jit(lambda r: evaluate_at(pot, fns, p32, r, t32, position))(r32)
    assert all(v.dtype == jnp.float32 for v in got.values()), got
    return got, traced(pot, fns, position)(p64, r64, t)


_TRACED: dict[tuple, Callable] = {}


def traced(pot, fns, position=F32_DIRECTION):
    """`evaluate_at` jitted with ``(p, radii, t)`` traced, compiled once per kind.

    The parameters' values don't enter the compiled function, so every
    rebuilt copy of a potential reuses it.
    """
    key = (
        module_name(pot),
        tuple(fns),
        tuple(tuple(sorted(static_kwargs(pot, fn).items())) for fn in fns.values()),
        tuple(np.asarray(position).tolist()),
    )
    if key not in _TRACED:
        _TRACED[key] = jax.jit(lambda p, r, t: evaluate_at(pot, fns, p, r, t, position))
    return _TRACED[key]


@pytest.fixture(autouse=True)
def _drop_between_potentials(request, drop_compiled_programs):
    """Drop the compiled programs when a slow test starts another potential.

    The slow tests are all in this module, so a worker would otherwise keep
    every program until its last test.
    """
    if request.node.get_closest_marker("slow") is None:
        return
    params = request.node.callspec.params
    name = params["name"] if "name" in params else module_name(params["pot"])
    if any(key[0] != name for key in _TRACED):
        _TRACED.clear()
        drop_compiled_programs()


@pytest.mark.parametrize("mode", ["traced", "closed"])
def test_float32_galactic(pot, mode):
    """In galactic units every kernel in float32 matches float64."""
    got, want = f32_vs_f64(
        pot, kernels(pot), pot.params(T), jnp.asarray(F32_RADII), T, mode
    )
    for name in want:
        lo, hi = KNOWN_F32_LOSSES.get((module_name(pot), name), (0.0, np.inf))
        keep = (lo <= F32_RADII) & (hi >= F32_RADII)
        assert_f32_matches(
            got[name][keep], want[name][keep], rtol=F32_RTOL, err_msg=name
        )


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_float32_longmurali_density_along_the_bar(side):
    """Long-Murali's float32 density holds out to 4 ``a`` on both ends of the bar.

    The density is even in ``x'``. Its formula evaluated at ``x' < 0`` has a term
    that cancels, which lost float32 accuracy from a couple of ``a``.
    """
    pot = BY_ID["longmuralibar"]
    p = pot.params(T)
    alpha, a = float(p["alpha"]), float(p["a"])
    position = side * jnp.array([np.cos(alpha), np.sin(alpha), 0.05])
    position = position / jnp.linalg.norm(position)
    radii = jnp.asarray(a * np.linspace(0.25, 4.0, 31))
    fns = {"density": kernels(pot)["density"]}
    got, want = f32_vs_f64(pot, fns, p, radii, T, "traced", position)
    assert_f32_matches(got["density"], want["density"], rtol=F32_RTOL)


@pytest.mark.parametrize(
    ("dtype", "r_over_a"), [(jnp.float32, 1e4), (jnp.float64, 1e9)]
)
def test_longmurali_reverse_mode_far_out(dtype, r_over_a):
    """Long-Murali's reverse-mode derivatives stay finite far out along the bar.

    There the unused rationalized branch of the potential and the density divided
    by 0, and its zero cotangent times inf gave NaN.
    """
    pot = BY_ID["longmuralibar"]
    p = {k: jnp.asarray(v, dtype=dtype) for k, v in pot.params(T).items()}
    alpha, a = float(p["alpha"]), float(p["a"])
    bar = np.array([np.cos(alpha), np.sin(alpha), 0.0])
    xyz = jnp.asarray(r_over_a * a * bar).astype(dtype)
    lm = gp.longmuralibar
    for fn in (lm.potential, lm.density, lm.laplacian):
        for side, argnums in itertools.product((1, -1), (0, 1)):
            g = jax.tree.leaves(jax.grad(fn, argnums=argnums)(p, side * xyz))
            assert all(np.isfinite(np.asarray(x)).all() for x in g), (fn, argnums)


def test_every_kernel_has_a_note(pot):
    """Every contract function of every per-potential module has a `Powers` note."""
    missing = [
        n for n, fn in kernels(pot).items() if gp.precision.powers_of(fn) is None
    ]
    assert not missing, f"galax.potential.{module_name(pot)}: no note on {missing}"


# A very low-mass NFW in SI, from 0.01 to 10 r_s.
LOW_MASS_NFW_SI = gp.NFWPotential(m=u.Q(1e-20, "Msun"), r_s=u.Q(1e-9, "pc"), units="si")
LOW_MASS_NFW_SI_RADII = np.logspace(np.log10(3e5), np.log10(3e8), 9)


def test_float32_low_mass_nfw_in_si():
    """`fits_dtype` accepts a very low-mass NFW in SI, and float32 is accurate."""
    pot = LOW_MASS_NFW_SI
    out = gp.precision.fits_dtype(pot, jnp.float32, *LOW_MASS_NFW_SI_RADII[[0, -1]])
    assert all(v is None for v in out.values()), out
    got, want = f32_vs_f64(
        pot, kernels(pot), pot.params(T), jnp.asarray(LOW_MASS_NFW_SI_RADII), T
    )
    for name in want:
        assert_f32_matches(got[name], want[name], rtol=F32_RTOL, err_msg=name)


# ---------------------------------------------------------------------------
# The Powers notes, tested at the edge they allow


_BASES: dict[int, tuple] = {}


def base_of(pot):
    """Return ``(params, exponents, kinds)`` of ``pot``, worked out once.

    ``exponents`` maps each parameter with a unit to ``(a_L, a_M, a_T)``, its
    powers of length, mass and time, and ``kinds`` to its kind in
    `galax.potential.precision.fits_dtype`. The edge test asks for them at every
    step of its bisection, and decomposing the units is slow.
    """
    hit = _BASES.get(id(pot))
    if hit is None or hit[0] is not pot:
        dims = {k: f.dimensions for k, f in type(pot).param_objs.items()}
        p = pot.params(T)
        exps, kinds = {}, {}
        for k in p:
            if k not in dims:
                continue
            unit = u.unit(pot.units[dims[k]]).decompose()
            n = {str(b): x for b, x in zip(unit.bases, unit.powers, strict=True)}
            exps[k] = (n.get("m", 0), n.get("kg", 0), n.get("s", 0))
            kinds[k] = dimension_kind(pot.units[dims[k]])
        hit = _BASES[id(pot)] = (pot, p, exps, kinds)
    return hit[1:]


# Radius ranges the edge test checks, in scale lengths. A range narrower than
# 0.01..100 leaves room for more extreme parameters, so each end is checked
# on its own.
# 3 is the last radius the exp-cutoff family keeps (`EDGE_F32_LOSSES`), and
# away from HardCutoffNFW's r_t = 4 r_s. Ranges of equal length share a compiled
# function.
SPANS = {
    "inner": (1e-2, 1e-1, 0.3, 1.0),
    "outer": (1.0, 3.0, 1e1, 1e2),
    "dense inner": tuple(np.logspace(-2, 0, 13)),
    "dense outer": tuple(np.logspace(0, 2, 13)),
}


def base_radii(pot, span):
    """Radii of `SPANS` ``[span]`` around the first length parameter, or 1."""
    p, exps, _ = base_of(pot)
    lengths = [k for k, e in exps.items() if e == (1.0, 0.0, 0.0)]
    scale = float(np.ravel(p[lengths[0]])[0]) if lengths else 1.0
    return scale * np.array(SPANS[span])


def moved_values(pot, d_len, d_gm, log_g, span):
    """Return the unit factors and values after moving lengths and ``G * m``.

    Lengths move by ``d_len`` decades and ``G * m`` by ``d_gm``, and ``G``
    becomes ``10**log_g``. The unit factors are the ``log10`` of the length,
    mass and time factors that `rescaled` takes. Each row is ``(kind, log10
    |x|)`` of a nonzero value, radii included, with ``kind`` as in
    `galax.potential.precision.fits_dtype`, which also checks the radii
    stretched by the axis ratios.
    """
    p, exps, kinds = base_of(pot)
    d_time = (3 * d_len - d_gm) / 2
    d_mass = d_gm - (log_g - np.log10(float(p["G"])))
    radii = np.log10(base_radii(pot, span)) + d_len
    rows = [("length", r) for r in radii]
    if (stretch := np.log10(axis_stretch(pot, p))) > 0:
        rows += [("length", radii.min() - stretch), ("length", radii.max() + stretch)]
    for k, (a, b, c) in exps.items():
        if (kind := kinds[k]) is None:
            continue
        x = np.abs(np.ravel(np.asarray(p[k], np.float64)))
        rows += [
            (kind, v + a * d_len + b * d_mass + c * d_time) for v in np.log10(x[x > 0])
        ]
    return (d_len, d_mass, d_time), rows


def fits(rows, powers, log_g):
    """Whether ``rows`` fit ``powers`` in float32, as `fits_dtype` decides."""
    fi = np.finfo(np.float32)
    raw = [x for _, x in rows]
    # A hair inside, since a rebuilt unit system can round a value just past it.
    # In float64: float32 rounding of log10(max) would land above it.
    lo = np.log10(float(fi.tiny)) + 1e-6
    hi = np.log10(float(fi.max)) - 1e-6
    if not lo <= min(raw) <= max(raw) <= hi:
        return False
    worst = {}
    for kind, x in rows:
        worst[kind] = max(worst.get(kind, 0.0), abs(x + log_g * (kind == "mass")))
    total = sum(getattr(powers, kind) * v for kind, v in worst.items())
    return total <= gp.precision.dtype_bound(np.float32)


def corner(pot, powers, direction, log_g, span, start=(0.0, 0.0)):
    """Return the furthest step along ``direction`` that still fits ``powers``.

    ``direction`` is ``(length, G * m)`` decades per step, from ``start``
    decades away from ``pot``'s own values. `None` if every step out to 60
    fits, so the direction moves nothing that counts, or if ``start`` itself
    doesn't fit.
    """

    def ok(s):
        d = np.array(start) + s * np.array(direction)
        return fits(moved_values(pot, *d, log_g, span)[1], powers, log_g)

    lo, hi = 0.0, 60.0
    if ok(hi) or not ok(lo):
        return None
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def assert_at_the_edge(pot, name, got, want, base, radii, msg, rtol=F32_RTOL):
    """Float32 ``got`` matches float64 ``want`` at the edge, and is in range.

    ``base`` is the float64 result of the original potential at the same
    points, ``radii`` in its units. A point where ``base`` is too small for
    float32 is left out, since that happens in any unit system. At every other
    point the result at the edge must be a normal float32 number: a result
    that overflows or underflows there means the note's power is too small.
    """
    tiny, big = np.finfo(np.float32).tiny, np.finfo(np.float32).max
    lo, hi = EDGE_F32_LOSSES.get((module_name(pot), name), (0.0, np.inf))
    keep = (lo <= radii) & (hi >= radii) & (point_max(base) >= tiny)
    if not keep.any():
        return
    m = point_max(want)[keep]
    if not np.all((tiny <= m) & (m <= big)):
        msg = f"{msg}: float64 result {m} outside float32's normal range"
        raise AssertionError(msg)
    assert_f32_matches(
        np.asarray(got)[keep], np.asarray(want)[keep], rtol=rtol, err_msg=msg
    )


def rebuilt(pot, direction, s, log_g, span, start=(0.0, 0.0)):
    """Rebuild ``pot`` ``s`` steps along ``direction`` with ``G = 10**log_g``.

    The steps start ``start`` decades from ``pot``'s own values, as in
    `corner`. Returns ``(pot, radii, t)`` in the new units.
    """
    d = np.array(start) + s * np.array(direction)
    (d_len, d_mass, d_time), _ = moved_values(pot, *d, log_g, span)
    pot_e = rescaled(pot, length=10.0**d_len, mass=10.0**d_mass, time=10.0**d_time)
    return pot_e, base_radii(pot, span) * 10.0**d_len, T * 10.0**d_time


# Every corner of the (length, G * m) plane, one decade per step.
DIRECTIONS = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
G_VALUES = {"galactic": None, "low": G_RANGE[0], "high": G_RANGE[1]}


BY_ID = dict(zip(ids(INSTANCES), INSTANCES, strict=True))
# The edge test in CI: one or more of each kind of kernel, and every kernel whose
# arithmetic changed for float32 except Kuzmin, Satoh and Lee & Suto, which
# `test_float32_near_the_axis` runs in CI. The rest are slow, Zhao among them.
EDGE_CI = {
    "plummer",
    "nfw",
    "burkert",
    "powerlawcutoff",
    "stoneostriker15",
    "miyamotonagai",
    "kuzminkutuzov",
    "mn3exponential",
    "longmuralibar",
    "triaxialhernquist",
    "triaxialnfw",
    "lmj09logarithmic",
    "logarithmic",
    "henonheiles",
}
EDGE_INSTANCES = [
    pytest.param(pot, id=i, marks=() if i in EDGE_CI else pytest.mark.slow)
    for i, pot in BY_ID.items()
]


@pytest.mark.parametrize(
    "mode", ["traced", pytest.param("closed", marks=pytest.mark.slow)]
)
@pytest.mark.parametrize("g", list(G_VALUES))
@pytest.mark.parametrize("pot", EDGE_INSTANCES)
def test_float32_at_the_note(pot, g, mode):
    """Each kernel's Powers note holds at the edge of its budget, in float32.

    The potential is rebuilt in units that set ``G`` and then move its lengths
    and ``G * m`` along each direction of `DIRECTIONS` until one more step
    would no longer fit the note, as `galax.potential.precision.fits_dtype` decides, for
    each radius range of `SPANS`.
    ``traced`` passes the parameters to the jitted function, ``closed`` closes
    over them.
    """
    assert_notes_hold(pot, g, mode)


# `safe_sqrt` adds float32's smallest normal number to r**2, which moves r by
# 6.5e-4 at r = 3e-18. These potentials' gradients lose float32 accuracy there,
# at the corners. Its fix is a PR of its own.
SAFE_SQRT_LOSSES = {"burkert", "gaussian", "stoneostriker15"}


def assert_corners_hold(pot, g, **kw):
    """`assert_notes_hold` on the corner paths, with the `safe_sqrt` loss.

    The gradients of `SAFE_SQRT_LOSSES` must still fail, so the test notices
    when the fix lands.
    """
    names = list(kernels(pot))
    if module_name(pot) in SAFE_SQRT_LOSSES:
        names.remove("gradient")
        with pytest.raises(AssertionError, match="gradient"):
            assert_notes_hold(pot, g, "traced", names=["gradient"], corners=True, **kw)
    assert_notes_hold(pot, g, "traced", names=names, corners=True, **kw)


# A CI case for each kernel whose arithmetic the corners changed.
CORNER_CASES = [
    ("plummer", "low"),
    ("burkert", "galactic"),
    ("mn3exponential", "galactic"),
    ("kuzminkutuzov", "galactic"),
]


@pytest.mark.parametrize(("name", "g"), CORNER_CASES)
def test_float32_at_the_corners(name, g):
    """Each note holds where the whole budget goes to lengths or to ``G * m``.

    See `corner_paths`. A sample for CI; `test_float32_at_the_corners_full`
    checks every potential.
    """
    assert_corners_hold(BY_ID[name], g, directions=[])


@pytest.mark.slow
@pytest.mark.parametrize("g", list(G_VALUES))
def test_float32_at_the_corners_full(pot, g):
    """As `test_float32_at_the_corners`, for every potential."""
    assert_corners_hold(pot, g, directions=[])


# Near the z axis a disc's kernels form higher powers than along the diagonal.
AXIS_POSITIONS = {
    "near": jnp.array([6e-4, 8e-4, 1.0]) / np.sqrt(1.000001),  # 1e-3 rad
    "on": jnp.array([0.0, 0.0, 1.0]),
}
NOT_SPHERICAL = [
    pytest.param(pot, id=i)
    for i, pot in BY_ID.items()
    if pot.spatial_symmetry != gp.SpatialSymmetry.SPHERICAL
]


@pytest.mark.parametrize(
    "name",
    ["kuzmin", "satoh", "leesutotriaxialnfw", "triaxialhernquist", "mn3exponential"],
)
def test_float32_near_the_axis(name):
    """The notes hold at the corners near the z axis.

    A sample for CI; `test_float32_near_the_axis_full` checks the rest.
    """
    assert_notes_hold(
        BY_ID[name],
        "galactic",
        "traced",
        directions=[],
        corners=True,
        position=AXIS_POSITIONS["near"],
    )


@pytest.mark.slow
@pytest.mark.parametrize("position", list(AXIS_POSITIONS))
@pytest.mark.parametrize("g", list(G_VALUES))
@pytest.mark.parametrize("pot", NOT_SPHERICAL)
def test_float32_near_the_axis_full(pot, g, position):
    """As `test_float32_near_the_axis`, for every non-spherical potential."""
    assert_notes_hold(pot, g, "traced", corners=True, position=AXIS_POSITIONS[position])


def with_length_ratio(pot, ratio):
    """``pot`` with every length but its first set to ``ratio`` times the first."""
    exps = base_of(pot)[1]
    first, *others = [k for k, e in exps.items() if e == (1.0, 0.0, 0.0)]
    kw = {f.name: getattr(pot, f.name) for f in dataclasses.fields(pot) if f.init}
    length = pot.params(T, ustrip=False)[first]
    return type(pot)(**kw | dict.fromkeys(others, length * ratio))


def own_unit_losses(pot):
    """Kernels of ``pot`` that lose float32 accuracy in its own units."""
    radii = jnp.asarray(base_radii(pot, "inner")[0] * np.logspace(0, 4, 25))
    got, want = f32_vs_f64(pot, kernels(pot), pot.params(T), radii, T, "traced")
    lost = set()
    for name in want:
        try:
            assert_f32_matches(got[name], want[name], rtol=F32_RTOL)
        except AssertionError:
            lost.add(name)
    return lost


# The other lengths of each potential with more than one, as multiples of the
# first. The notes count powers of the lengths, not of their ratios, so these
# shapes check that no ordinary ratio uses up the notes' margin. The ratios
# aren't powers of 10, so HardCutoffNFW's cutoff isn't one of the dense radii,
# where it would round to either side. The MN3 discs are fitted up to
# h_z / h_R = 0.5.
LENGTH_RATIOS = (0.12, 0.3, 1.05, 3.0, 8.0)
SEVERAL_LENGTHS = {
    "hardcutoffnfw": LENGTH_RATIOS,
    "stoneostriker15": LENGTH_RATIOS,
    "kuzminkutuzov": LENGTH_RATIOS,
    "longmuralibar": LENGTH_RATIOS,
    "miyamotonagai": LENGTH_RATIOS,
    "monarietal2016bar": LENGTH_RATIOS,
    "satoh": LENGTH_RATIOS,
    "mn3exponential": LENGTH_RATIOS[:2],
    "mn3sech2": LENGTH_RATIOS[:2],
}


def assert_notes_hold_at_ratio(name, ratio, g):
    pot = with_length_ratio(BY_ID[name], ratio)
    lost = own_unit_losses(pot)
    if name in SAFE_SQRT_LOSSES:
        lost.add("gradient")  # see `assert_corners_hold`
    names = [n for n in kernels(pot) if n not in lost]
    assert_notes_hold(
        pot,
        g,
        "traced",
        names=names,
        spans=("dense inner", "dense outer"),
        corners=True,
    )


@pytest.mark.parametrize(
    ("name", "ratio"), [("longmuralibar", 1.05), ("stoneostriker15", 1.05)]
)
def test_float32_at_other_length_ratios(name, ratio):
    """The notes hold for other ratios of a potential's lengths.

    Kernels that already lose float32 accuracy in the potential's own units at
    that shape are left out: that loss doesn't depend on the unit system.
    """
    assert_notes_hold_at_ratio(name, ratio, "galactic")


@pytest.mark.slow
@pytest.mark.parametrize("g", ["galactic", "low"])
@pytest.mark.parametrize(
    ("name", "ratio"), [(n, r) for n, rs in SEVERAL_LENGTHS.items() for r in rs]
)
def test_float32_at_other_length_ratios_full(name, ratio, g):
    """As `test_float32_at_other_length_ratios`, for every shape."""
    assert_notes_hold_at_ratio(name, ratio, g)


def assert_fits_dtype_agrees(pot, fns, direction, s, log_g, span, start):
    """`fits_dtype` says ``pot`` fits at the edge ``s``, and not just past it."""
    for step, fit in ((s, True), (s + 0.01, False)):
        pe, r, tt = rebuilt(pot, direction, step, log_g, span, start)
        out = gp.precision.fits_dtype(pe, jnp.float32, r[0], r[-1], t=tt)
        assert all((out[n] is None) == fit for n in fns), out


def corner_paths(pot, log_g, span):
    """Return ``(start, direction)`` paths that start at a corner of the budget.

    One path starts where ``G * m`` is 1 and moves the lengths, the other
    starts with the lengths centred on 1 and moves ``G * m``. Each spends the
    whole budget on one kind, which the paths from ``pot``'s own values in
    `DIRECTIONS` don't reach.
    """
    rows = moved_values(pot, 0.0, 0.0, log_g, span)[1]
    paths = []
    if gm := [x + log_g for k, x in rows if k == "mass"]:
        start = (0.0, -(min(gm) + max(gm)) / 2)
        paths += [(start, (1, 0)), (start, (-1, 0))]
    lengths = [x for k, x in rows if k == "length"]
    start = (-(min(lengths) + max(lengths)) / 2, 0.0)
    return [*paths, (start, (0, 1)), (start, (0, -1))]


def assert_notes_hold(
    pot,
    g,
    mode,
    directions=DIRECTIONS,
    spans=("inner", "outer"),
    names=None,
    *,
    position=F32_DIRECTION,
    corners=False,
    rtols=MappingProxyType({}),
    unfit_ok=False,
):
    """Check each Powers note of ``pot`` at the edge of its budget.

    See `test_float32_at_the_note`. ``names`` limits the kernels, the points
    lie along the unit vector ``position``, and ``corners`` adds the paths of
    `corner_paths`. ``rtols`` maps a kernel's name to a looser tolerance than
    `F32_RTOL`. ``traced`` compiles every kernel into one function, shared by every
    step; ``closed`` compiles at every step. The known losses are placed in radii
    stretched by the axis ratios, since the flattened kernels form ``z / q``: the
    Gaussians' scale radii are measured in ``(x, y / q1, z / q2)`` along ``position``.
    With ``unfit_ok`` a note that ``pot`` doesn't fit at its own values is skipped.
    """
    g_value = G_VALUES[g] or float(pot.params(T)["G"])
    log_g = np.log10(g_value)
    every = {n: f for n, f in kernels(pot).items() if names is None or n in names}
    groups: dict[gp.precision.Powers, list[str]] = {}
    for name, fn in every.items():
        groups.setdefault(gp.precision.powers_of(fn), []).append(name)
    p = pot.params(T)
    x, y, z = np.asarray(position)
    ellipsoidal = np.hypot(x, np.hypot(y / p.get("q1", 1.0), z / p.get("q2", 1.0)))
    checked = False
    for span in spans:
        own = moved_values(pot, 0.0, 0.0, log_g, span)[1]
        base_r = base_radii(pot, span)
        base = traced(pot, every, position)(p, jnp.asarray(base_r), T)
        paths = [((0.0, 0.0), d) for d in directions]
        if corners:
            paths += corner_paths(pot, log_g, span)
        for powers, group in groups.items():
            if unfit_ok and not fits(own, powers, log_g):
                continue
            # `closed` compiles at every step: only the kernels it checks.
            checks = {n: every[n] for n in group}
            fns = checks if mode == "closed" else every
            for start, direction in paths:
                s = corner(pot, powers, direction, log_g, span, start)
                if s is None:
                    continue
                if not checked:
                    assert_fits_dtype_agrees(
                        pot, checks, direction, s, log_g, span, start
                    )
                    checked = True
                pot_e, radii, t = rebuilt(pot, direction, s, log_g, span, start)
                with jax.disable_jit():  # used once, so not worth compiling
                    p_e = pot_e.params(t)
                got, want = f32_vs_f64(
                    pot_e, fns, p_e, jnp.asarray(radii), t, mode, position
                )
                for name in group:
                    msg = (
                        f"{name}: {powers}, {span} radii, from {np.round(start, 2)}"
                        f" {direction} * {s:.2f} decades, G = {g}"
                    )
                    assert_at_the_edge(
                        pot,
                        name,
                        got[name],
                        want[name],
                        base[name],
                        base_r * float(ellipsoidal),
                        msg,
                        rtols.get(name, F32_RTOL),
                    )


# Potentials with axis ratios, every ratio set to ``q``.
FLATTENED = {
    "triaxialhernquist": lambda q: gp.TriaxialHernquistPotential(
        m_tot=M, r_s=RS, q1=q, q2=q, units=G
    ),
    "triaxialnfw": lambda q: gp.TriaxialNFWPotential(m=M, r_s=RS, q1=q, q2=q, units=G),
    "triaxialgaussian": lambda q: gp.TriaxialGaussianPotential(
        m_tot=M, r_s=RS, q1=q, q2=q, units=G
    ),
    "axisymmetricgaussian": lambda q: gp.AxisymmetricGaussianPotential(
        m_tot=M, r_s=RS, q2=q, units=G
    ),
    "lmj09logarithmic": lambda q: gp.LMJ09LogarithmicPotential(
        v_c=u.Q(220.0, "km/s"),
        r_s=RS,
        q1=q,
        q2=q,
        q3=q,
        phi=u.Q(0.3, "rad"),
        units=G,
    ),
}
# Positions along each axis as well, since a ratio stretches one axis.
POSITIONS = {
    "diagonal": jnp.array([2.0, 3.0, 6.0]) / 7,
    "x": jnp.array([1.0, 0.0, 0.0]),
    "y": jnp.array([0.0, 1.0, 0.0]),
    "z": jnp.array([0.0, 0.0, 1.0]),
}


@pytest.mark.parametrize(
    ("name", "q"),
    [
        ("triaxialhernquist", 0.02),
        ("triaxialhernquist", 50.0),
        ("lmj09logarithmic", 0.1),
    ],
)
def test_float32_axis_ratios_at_the_note(name, q):
    """`fits_dtype` counts axis ratios: the notes hold at the stretched edge.

    A small set for CI: both ends of the length range, along the short axis.
    """
    assert_notes_hold(
        FLATTENED[name](q),
        "low",
        "traced",
        directions=[(-1, -1), (1, 0)],
        names=("gradient", "density"),
        position=POSITIONS["z"],
        unfit_ok=True,
    )


# TriaxialHernquist's density is the trace of its autodiff Hessian, whose terms
# cancel in float32 when an axis ratio is 10 or more, in any unit system.
AXIS_RATIO_LOSSES = {"density": 5e-4, "laplacian": 5e-4}


@pytest.mark.slow
@pytest.mark.parametrize("g", list(G_VALUES))
@pytest.mark.parametrize("position", list(POSITIONS))
@pytest.mark.parametrize("q", [0.02, 0.1, 10.0, 50.0])
@pytest.mark.parametrize("name", list(FLATTENED))
def test_float32_axis_ratios_at_the_note_full(name, q, position, g):
    """As `test_float32_axis_ratios_at_the_note`, over every corner and axis."""
    assert_notes_hold(
        FLATTENED[name](q),
        g,
        "traced",
        position=POSITIONS[position],
        rtols=AXIS_RATIO_LOSSES if name == "triaxialhernquist" and q >= 10 else {},
        unfit_ok=True,
    )


# 1e7 Msun, since 1e12 Msun in kg overflows float32.
M_SI = u.Q(1e7, "Msun")


def test_float32_si_zhao_class_gradient():
    """Zhao's class gradient in float32 SI keeps its pre-PR (32642250) value."""
    pot = gp.ZhaoPotential(m=M_SI, r_s=RS, alpha=0.5, beta=4.0, gamma=1.0, units="si")
    xyz = jnp.array([3.0857e18, 0.0, 0.0], dtype=jnp.float32)  # 0.1 kpc
    # `_gradient`: the public `gradient` promotes to float64 under x64.
    got = as_float32(pot)._gradient(xyz, jnp.float32(0.0))
    assert got.dtype == jnp.float32
    np.testing.assert_allclose(got, [9.5148315e-14, 0.0, 0.0], rtol=1e-4)


@pytest.mark.parametrize(
    "pot",
    [
        gp.GaussianPotential(m_tot=M_SI, r_s=RS, units="si"),
        gp.StoneOstriker15Potential(m_tot=M_SI, r_c=RS, r_h=u.Q(10, "kpc"), units="si"),
    ],
    ids=lambda p: type(p).__name__,
)
@pytest.mark.parametrize("x", [1.0, 3.0857e18], ids=["1m", "0.1kpc"])
def test_float32_si_series_class_gradient(pot, x):
    """The class path's small-r series is accurate in float32 SI.

    At 1 m the gradient through ``r`` underflows to 0; a series in the
    unscaled ``r**2`` would lose it everywhere.
    """
    xyz = jnp.array([x, 0.0, 0.0])
    got = as_float32(pot)._gradient(xyz.astype(jnp.float32), jnp.float32(0.0))
    want = pot._gradient(xyz, 0.0)
    assert got.dtype == jnp.float32
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4 * abs(want[0]))


@pytest.mark.parametrize("name", ["potential", "density"])
def test_class_methods_call_module_kernels(pot, name):
    """``_<name>`` of the class calls the module-level ``<name>``: no formula twice.

    One analytic at the origin may call ``_<name>_r2`` or ``_<name>_xyz``.
    """
    module = module_for(pot)
    if name == "density" and module_name(pot) in HELPER_DENSITY:
        pytest.skip(
            "density is built by a helper, and the class keeps the base default"
        )
    if module_name(pot) == "null":
        pytest.skip("the class returns zeros for a batch directly, as a constant")
    method = inspect.unwrap(getattr(type(pot), f"_{name}"))
    tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    } & {name, f"_{name}_r2", f"_{name}_xyz"}
    assert len(called) == 1
    if name in called:
        assert method.__globals__[name] is getattr(module, name)


def test_kuzmin_density_is_zero():
    """The razor-thin disk has no volume density off the plane."""
    pot = gp.KuzminPotential(m_tot=M, r_s=RS, units=G)
    got = gp.kuzmin.density(pot.params(0.0), XYZ[0])
    assert got.shape == ()
    assert got == 0.0
    assert jnp.all(pot.density(XYZ, 0.0) == 0.0)


# Points off the axis, on the axis (R = 0), in the plane (z = 0), and far out.
LIMIT_POINTS = {
    "generic": [1.0, 2.0, 3.0],
    "axis": [0.0, 0.0, 2.0],
    "plane": [1.0, 2.0, 0.0],
    "far": [3e5, 4e5, 1e5],
}


def point_mass(m, xyz):
    return -m / jnp.sqrt(jnp.sum(xyz**2))


def plummer_limit(m, b, xyz):
    return -m / jnp.sqrt(jnp.sum(xyz**2) + b**2)


def kuzmin_limit(m, a, xyz):
    return -m / jnp.sqrt(xyz[0] ** 2 + xyz[1] ** 2 + (a + jnp.abs(xyz[2])) ** 2)


def spherical_leesuto(m, r_s, xyz):
    """Lee & Suto with equal axes: NFW, with their normalization of ``m``."""
    r = jnp.sqrt(jnp.sum(xyz**2))
    return -m / (jnp.log(2.0) - 0.5) * jnp.log1p(r / r_s) / r


def ring_limit(m, c, xyz):
    return -m / jnp.sqrt(xyz[2] ** 2 + (jnp.hypot(xyz[0], xyz[1]) + c) ** 2)


# (potential, gradient, hessian) rtol. A float32 off-diagonal 0 can come out
# as a rounding error of the diagonal.
LIMIT_RTOL = {jnp.float64: (1e-14, 1e-13, 1e-12), jnp.float32: (1e-6, 1e-5, 1e-5)}


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("point", list(LIMIT_POINTS))
@pytest.mark.parametrize(
    ("module", "params", "limit"),
    [
        (gp.miyamotonagai, {"a": 0.0, "b": 0.7}, lambda x: plummer_limit(2.0, 0.7, x)),
        (gp.miyamotonagai, {"a": 1.5, "b": 0.0}, lambda x: kuzmin_limit(2.0, 1.5, x)),
        (gp.miyamotonagai, {"a": 0.0, "b": 0.0}, lambda x: point_mass(2.0, x)),
        (gp.kuzminkutuzov, {"a": 1.5, "c": 0.0}, lambda x: kuzmin_limit(2.0, 1.5, x)),
        (gp.kuzminkutuzov, {"a": 0.0, "c": 0.7}, lambda x: ring_limit(2.0, 0.7, x)),
        (gp.kuzminkutuzov, {"a": 0.0, "c": 0.0}, lambda x: point_mass(2.0, x)),
        (gp.kuzmin, {"r_s": 1.5}, lambda x: kuzmin_limit(2.0, 1.5, x)),
        (gp.kuzmin, {"r_s": 0.0}, lambda x: point_mass(2.0, x)),
        (gp.satoh, {"a": 0.0, "b": 0.7}, lambda x: point_mass(2.0, x)),
        (gp.satoh, {"a": 1.5, "b": 0.0}, lambda x: kuzmin_limit(2.0, 1.5, x)),
        (gp.satoh, {"a": 0.0, "b": 0.0}, lambda x: point_mass(2.0, x)),
        (
            gp.triaxialhernquist,
            {"r_s": 1.5, "q1": 1.0, "q2": 1.0},
            lambda x: -2.0 / (jnp.sqrt(jnp.sum(x**2)) + 1.5),
        ),
        (
            gp.leesutotriaxialnfw,
            {"m": 2.0, "r_s": 1.5, "a1": 1.0, "a2": 1.0, "a3": 1.0},
            lambda x: spherical_leesuto(2.0, 1.5, x),
        ),
    ],
    ids=[
        "mn-plummer",
        "mn-kuzmin",
        "mn-point",
        "kk-kuzmin",
        "kk-a0",
        "kk-point",
        "kuzmin",
        "kuzmin-point",
        "satoh-a0",
        "satoh-kuzmin",
        "satoh-point",
        "triaxialhernquist-spherical",
        "leesuto-nfw",
    ],
)
def test_scaled_kernels_reach_their_limits(module, params, limit, point, dtype):
    """The kernels reach their limits in float64 and float32.

    In float32 they compute in units of their lengths. A scale of 0 (a point
    mass) leaves the formula unscaled, as before, and the triaxial kernels with
    equal axes are spherical. The derivatives are checked where the kernel is
    smooth: not in the plane of a razor-thin disc, and for KK with ``a = 0``
    neither on the axis nor with ``c = 0``, where its ``sqrt(lambda nu)`` is 0
    and the derivatives are NaN, as before.
    """
    p64 = {k: jnp.asarray(v) for k, v in {"G": 1.0, "m_tot": 2.0, **params}.items()}
    x64 = jnp.asarray(LIMIT_POINTS[point])
    p = {k: v.astype(dtype) for k, v in p64.items()}
    xyz = x64.astype(dtype)
    rtol = LIMIT_RTOL[dtype]
    np.testing.assert_allclose(module.potential(p, xyz), limit(x64), rtol=rtol[0])
    thin = point == "plane" and (
        module is gp.kuzmin or 0.0 in (params.get("b"), params.get("c"))
    )
    kk_a0 = module is gp.kuzminkutuzov and params["a"] == 0.0
    if not (thin or (kk_a0 and (point == "axis" or params["c"] == 0.0))):
        want = jax.grad(limit)(x64)
        atol = 1e-30 if dtype is jnp.float64 else 1e-6 * float(jnp.abs(want).max())
        np.testing.assert_allclose(
            module.gradient(p, xyz), want, rtol=rtol[1], atol=atol
        )
        want = jax.hessian(limit)(x64)
        atol = 1e-30 if dtype is jnp.float64 else 1e-5 * float(jnp.abs(want).max())
        np.testing.assert_allclose(
            module.hessian(p, xyz), want, rtol=rtol[2], atol=atol
        )


@pytest.mark.parametrize("point", list(LIMIT_POINTS))
def test_miyamotonagai_density_reaches_plummer(point):
    """With ``a = 0`` the Miyamoto-Nagai density is Plummer's, also far out."""
    p = {k: jnp.asarray(v) for k, v in {"m_tot": 2.0, "a": 0.0, "b": 0.7}.items()}
    xyz = jnp.asarray(LIMIT_POINTS[point])
    r2 = jnp.sum(xyz**2)
    want = 3 * 2.0 * 0.7**2 / (4 * jnp.pi * (r2 + 0.7**2) ** 2.5)
    np.testing.assert_allclose(gp.miyamotonagai.density(p, xyz), want, rtol=1e-14)


def mn_unscaled(p, xyz):
    zb = jnp.sqrt(xyz[2] ** 2 + p["b"] ** 2)
    return (
        -p["G"] * p["m_tot"] / jnp.sqrt(xyz[0] ** 2 + xyz[1] ** 2 + (p["a"] + zb) ** 2)
    )


def kuzmin_unscaled(p, xyz):
    R2 = xyz[0] ** 2 + xyz[1] ** 2
    return -p["G"] * p["m_tot"] / jnp.sqrt(R2 + (jnp.abs(xyz[2]) + p["r_s"]) ** 2)


def satoh_unscaled(p, xyz):
    zeta = jnp.sqrt(xyz[2] ** 2 + p["b"] ** 2)
    term = jnp.sum(xyz**2) + p["a"] * (p["a"] + 2 * zeta)
    return -p["G"] * p["m_tot"] / jnp.sqrt(term)


def mn_density_unscaled(p, xyz):
    a, b = p["a"], p["b"]
    R2 = xyz[0] ** 2 + xyz[1] ** 2
    zeta = jnp.sqrt(xyz[2] ** 2 + b**2)
    numer = a * R2 + (a + 3 * zeta) * (a + zeta) ** 2
    denom = (R2 + (a + zeta) ** 2) ** 2.5 * zeta**3
    return b**2 * p["m_tot"] / (4 * jnp.pi) * numer / denom


def triaxialhernquist_unscaled(p, xyz):
    r = jnp.sqrt(xyz[0] ** 2 + (xyz[1] / p["q1"]) ** 2 + (xyz[2] / p["q2"]) ** 2)
    return -p["G"] * p["m_tot"] / (r + p["r_s"])


def kk_unscaled(p, xyz):
    a2, c2 = p["a"] ** 2, p["c"] ** 2
    R2, z2 = xyz[0] ** 2 + xyz[1] ** 2, xyz[2] ** 2
    lam_nu = c2 * R2 + a2 * z2 + a2 * c2
    return -p["G"] * p["m_tot"] / jnp.sqrt(R2 + z2 + a2 + c2 + 2 * jnp.sqrt(lam_nu))


@pytest.mark.parametrize(
    ("module", "unscaled", "params"),
    [
        (gp.miyamotonagai, mn_unscaled, {"a": 3.0, "b": 0.28}),
        (gp.kuzminkutuzov, kk_unscaled, {"a": 3.0, "c": 0.6}),
        (gp.kuzmin, kuzmin_unscaled, {"r_s": 3.0}),
        (gp.satoh, satoh_unscaled, {"a": 3.0, "b": 0.28}),
        (
            gp.triaxialhernquist,
            triaxialhernquist_unscaled,
            {"r_s": 3.0, "q1": 0.8, "q2": 0.6},
        ),
    ],
    ids=[
        "miyamotonagai",
        "kuzminkutuzov",
        "kuzmin",
        "satoh",
        "triaxialhernquist",
    ],
)
def test_scaled_kernels_keep_their_parameter_gradients(module, unscaled, params):
    """The scale the kernels compute in carries no parameter gradient.

    The potential doesn't depend on that scale, so differentiating through it
    adds terms that cancel, which float32 can't do 100 scale lengths out.
    """
    p64 = {
        k: jnp.asarray(v) for k, v in {"G": 4.5e-12, "m_tot": 6.8e10, **params}.items()
    }
    p32 = as_float32(p64)
    for xyz in ([300.0, 0.0, 1.0], [80.0, 40.0, 30.0], [0.0, 0.0, 300.0]):
        x64 = jnp.asarray(xyz)
        x32 = x64.astype(jnp.float32)
        pairs = [
            (module.potential, unscaled),
            (module.gradient, jax.grad(unscaled, 1)),
        ]
        if module is gp.miyamotonagai:
            pairs.append((module.density, mn_density_unscaled))
        for f, ref in pairs:
            got = jax.jacrev(f)(p32, x32)
            want = jax.jacrev(ref)(p64, x64)
            for k in params:
                np.testing.assert_allclose(got[k], want[k], rtol=1e-5, atol=0)


def test_kuzmin_limit_of_miyamotonagai_has_finite_parameter_gradients():
    """With ``b = 0`` (a Kuzmin disc) d/da is finite in the plane, as before."""
    p = {
        k: jnp.asarray(v)
        for k, v in {"G": 1.0, "m_tot": 2.0, "a": 1.5, "b": 0.0}.items()
    }
    for xyz in ([1.0, 2.0, 0.0], [0.0, 0.0, 0.0]):
        x = jnp.asarray(xyz)
        g = jax.grad(gp.miyamotonagai.potential)(p, x)
        assert jnp.isfinite(g["a"])
        np.testing.assert_allclose(g["a"], jax.grad(mn_unscaled)(p, x)["a"], rtol=1e-14)
