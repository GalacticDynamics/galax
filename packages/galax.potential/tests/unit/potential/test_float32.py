"""float32 inputs give float32 outputs, also with ``jax_enable_x64`` on.

The suite runs with x64 on. A float64 input still gives float64.
"""

import jax
import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp

FUNCS = (gp.potential, gp.gradient, gp.acceleration, gp.density, gp.hessian)
M = u.Q(1e11, "Msun")


def _hernquist() -> gp.HernquistPotential:
    return gp.HernquistPotential(m_tot=M, r_s=u.Q(5, "kpc"), units="galactic")


def _pots() -> list[gp.AbstractPotential]:
    return [
        gp.KeplerPotential(m_tot=M, units="galactic"),
        _hernquist(),
        gp.NFWPotential(m=M, r_s=u.Q(15, "kpc"), units="galactic"),
        gp.MiyamotoNagaiPotential(
            m_tot=M, a=u.Q(3, "kpc"), b=u.Q(0.3, "kpc"), units="galactic"
        ),
        gp.MN3ExponentialPotential(
            m_tot=M, h_R=u.Q(3, "kpc"), h_z=u.Q(0.3, "kpc"), units="galactic"
        ),
        gp.MilkyWayPotential2022(),
        gp.translate(_hernquist(), translation=u.Q([1, 0, 0], "kpc")),
        gp.HardCutoffNFWPotential(
            m=M, r_s=u.Q(5, "kpc"), r_t=u.Q(67, "kpc"), units="galactic"
        ),
        gp.flatten(_hernquist(), q_z=2.0),
        gp.TransformedPotential(_hernquist(), gp.ops.Stretch(y_over_x=2.0)),
    ]


POTS = pytest.mark.parametrize("pot", _pots(), ids=lambda p: type(p).__name__)


@POTS
@pytest.mark.parametrize("func", FUNCS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_follows_input(
    pot: gp.AbstractPotential, func: object, dtype: object
) -> None:
    """The output has the input's float dtype, as an array or a Quantity."""
    xyz = jnp.asarray([8.0, 1.0, 0.5], dtype=dtype)
    t = jnp.asarray(0.0, dtype=dtype)
    assert func(pot, xyz, t).dtype == dtype
    assert func(pot, u.Q(xyz, "kpc"), u.Q(t, "Myr")).dtype == dtype


@POTS
@pytest.mark.parametrize("func", FUNCS, ids=lambda f: f.__name__)
def test_float32_matches_float64(pot: gp.AbstractPotential, func: object) -> None:
    """The float32 result is the float64 one, to float32 precision."""
    xyz = jnp.asarray([8.0, 1.0, 0.5])
    got = func(pot, xyz.astype(jnp.float32), jnp.float32(0))
    want = func(pot, xyz, 0.0)
    atol = 1e-5 * float(jnp.max(jnp.abs(want)))
    assert jnp.allclose(got, want, rtol=1e-5, atol=atol)


@pytest.mark.parametrize("func", FUNCS, ids=lambda f: f.__name__)
def test_python_scalar_time_does_not_promote(func: object) -> None:
    """A Python int or float time does not promote a float32 position."""
    pot = _hernquist()
    xyz = jnp.asarray([8.0, 1.0, 0.5], dtype=jnp.float32)
    assert func(pot, xyz, 0).dtype == jnp.float32
    assert func(pot, xyz, 0.0).dtype == jnp.float32


@POTS
@pytest.mark.parametrize("func", FUNCS, ids=lambda f: f.__name__)
def test_integer_position_matches_float(
    pot: gp.AbstractPotential, func: object
) -> None:
    """An integer position gives the value of the same position as floats."""
    got = func(pot, jnp.asarray([8, 1, 0]), 0)
    want = func(pot, jnp.asarray([8.0, 1.0, 0.0]), 0.0)
    assert got.dtype == want.dtype
    assert not got.weak_type
    assert jnp.array_equal(got, want, equal_nan=True)


def test_x64_off_unchanged() -> None:
    """With x64 off, everything is float32, as before."""
    with jax.enable_x64(False):  # noqa: FBT003
        # Not `M`: it was built with x64 on, so it holds a float64.
        pot = gp.HernquistPotential(
            m_tot=u.Q(1e11, "Msun"), r_s=u.Q(5, "kpc"), units="galactic"
        )
        for func in FUNCS:
            assert func(pot, jnp.asarray([8.0, 1.0, 0.5]), 0.0).dtype == jnp.float32


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
@pytest.mark.parametrize("func", FUNCS, ids=lambda f: f.__name__)
def test_half_precision_computes_in_float32(func: object, dtype: object) -> None:
    """Half precision overflows the constants, so it is computed in float32."""
    xyz = jnp.asarray([8.0, 1.0, 0.5])
    pot = gp.NFWPotential(m=M, r_s=u.Q(15, "kpc"), units="galactic")
    want = func(pot, xyz, 0.0)
    got = func(pot, xyz.astype(dtype), jnp.asarray(0.0, dtype=dtype))
    assert got.dtype == jnp.float32
    assert jnp.allclose(got, want, rtol=1e-2)


_F64 = np.float64  # a NumPy float64 is strongly typed, unlike a Python float
_MKPC = {"m": M, "r_s": u.Q(15.0, "kpc")}
STRONG = {
    "leesuto": lambda: gp.LeeSutoTriaxialNFWPotential(
        **_MKPC, a2=_F64(0.9), a3=_F64(0.8), units="galactic"
    ),
    "gnfw": lambda: gp.gNFWPotential(**_MKPC, gamma=_F64(1.0), units="galactic"),
    "zhao": lambda: gp.ZhaoPotential(
        **_MKPC, alpha=1.0, beta=_F64(3.0), gamma=_F64(1.0), units="galactic"
    ),
    "translated": lambda: gp.translate(
        _hernquist(), translation=u.Q([1.5, 0, 0], "kpc")
    ),
    "flattened": lambda: gp.flatten(_hernquist(), q_z=_F64(2.0)),
    "triaxial-y": lambda: gp.TransformedPotential(
        _hernquist(), gp.ops.Stretch(y_over_x=_F64(2.0))
    ),
    "triaxial-z": lambda: gp.TransformedPotential(
        _hernquist(), gp.ops.Stretch(y_over_x=1.5, z_over_x=_F64(2.0))
    ),
    "hardcutoff": lambda: gp.HardCutoffNFWPotential(
        m=M, r_s=u.Q(_F64(5.0), "kpc"), r_t=u.Q(_F64(67.0), "kpc"), units="galactic"
    ),
}


@pytest.mark.parametrize("make", STRONG.values(), ids=STRONG.keys())
@pytest.mark.parametrize("func", FUNCS, ids=lambda f: f.__name__)
def test_strong_float64_parameter(make: object, func: object) -> None:
    """A strongly typed float64 parameter promotes a float32 position to float64.

    As on main. Some kernels (`lax.select`, `lax.scan`) reject mixed dtypes, so
    the position is promoted before them.
    """
    xyz = jnp.asarray([8.0, 1.0, 0.5], dtype=jnp.float32)
    assert func(make(), xyz, jnp.float32(0)).dtype == jnp.float64


def test_tidal_tensor_float32() -> None:
    xyz = jnp.asarray([8.0, 1.0, 0.5], dtype=jnp.float32)
    assert gp.tidal_tensor(_hernquist(), xyz, jnp.float32(0)).dtype == jnp.float32


def test_float64_time_with_time_dependent_parameter() -> None:
    """A float64 time promotes a float32 position before the kernels."""
    pot = gp.ZhaoPotential(
        m=M,
        r_s=u.Q(15.0, "kpc"),
        alpha=1.0,
        beta=gp.params.Linear(
            slope=u.Q(0.0, "1/Myr"),
            point_time=u.Q(0.0, "Myr"),
            point_value=u.Q(3.0, ""),
        ),
        gamma=1.0,
        units="galactic",
    )
    xyz = u.Q(jnp.asarray([8.0, 1.0, 0.5], dtype=jnp.float32), "kpc")
    t = u.Q(jnp.asarray(1.5, dtype=jnp.float64), "Myr")
    assert gp.gradient(pot, xyz, t).dtype == jnp.float64


@pytest.mark.parametrize("name", ["q_z", "y_over_x"])
def test_callable_parameter_returning_float64(name: str) -> None:
    """A callable parameter's float64 value is cast, as the scatter would warn."""
    param = gp.params.Custom(func=lambda t, **_: u.Q(_F64(1.5), ""))  # noqa: ARG005
    cls = {"q_z": gp.ops.ZStretch, "y_over_x": gp.ops.Stretch}
    pot = gp.TransformedPotential(_hernquist(), cls[name](**{name: param}))
    xyz = u.Q(jnp.asarray([8.0, 1.0, 0.5], dtype=jnp.float32), "kpc")
    assert gp.potential(pot, xyz, u.Q(jnp.float32(0), "Myr")).dtype == jnp.float32


def _callable(value: float, unit: str) -> object:
    """Make a callable parameter, invisible to the up-front promotion, in float64."""
    return gp.params.Custom(func=lambda t, **_: u.Q(_F64(value), unit))  # noqa: ARG005


CALLABLE = {
    "hardcutoff-m": lambda: gp.HardCutoffNFWPotential(
        m=_callable(1e11, "Msun"),
        r_s=u.Q(5.0, "kpc"),
        r_t=u.Q(67.0, "kpc"),
        units="galactic",
    ),
    "gnfw-gamma": lambda: gp.gNFWPotential(
        m=M, r_s=u.Q(15.0, "kpc"), gamma=_callable(1.0, ""), units="galactic"
    ),
    "leesuto-a3": lambda: gp.LeeSutoTriaxialNFWPotential(
        m=M, r_s=u.Q(15.0, "kpc"), a3=_callable(0.9, ""), units="galactic"
    ),
}


@pytest.mark.parametrize("make", CALLABLE.values(), ids=CALLABLE.keys())
@pytest.mark.parametrize("func", FUNCS, ids=lambda f: f.__name__)
def test_callable_float64_parameter_in_mixed_dtype_kernel(
    make: object, func: object
) -> None:
    """Kernels with `lax.select` or `lax.scan` accept a float64 the promotion misses."""
    xyz = u.Q(jnp.asarray([8.0, 1.0, 0.5], dtype=jnp.float32), "kpc")
    got = func(make(), xyz, u.Q(jnp.float32(0), "Myr"))
    assert jnp.all(jnp.isfinite(got.value))


def test_multipole_profile_private_gradient_float32() -> None:
    """The analytic gradient's `vjp` takes a float32 position with float64 arrays.

    Code that calls `_gradient` directly (the Staeckel fudge, the legacy mock
    streams) skips the promotion in `parse_pot_to_xyz_t`.
    """
    mp = gp.MultipoleProfilePotential.from_potential(
        _hernquist(),
        r_min=u.Q(1e-2, "kpc"),
        r_max=u.Q(1e4, "kpc"),
        n_r=64,
        l_max=0,
        spatial_symmetry=gp.SpatialSymmetry.SPHERICAL,
    )
    xyz = jnp.asarray([3.0, 1.0, 2.0])
    got = mp._gradient(xyz.astype(jnp.float32), 0.5)
    assert jnp.allclose(got, mp._gradient(xyz, 0.5), rtol=1e-5)


def test_float32_time_with_float64_position_matches_float64_time() -> None:
    """A narrower strongly typed time is promoted with the position, as before."""
    pot = gp.MonariEtAl2016BarPotential(
        R0=u.Q(8.0, "kpc"), v0=u.Q(220.0, "km/s"), units="galactic"
    )
    xyz = jnp.asarray([8.0, 1.0, 0.5])
    t32 = jnp.float32(2000.0)
    for func in (gp.gradient, gp.hessian, gp.density):
        got = func(pot, xyz, t32)
        want = func(pot, xyz, jnp.asarray(t32, dtype=jnp.float64))
        assert got.dtype == jnp.float64
        assert jnp.array_equal(got, want, equal_nan=True)
