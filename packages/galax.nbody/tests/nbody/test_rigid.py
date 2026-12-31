"""Tests for `galax.nbody.RigidBodyField` and `galax.nbody.ChandrasekharFriction`."""

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import coordinax as cx
import unxt as u

import galax.coordinates as gc
import galax.integrate as gi
import galax.nbody as gn
import galax.orbits as go
import galax.orbits.dynamical_friction as df
import galax.potential as gp

MW = gp.HernquistPotential(m_tot=1e12, r_s=20, units="galactic")
LMC = gp.HernquistPotential(m_tot=1e11, r_s=5, units="galactic")
SGR = gp.PlummerPotential(m_tot=1e9, r_s=1.5, units="galactic")
G = float(u.ustrip("kpc3 / (Msun Myr2)", MW.constants["G"]))
SIGMA = float(u.ustrip("kpc/Myr", u.Q(120, "km/s")))

Q = jnp.array([[0.0, 0, 0], [-0.6, -41.3, -27.1], [17.9, 2.6, -6.6]])
P = jnp.array([[0.0, 0, 0], [-0.065, -0.219, 0.211], [0.245, -0.030, 0.218]])


def friction(target="lmc", source="mw", **kw):
    kw = {"mass": 1e11, "coulomb_log": 3.0, "velocity_dispersion": SIGMA} | kw
    return gn.ChandrasekharFriction(target, source, **kw)


def tango(**kw):
    """Return the coupling of Vasiliev, Belokurov & Erkal (2021)."""
    return gn.RigidBodyField(
        {"mw": MW, "lmc": LMC, "sgr": SGR},
        feels={"mw": ("lmc",), "lmc": ("mw",), "sgr": ("mw", "lmc")},
        **kw,
    )


# ---------------------------------------------------------------------------
# Construction


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"feels": {"mw": ("lmc", "x"), "lmc": ()}}, "unknown body 'x'"),
        ({"feels": {"x": ("mw",)}}, "unknown body 'x'"),
        ({"feels": {"mw": ("lmc",)}}, r"leaves out \['lmc'\]"),
        ({"feels": {}}, r"leaves out \['mw', 'lmc'\]"),
        ({"feels": {"mw": ("mw",), "lmc": ()}}, "cannot feel itself"),
        ({"feels": {"lmc": ("mw", "mw"), "mw": ()}}, "listed twice"),
        ({"forces": (friction(target="x"),)}, "unknown body 'x'"),
        ({"forces": (friction(source="x"),)}, "unknown body 'x'"),
        ({"forces": (friction(target="mw"),)}, "must differ"),
    ],
)
def test_bad_names_raise(kw, match):
    with pytest.raises(ValueError, match=match):
        gn.RigidBodyField({"mw": MW, "lmc": LMC}, **kw)


def test_bad_bodies_raise():
    with pytest.raises(ValueError, match="at least one body"):
        gn.RigidBodyField({})
    other = gp.HernquistPotential(m_tot=1e12, r_s=20, units="solarsystem")
    with pytest.raises(ValueError, match="one unit system"):
        gn.RigidBodyField({"mw": MW, "x": other})


def test_batched_state_raises():
    # Rows are bodies, so a (B, N, 3) batch would mix bodies across rows.
    # B = N here, so only the guard catches it.
    q, p = jnp.stack([Q, Q, Q]), jnp.stack([P, P, P])
    with pytest.raises(ValueError, match="use jax.vmap"):
        tango()(0.0, (q, p))


def test_coupling_is_stored_as_indices():
    """`feels` is stored aligned with `names`; the default is all pairs."""
    field = gn.RigidBodyField({"mw": MW, "lmc": LMC, "sgr": SGR})
    assert field.feels == ((1, 2), (0, 2), (0, 1))
    assert tango().feels == ((1,), (0,), (0, 1))
    # `name: ()` is a body that feels no gravity.
    field = gn.RigidBodyField({"mw": MW, "lmc": LMC}, feels={"mw": (), "lmc": ()})
    assert field.feels == ((), ())


# ---------------------------------------------------------------------------
# Equations of motion


def test_gravity_matches_the_potentials():
    """Each body feels the chosen bodies' gradients at its own centre."""
    v, a = tango()(0.0, (Q, P))
    grad = lambda pot, x: gp.gradient(pot, x, 0.0)
    np.testing.assert_array_equal(v, P)
    np.testing.assert_allclose(a[0], -grad(LMC, Q[0] - Q[1]), rtol=1e-14)
    np.testing.assert_allclose(a[1], -grad(MW, Q[1] - Q[0]), rtol=1e-14)
    expect = -grad(MW, Q[2] - Q[0]) - grad(LMC, Q[2] - Q[1])
    np.testing.assert_allclose(a[2], expect, rtol=1e-14)


def test_two_kepler_bodies_conserve_momentum():
    """For point masses with all-pairs coupling, sum(m a) = 0."""
    m = jnp.array([3e11, 1e10])
    pots = {
        f"b{i}": gp.KeplerPotential(m_tot=mi, units="galactic")
        for i, mi in enumerate(m)
    }
    _, a = gn.RigidBodyField(pots)(0.0, (Q[:2], P[:2]))
    np.testing.assert_allclose(
        m @ a, 0.0, atol=1e-12 * float(m[0] * jnp.abs(a[0]).max())
    )


class Push(eqx.Module):
    """A user's own force: a constant times the separation from the source."""

    target: str = eqx.field(static=True)
    source: str = eqx.field(static=True)
    k: float

    def acceleration(self, t, dx, dv, potential, /):
        del t, dv, potential
        return self.k * dx


def test_a_custom_force_is_added():
    """Any module with `target`, `source` and `acceleration` is a force."""
    _, a0 = tango()(0.0, (Q, P))
    _, a1 = tango(forces=(Push("sgr", "lmc", 1e-4),))(0.0, (Q, P))
    np.testing.assert_allclose(a1[2] - a0[2], 1e-4 * (Q[2] - Q[1]), rtol=1e-12)
    np.testing.assert_array_equal(a1[:2], a0[:2])


def test_friction_term_matches_chandrasekhar():
    """The friction adds `chandrasekhar` with the host's density at the satellite."""
    b_min = 2.0
    fric = friction(
        mass=u.Q(1e11, "Msun"),
        coulomb_log=eqx.Partial(df.sqrt_log_ratio, b_min=b_min),
        velocity_dispersion=eqx.Partial(
            df.zentner_bullock2003_sigma, r_s=20.0, v_max=0.2
        ),
    )
    # The host is off the origin and moving, so only relative vectors pass.
    q = Q + jnp.array([5.0, -3.0, 2.0])
    p = P + jnp.array([0.1, 0.05, -0.02])
    _, a0 = tango()(1.0, (q, p))
    _, a1 = tango(forces=(fric,))(1.0, (q, p))
    dx, dv = q[1] - q[0], p[1] - p[0]
    r = jnp.linalg.vector_norm(dx)
    expect = df.chandrasekhar(
        dv,
        mass=1e11,
        density=gp.density(MW, dx, 1.0),
        sigma=df.zentner_bullock2003_sigma(r, 20.0, 0.2),
        coulomb_log=df.sqrt_log_ratio(r, b_min),
        G=G,
    )
    np.testing.assert_allclose(a1[1] - a0[1], expect, rtol=1e-12)
    np.testing.assert_array_equal(a1[jnp.array([0, 2])], a0[jnp.array([0, 2])])
    # The friction opposes the relative velocity.
    assert jnp.dot(a1[1] - a0[1], dv) < 0


def test_time_dependent_mass_parameter():
    """A `gp.params` mass is evaluated at the field's time."""
    m = gp.params.PiecewiseConstant(
        edges=u.Q([-3.0, -1.0, 0.0], "Gyr"),
        values=u.Q([4e10, 1e10], "Msun"),
    )
    field = tango(forces=(friction("sgr", "mw", mass=m),))
    base = tango()
    drag = lambda t: field(t, (Q, P))[1][2] - base(t, (Q, P))[1][2]
    np.testing.assert_allclose(drag(-2000.0), 4 * drag(-500.0), rtol=1e-12)


def test_quantity_inputs_match_arrays():
    field = tango(forces=(friction(velocity_dispersion=u.Q(120, "km/s")),))
    qp_q = (u.Q(Q, "kpc"), u.Q(P, "kpc/Myr"))
    for x, y in zip(field(0.0, qp_q), field(0.0, (Q, P)), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-14)


def test_derivatives_keep_each_state_dtype():
    """dq/dt has the dtype of q and dp/dt that of p, also when they differ."""
    v, a = tango(forces=(friction(),))(0.0, (Q, P.astype(jnp.float32)))
    assert v.dtype == jnp.float64
    assert a.dtype == jnp.float32


@pytest.mark.parametrize(
    ("dv", "x"),
    [
        (jnp.zeros(3), Q[1]),  # zero relative velocity
        (P[1], Q[1] * 1e-3),  # separation below b_min
    ],
)
def test_edge_cases_have_finite_gradients(dv, x):
    fric = friction(coulomb_log=eqx.Partial(df.sqrt_log_ratio, b_min=2.0))
    field = gn.RigidBodyField({"mw": MW, "lmc": LMC}, forces=(fric,))

    def acc(x, dv):
        q = jnp.stack([jnp.zeros(3), x])
        p = jnp.stack([jnp.zeros(3), dv])
        return field(0.0, (q, p))[1][1]

    for jac in (jax.jacfwd, jax.jacrev):
        jx, jv = jac(acc, argnums=(0, 1))(x, dv)
        assert jnp.all(jnp.isfinite(jx))
        assert jnp.all(jnp.isfinite(jv))


# ---------------------------------------------------------------------------
# Solving

W0 = {
    "mw": (u.Q([0.0, 0, 0], "kpc"), u.Q([0.0, 0, 0], "km/s")),
    "lmc": (u.Q(Q[1], "kpc"), u.Q(P[1], "kpc/Myr")),
}


def test_solution_is_body_first():
    """``ys`` is ``(body, time, 3)``, also when there are as many times as bodies."""
    field = gn.RigidBodyField({"mw": MW, "lmc": LMC}, forces=(friction(),))
    solver = go.OrbitSolver()
    soln = solver.solve(field, (Q[:2], P[:2]), 0.0, -1000.0, saveat=[0.0, -1000.0])
    assert soln.ys[0].shape == (2, 2, 3)
    np.testing.assert_allclose(soln.ys[0][:, 0], Q[:2], rtol=1e-12, atol=1e-12)
    last = solver.solve(field, (Q[:2], P[:2]), 0.0, -1000.0).ys[0][:, -1]
    np.testing.assert_allclose(soln.ys[0][:, -1], last, rtol=1e-10)


def test_mapping_inputs_with_their_own_time():
    """A body's coordinate may carry a time, which must be the start time."""
    field = tango()
    at = lambda t: {
        n: gc.PhaseSpaceCoordinate(
            q=u.Q(Q[i], "kpc"), p=u.Q(P[i], "kpc/Myr"), t=u.Q(t, "Gyr")
        )
        for i, n in enumerate(field.names)
    }
    t0, (q, p) = eqx.filter_jit(field.parse_inputs)(u.Q(-1.0, "Gyr"), at(-1.0))
    assert t0 == -1000.0
    np.testing.assert_allclose(q, Q, rtol=1e-14)
    np.testing.assert_allclose(p, P, rtol=1e-14)
    with pytest.raises(eqx.EquinoxRuntimeError, match="isn't the start time"):
        eqx.filter_jit(field.parse_inputs)(u.Q(-1.0, "Gyr"), at(0.0))


def test_mapping_inputs_match_stacked():
    field = gn.RigidBodyField({"mw": MW, "lmc": LMC}, forces=(friction(),))
    a = gi.solve(gi.IVP(field, W0, u.Q(0, "Gyr"), u.Q(-1, "Gyr")))
    b = gi.solve(gi.IVP(field, (Q[:2], P[:2]), 0.0, -1000.0))
    np.testing.assert_allclose(a.ys[0], b.ys[0], rtol=1e-12)
    psp = {k: gc.PhaseSpacePosition(q=q, p=p) for k, (q, p) in W0.items()}
    arr = {"mw": (Q[0], P[0]), "lmc": (Q[1], P[1])}
    vec = {
        k: (cx.vecs.CartesianPos3D.from_(q), cx.vecs.CartesianVel3D.from_(p))
        for k, (q, p) in W0.items()
    }
    for w0 in (psp, arr, vec):
        q, p = field.parse_inputs(0.0, w0)[1]
        np.testing.assert_allclose(q, Q[:2], rtol=1e-14)
        np.testing.assert_allclose(p, P[:2], rtol=1e-14)
    with pytest.raises(ValueError, match="the bodies are"):
        field.parse_inputs(0.0, {"mw": W0["mw"]})


def _final_lmc(mass, b_min, v0, *, adjoint):
    fric = friction(mass=mass, coulomb_log=eqx.Partial(df.log_ratio, b_min=b_min))
    field = gn.RigidBodyField({"mw": MW, "lmc": LMC}, forces=(fric,))
    p = P[:2].at[1].set(v0)
    solver = go.OrbitSolver(adjoint=adjoint)
    return solver.solve(field, (Q[:2], p), 0.0, -2000.0).ys[0][1, -1]  # LMC, last


@pytest.mark.parametrize(
    "adjoint", [dfx.ForwardMode(), dfx.RecursiveCheckpointAdjoint()]
)
def test_gradients_match_finite_differences(adjoint):
    """d(final LMC position) / d(mass, b_min, v0), forward and reverse mode."""
    args = (1.5e11, 4.0, P[1])
    jac = jax.jacfwd if isinstance(adjoint, dfx.ForwardMode) else jax.jacrev
    grads = jac(_final_lmc, argnums=(0, 1, 2))(*args, adjoint=adjoint)
    f = lambda *a: _final_lmc(*a, adjoint=adjoint)
    for i, h in enumerate((1e8, 1e-3, 1e-6)):
        if i == 2:  # one velocity component is enough
            e = jnp.zeros(3).at[0].set(h)
            fd = (f(*args[:2], args[2] + e) - f(*args[:2], args[2] - e)) / (2 * h)
            got = grads[2][:, 0]
        else:
            up = list(args)
            dn = list(args)
            up[i] = up[i] + h
            dn[i] = dn[i] - h
            fd = (f(*up) - f(*dn)) / (2 * h)
            got = grads[i]
        np.testing.assert_allclose(
            got, fd, rtol=1e-4, atol=1e-6 * float(jnp.abs(fd).max())
        )


def test_vmap_over_mass_matches_loop():
    masses = jnp.array([5e10, 1.5e11, 2.5e11])
    f = lambda m: _final_lmc(m, 4.0, P[1], adjoint=dfx.ForwardMode())
    looped = jnp.stack([f(m) for m in masses])
    np.testing.assert_allclose(jax.vmap(f)(masses), looped, rtol=1e-12)
