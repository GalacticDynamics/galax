"""The ellipsoidal solve against galpy's triaxial potentials, run live.

galpy is optional: the tests skip without it, and no galpy value is stored.
Both sides work in units with G = 1 (galax: kpc, Msun, Myr and a G of 1 in
those units; galpy: its natural units, with lengths in kpc). The galpy
amplitude is set by matching the densities at one point, so the comparison
checks the shape of the density and its potential, not the two libraries'
mass conventions. galpy is run with ``glorder=400``: at its default of 50 its
own quadrature error, up to 4e-5 in the gradient here, would hide galax's.
"""

import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
from ..optional_deps import OptDeps

pytestmark = pytest.mark.skipif(not OptDeps.GALPY.installed, reason="requires galpy")

G = "galactic"
CONSTANTS = {"G": u.Q(1.0, "kpc3 / (Msun Myr2)")}
A = 2.0  # scale radius, kpc
# Oblate-triaxial, oblate, prolate, and ratios above 1.
RATIOS = [(0.5, 0.3), (1.0, 0.6), (0.6, 0.6), (1.5, 1.2)]


def _points() -> np.ndarray:
    """On the axes and in random directions, from 0.01 to 100 scale radii."""
    rng = np.random.default_rng(0)
    d = rng.normal(size=(16, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    xyz = d * (np.geomspace(0.01, 100, 16) * A)[:, None]
    axes = A * np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.01, 0, 0], [100, 0, 0]])
    return np.concat([xyz, axes])


def _solved(density: type, q1: float, q2: float, **params: float) -> gp.SolvedPotential:
    src = gp.TransformedDensity(density(**params, units=G), gp.ops.Stretch(q1, q2))
    return gp.solve(src, gp.solvers.EllipsoidalQuadrature(), constants=CONSTANTS)


def _galpy(name: str, q1: float, q2: float, **kw: float) -> object:
    from galpy import potential as gpp  # optional

    return getattr(gpp, name)(b=q1, c=q2, glorder=400, **kw)


# (galax potential from (q1, q2), galpy potential from (q1, q2), up to a constant)
MODELS = {
    "TriaxialNFW": (
        lambda q1, q2: _solved(gp.NFWDensity, q1, q2, m=1.0, r_s=A),
        lambda q1, q2: _galpy("TriaxialNFWPotential", q1, q2, a=A),
        False,
    ),
    "TriaxialHernquist": (
        lambda q1, q2: _solved(gp.HernquistDensity, q1, q2, m_tot=1.0, r_s=A),
        lambda q1, q2: _galpy("TriaxialHernquistPotential", q1, q2, a=A),
        False,
    ),
    # galpy's Psi diverges logarithmically at the centre, and its quadrature
    # error there is the same at every position: a constant.
    "TriaxialJaffe": (
        lambda q1, q2: _solved(gp.JaffeDensity, q1, q2, m_tot=1.0, r_s=A),
        lambda q1, q2: _galpy("TriaxialJaffePotential", q1, q2, a=A),
        True,
    ),
    # galpy's Psi for an inner slope of 0.5 differs from Phi -> 0 by a constant.
    "TwoPowerTriaxial": (
        lambda q1, q2: _solved(
            gp.ZhaoDensity, q1, q2, m=1.0, r_s=A, alpha=1.0, beta=3.5, gamma=0.5
        ),
        lambda q1, q2: _galpy(
            "TwoPowerTriaxialPotential", q1, q2, a=A, alpha=0.5, beta=3.5
        ),
        True,
    ),
    "TriaxialGaussian": (
        lambda q1, q2: _solved(gp.GaussianDensity, q1, q2, m_tot=1.0, r_s=A),
        lambda q1, q2: _galpy("TriaxialGaussianPotential", q1, q2, sigma=A),
        False,
    ),
    # The specific classes.
    "TriaxialNFWPotential": (
        lambda q1, q2: gp.TriaxialNFWPotential(
            m=1.0, r_s=A, q1=q1, q2=q2, units=G, constants=CONSTANTS
        ),
        lambda q1, q2: _galpy("TriaxialNFWPotential", q1, q2, a=A),
        False,
    ),
    "TriaxialGaussianPotential": (
        lambda q1, q2: gp.TriaxialGaussianPotential(
            m_tot=1.0, r_s=A, q1=q1, q2=q2, units=G, constants=CONSTANTS
        ),
        lambda q1, q2: _galpy("TriaxialGaussianPotential", q1, q2, sigma=A),
        False,
    ),
}


def _galpy_values(pot: object, xyz: np.ndarray) -> tuple[np.ndarray, ...]:
    """Galpy's potential, Cartesian gradient and density at ``xyz``."""
    from galpy import potential as gpp  # optional

    R, z = np.hypot(xyz[:, 0], xyz[:, 1]), xyz[:, 2]
    phi = np.arctan2(xyz[:, 1], xyz[:, 0])

    def ev(f: object) -> np.ndarray:
        return np.asarray(
            [f(pot, R[i], z[i], phi=phi[i], quantity=False) for i in range(len(R))]
        )

    pot_ = ev(gpp.evaluatePotentials)
    FR, Fz, tau = (
        ev(gpp.evaluateRforces),
        ev(gpp.evaluatezforces),
        ev(gpp.evaluatephitorques),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        dphi = np.where(R > 0, tau / R, 0.0)  # no torque on the z axis
    grad = -np.stack(
        [
            np.cos(phi) * FR - np.sin(phi) * dphi,
            np.sin(phi) * FR + np.cos(phi) * dphi,
            Fz,
        ],
        axis=-1,
    )
    return pot_, grad, ev(gpp.evaluateDensities)


@pytest.mark.parametrize("ratios", RATIOS, ids=str)
@pytest.mark.parametrize("model", list(MODELS))
def test_matches_galpy(model: str, ratios: tuple[float, float]) -> None:
    """Potential, gradient and density agree with galpy.

    The bounds are 2x or more over the largest error in this sample. The
    gradient's is set by galpy's plain 400-node rule at 100 scale radii, where
    galax's graded rule is good to about 1e-13.
    """
    make_galax, make_galpy, up_to_constant = MODELS[model]
    pot, ref = make_galax(*ratios), make_galpy(*ratios)
    xyz = _points()

    phi_r, grad_r, dens_r = _galpy_values(ref, xyz)
    dens = np.asarray(pot.density(jnp.asarray(xyz), 0.0))
    amp = dens[0] / dens_r[0]
    phi_r, grad_r, dens_r = amp * phi_r, amp * grad_r, amp * dens_r

    keep = dens_r > np.finfo(float).tiny  # the Gaussian's underflows far out
    # A Gaussian's exponent reaches about 700 before it underflows, so its
    # rounding gives relative errors up to about 1e-13 there.
    np.testing.assert_allclose(dens[keep], dens_r[keep], rtol=2e-13)

    phi = np.asarray(pot.potential(jnp.asarray(xyz), 0.0))
    if up_to_constant:
        diff = phi - phi_r
        assert np.ptp(diff) < 5e-11 * np.max(np.abs(phi_r))
    else:
        np.testing.assert_allclose(phi, phi_r, rtol=5e-12)

    grad = np.asarray(pot.gradient(jnp.asarray(xyz), 0.0))
    err = np.linalg.norm(grad - grad_r, axis=-1) / np.linalg.norm(grad_r, axis=-1)
    assert np.max(err) < 2e-9, np.max(err)
