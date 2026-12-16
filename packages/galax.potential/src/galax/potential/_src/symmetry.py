"""Symmetry vocabulary for potentials."""

__all__ = ["SpatialSymmetry", "TimeSymmetry"]

import enum
import functools as ft
import operator

from collections.abc import Iterable
from typing import Any, Final


class SpatialSymmetry(enum.StrEnum):
    """The symmetry a potential or density asserts about itself.

    A potential or density declares its symmetry so that callers can tell what
    an input is allowed to leave unspecified. For example, a
    `coordinax.vecs.RadialPos` is only a well-defined position for a
    `SpatialSymmetry.SPHERICAL` mass model: turning a radius into a 3D position
    otherwise requires choosing a direction.

    Being a `enum.StrEnum`, the members compare equal to, and may be passed as,
    their plain string values. Prefer the members: a misspelled member fails in
    your editor and type checker, while a misspelled string fails only when it is
    converted.

    Examples
    --------
    >>> import galax.potential as gp

    >>> gp.SpatialSymmetry.SPHERICAL
    <SpatialSymmetry.SPHERICAL: 'spherical'>

    >>> gp.SpatialSymmetry("spherical") is gp.SpatialSymmetry.SPHERICAL
    True

    >>> gp.SpatialSymmetry.SPHERICAL == "spherical"
    True

    `None` is an alias for `SpatialSymmetry.NONE`:

    >>> gp.SpatialSymmetry(None) is gp.SpatialSymmetry.NONE
    True

    An unknown string is an error naming the valid values. Note that
    "axisymmetric" is not one of them (see the notes below):

    >>> try:
    ...     gp.SpatialSymmetry("axisymmetric")
    ... except ValueError as e:
    ...     print(e)
    Unknown symmetry 'axisymmetric'. Use one of ('none', 'spherical',
    'zrotation', 'zrotation_zreflection', 'plane_reflection', 'zreflection') or
    None.

    Notes
    -----
    **Why no "axisymmetric".** Elsewhere, "axisymmetric" often means
    invariance under z-rotation *and* the three plane reflections, which is
    `SpatialSymmetry.PLANE_REFLECTION` here, not `SpatialSymmetry.ZROTATION`. To avoid
    that ambiguity, this vocabulary spells z-rotation and z-reflection out
    as separate members instead of using the word.

    **Future.** These are composable bits (z-rotation, z-reflection, and the
    three plane reflections are independent), so this is expected to become a
    flag type (`enum.Flag`), at which point the members here become
    combinations rather than distinct values. Tracked at
    [GalacticDynamics/galax#189](https://github.com/GalacticDynamics/galax/issues/189)
    and [#854](https://github.com/GalacticDynamics/galax/issues/854).

    """

    NONE = "none"
    """No symmetry is asserted."""

    SPHERICAL = "spherical"
    """Invariant under any rotation."""

    ZROTATION = "zrotation"
    """Invariant under rotation about z. Says nothing about ``z -> -z``."""

    ZROTATION_ZREFLECTION = "zrotation_zreflection"
    """`ZROTATION`, plus invariance under ``z -> -z``."""

    PLANE_REFLECTION = "plane_reflection"
    """Invariant under reflection about all three principal planes."""

    ZREFLECTION = "zreflection"
    """Invariant under ``z -> -z``. Says nothing about rotations or the x and y
    reflections."""

    @classmethod
    def _missing_(cls, value: object) -> "SpatialSymmetry":
        """Accept `None` as an alias for `NONE`, and name the valid values.

        The likely guesses -- ``"axisymmetric"``, ``"triaxial"`` -- are not
        this vocabulary's words; see the note above.
        """
        if value is None:
            return cls.NONE
        names = tuple(s.value for s in cls)
        msg = f"Unknown symmetry {value!r}. Use one of {names} or None."
        raise ValueError(msg)


class TimeSymmetry(enum.StrEnum):
    r"""The symmetry in time a potential or density asserts about itself.

    It is read from types only: the types of the parameters, of the parts of a
    composite, and of the operators of a transform. It is never inferred from
    values, such as a pattern speed that happens to be zero. When the types
    can't prove a symmetry, the answer is `TimeSymmetry.NONE`, so the cost of a
    miss is an error asking for a time, never a wrong answer.

    A call that passes no time is allowed only for a `TimeSymmetry.STATIC`
    model, which is then evaluated at $t = 0$.

    Spatial symmetry
    ([`SpatialSymmetry`][galax.potential.SpatialSymmetry]) is instantaneous, and
    the two are independent: a rotating bar is symmetric under $z \to -z$ at
    every moment.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    A potential whose parameters are all constant is static:

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"),
    ...                             units="galactic")
    >>> pot.time_symmetry
    <TimeSymmetry.STATIC: 'static'>

    so it may be called without a time:

    >>> pot.potential(u.Q([8.0, 0.0, 0.0], "kpc"), None)
    Q(-0.34603863, 'kpc2 / Myr2')

    A parameter that depends on time makes it `TimeSymmetry.NONE`:

    >>> mass = gp.params.Linear(slope=u.Q(1e9, "Msun/Gyr"),
    ...                         point_value=u.Q(1e12, "Msun"))
    >>> pot = gp.HernquistPotential(m_tot=mass, r_s=u.Q(5, "kpc"),
    ...                             units="galactic")
    >>> pot.time_symmetry
    <TimeSymmetry.NONE: 'none'>

    and then a time is required:

    >>> try:
    ...     pot.potential(u.Q([8.0, 0.0, 0.0], "kpc"), None)
    ... except TypeError as e:
    ...     print(e)
    HernquistPotential declares time symmetry 'none'; a call without a time
    needs 'static'. Pass the time t.

    """

    NONE = "none"
    """No time symmetry is asserted."""

    STATIC = "static"
    """Does not depend on time. This also makes it symmetric under time
    reversal."""

    ZROTATING = "zrotating"
    r"""Static in a frame that rotates about z at a constant rate, so the Jacobi
    energy $E - \Omega L_z$ is conserved."""


# The independent invariances behind each member, so that symmetries can be
# combined: a sum of potentials keeps only the invariances its terms share. A
# z-rotation invariant potential is a function of (R, z), so it is also
# invariant under x -> -x and y -> -y. This is the bookkeeping a flag type
# (see the note on `SpatialSymmetry`) would do for us.
_INVARIANCES: Final[dict[SpatialSymmetry, frozenset[str]]] = {
    SpatialSymmetry.NONE: frozenset(),
    SpatialSymmetry.SPHERICAL: frozenset(
        {"rotation", "z_rotation", "x_reflection", "y_reflection", "z_reflection"}
    ),
    SpatialSymmetry.ZROTATION: frozenset(
        {"z_rotation", "x_reflection", "y_reflection"}
    ),
    SpatialSymmetry.ZROTATION_ZREFLECTION: frozenset(
        {"z_rotation", "x_reflection", "y_reflection", "z_reflection"}
    ),
    SpatialSymmetry.PLANE_REFLECTION: frozenset(
        {"x_reflection", "y_reflection", "z_reflection"}
    ),
    SpatialSymmetry.ZREFLECTION: frozenset({"z_reflection"}),
}


def invariances(symmetry: SpatialSymmetry | str | None, /) -> frozenset[str]:
    """Return the invariances a symmetry asserts.

    >>> from galax.potential._src.symmetry import invariances
    >>> sorted(invariances("plane_reflection"))
    ['x_reflection', 'y_reflection', 'z_reflection']

    """
    return _INVARIANCES[SpatialSymmetry(symmetry)]  # type: ignore[arg-type]


def from_invariances(invs: Iterable[str], /) -> SpatialSymmetry:
    """Return the strongest member asserting no more than ``invs``.

    >>> from galax.potential._src.symmetry import from_invariances
    >>> from_invariances({"z_rotation", "x_reflection", "y_reflection"})
    <SpatialSymmetry.ZROTATION: 'zrotation'>

    Invariances no member captures are dropped:

    >>> from_invariances({"x_reflection", "y_reflection"})
    <SpatialSymmetry.NONE: 'none'>

    """
    invs = frozenset(invs)
    return max(
        (s for s, i in _INVARIANCES.items() if i <= invs),
        key=lambda s: len(_INVARIANCES[s]),
    )


def common_symmetry(
    symmetries: Iterable[SpatialSymmetry | str | None], /
) -> SpatialSymmetry:
    """Return the symmetry all of ``symmetries`` share, e.g. their sum's.

    An empty collection is `SpatialSymmetry.SPHERICAL`, the symmetry of zero.

    >>> from galax.potential._src.symmetry import common_symmetry
    >>> common_symmetry(["spherical", "zrotation_zreflection"])
    <SpatialSymmetry.ZROTATION_ZREFLECTION: 'zrotation_zreflection'>

    >>> common_symmetry(["zrotation", "plane_reflection"])
    <SpatialSymmetry.NONE: 'none'>

    """
    return from_invariances(
        ft.reduce(
            operator.and_,
            map(invariances, symmetries),
            _INVARIANCES[SpatialSymmetry.SPHERICAL],
        )
    )


def common_time_symmetry(models: Iterable[Any], /) -> TimeSymmetry:
    """Return the time symmetry of a sum of ``models``.

    The sum is `TimeSymmetry.STATIC` when every part is. It is
    `TimeSymmetry.ZROTATING` when exactly one part is, and every other part is
    static and invariant under rotation about z, e.g. a rotating bar plus an
    axisymmetric disk and a spherical halo. Anything else is
    `TimeSymmetry.NONE`, including two rotating parts, since their pattern
    speeds are values and can't be compared by type. An empty sum is static.

    >>> import unxt as u
    >>> import galax.potential as gp
    >>> from galax.potential._src.symmetry import common_time_symmetry

    >>> halo = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"),
    ...                              units="galactic")
    >>> common_time_symmetry([halo, halo])
    <TimeSymmetry.STATIC: 'static'>

    """
    pairs = [(m.time_symmetry, m) for m in models]
    others = [(ts, m) for ts, m in pairs if ts is not TimeSymmetry.ZROTATING]
    n_rotating = len(pairs) - len(others)
    if any(ts is not TimeSymmetry.STATIC for ts, _ in others):
        return TimeSymmetry.NONE
    if n_rotating == 0:
        return TimeSymmetry.STATIC
    if n_rotating == 1 and all(
        "z_rotation" in invariances(m.spatial_symmetry) for _, m in others
    ):
        return TimeSymmetry.ZROTATING
    return TimeSymmetry.NONE
