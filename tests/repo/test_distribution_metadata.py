"""`pip install galax` installs the core portions and the astropy interop.

EXP, gala, galpy, matplotlib and numpyro stay optional, behind extras.
"""

import re
from importlib.metadata import PackageNotFoundError, metadata, requires

import pytest

# A requirement name runs until the first character that cannot appear in one,
# which is where its extras, version specifiers and markers begin. Splitting on
# ">" alone leaves the rest attached to every "<"-bounded requirement --
# `coordinax<0.25,>=0.24.1` parsed as `coordinax<0.25,` -- so a pin changing
# from `>` to `<` or `==` would break a lookup here rather than the dependency
# it is about.
_NAME = re.compile(r"[A-Za-z0-9._-]+")


def _required_names() -> set[str]:
    """Distribution names `galax` requires unconditionally, PEP 503 normalised."""
    return {
        re.sub(r"[-_.]+", "-", m[0]).lower()
        for r in (requires("galax") or [])
        if "extra ==" not in r
        for m in [_NAME.match(r)]
        if m
    }


def test_requirement_names_parse_to_bare_names() -> None:
    """The parser itself, since the checks below are mostly negative.

    `test_heavy_interop_stays_optional` asserts absence, which a parser that
    returned nothing useful would also satisfy. This pins the output to names.
    """
    names = _required_names()
    assert names, "no unconditional requirements parsed"
    unparsed = sorted(n for n in names if not _NAME.fullmatch(n))
    assert not unparsed, f"not bare distribution names: {unparsed}"


def test_astropy_interop_is_required_not_an_extra() -> None:
    """Demoting it would silently stop astropy conversions registering.

    A missing entry point produces no error at all, so this must be pinned by
    metadata as well as by behaviour.
    """
    assert "galax-interop-astropy" in _required_names()


@pytest.mark.parametrize(
    "name",
    [
        "galax-interop-expcode",
        "galax-interop-gala",
        "galax-interop-galpy",
        "galax-interop-matplotlib",
        "galax-interop-numpyro",
    ],
)
def test_heavy_interop_stays_optional(name: str) -> None:
    """EXP, gala, galpy, matplotlib and numpyro are extras, not required."""
    assert name not in _required_names()


@pytest.mark.parametrize(
    "extra",
    [
        "all",
        "interop-all",
        "interop-astropy",
        "interop-expcode",
        "interop-gala",
        "interop-galpy",
        "interop-numpyro",
        "plot-all",
        "plot-matplotlib",
    ],
)
def test_every_published_extra_still_exists(extra: str) -> None:
    """Removing an extra breaks `pip install galax[...]` for existing users."""
    provided = metadata("galax").get_all("Provides-Extra") or []
    assert extra in provided


# `df` joins this list when the root lists it directly, after its first release
# (see RELEASING.md).
@pytest.mark.parametrize(
    "portion",
    [
        "coordinates",
        "potential",
        "integrate",
        "orbits",
        "nbody",
        "streams",
        "dynamics",
        "actionangle",
    ],
)
def test_portion_is_required_not_an_extra(portion: str) -> None:
    """`pip install galax` must still bring every portion.

    Demoting one to an extra would leave `import galax.<portion>` failing on a
    default install, with nothing in the metadata to say why.
    """
    assert f"galax-{portion}" in _required_names()


def test_no_distribution_depends_on_the_root() -> None:
    """Phase 2's end state, and the one claim nothing else checks.

    Every portion and interop must depend on the portions it uses, never on
    `galax` itself. A single `galax` requirement anywhere here recreates the
    `galax` <-> `galax.interop.astropy` cycle that phase 2 dissolved, and
    metadata is the only place that shows it -- the install shapes would still
    pass, because the root resolves fine.

    Skips a distribution that is not installed, so this holds on a bare install
    as well as under `--all-extras`.
    """
    offenders = {}
    for dist in (
        "galax.actionangle",
        "galax.coordinates",
        "galax.potential",
        "galax.df",
        "galax.dynamics",
        "galax.integrate",
        "galax.orbits",
        "galax.nbody",
        "galax.streams",
        "galax.interop.astropy",
        "galax.interop.expcode",
        "galax.interop.gala",
        "galax.interop.galpy",
        "galax.interop.matplotlib",
        "galax.interop.numpyro",
    ):
        try:
            reqs = requires(dist) or []
        except PackageNotFoundError:
            continue
        named = {
            r.split(";")[0]
            .split(">")[0]
            .split("[")[0]
            .strip()
            .lower()
            .replace("_", "-")
            for r in reqs
        }
        if "galax" in named:
            offenders[dist] = sorted(n for n in named if n.startswith("galax"))
    assert not offenders, f"these depend on the root distribution: {offenders}"
