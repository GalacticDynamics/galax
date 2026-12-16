"""`galax.dynamics` reaches the stream code only through `gd.streams`."""

import galax.dynamics as gd
import galax.streams as gs

REMOVED = (
    "cluster",
    "mockstream",
    "MockStream",
    "MockStreamArm",
    "MockStreamGenerator",
    "AbstractStreamDF",
    "FardalStreamDF",
    "ChenStreamDF",
    "lagrange_points",
    "tidal_radius",
)


def test_streams_is_the_streams_package() -> None:
    assert gd.streams is gs
    assert "streams" in gd.__all__


def test_old_stream_names_are_gone() -> None:
    for name in REMOVED:
        assert not hasattr(gd, name), name
        assert name not in gd.__all__, name


def test_experimental_keeps_only_orbit_names() -> None:
    for name in ("SpraySimulator", "Fardal2015DF", "StreamSimulator", "Uniform"):
        assert not hasattr(gd.experimental, name), name
