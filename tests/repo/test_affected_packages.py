"""CI tests every package a change can affect, and says so from the metadata.

A package the selector misses fails nothing on the pull request: its tests just
do not run until the change is on `main`.
"""

import importlib.util
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]

_spec = importlib.util.spec_from_file_location(
    "affected_packages", ROOT / ".github" / "scripts" / "affected_packages.py"
)
assert _spec is not None
assert _spec.loader is not None
sel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sel)

NEEDS = sel.needs()
_IMPORT = re.compile(
    r"^\s*(?:>>> |\.\.\. )?(?:from|import) galax(?:\.| import )([\w.]+)", re.MULTILINE
)


def select(*paths: str) -> set[str]:
    return set(sel.select(paths, NEEDS))


# --- This repository ---


def test_streams_does_not_select_potential() -> None:
    got = select("packages/galax.streams/src/galax/streams/__init__.py")
    assert {"galax.streams", "galax.dynamics"} <= got
    assert "galax.potential" not in got


def test_potential_selects_every_package_above_it() -> None:
    above = {n for n in NEEDS if "galax.potential" in NEEDS[n]}
    assert {"galax.streams", "galax.dynamics", "galax.interop.gala"} <= above
    assert select("packages/galax.potential/pyproject.toml") == above


@pytest.mark.parametrize("package", NEEDS)
def test_metadata_covers_every_import(package: str) -> None:
    """An undeclared import is an edge the selector cannot see."""
    imported = {
        name
        for f in (ROOT / "packages" / package).rglob("*")
        if f.suffix in {".py", ".md"}
        for module in _IMPORT.findall(f.read_text(encoding="utf-8"))
        for name in NEEDS
        if f"galax.{module}.".startswith(f"{name}.")
    }
    assert imported <= NEEDS[package]


@pytest.mark.parametrize(
    "path",
    [
        "uv.lock",
        "conftest.py",
        "pyproject.toml",
        ".github/workflows/ci.yml",
        ".github/scripts/affected_packages.py",
        "new_file.toml",
        # A package that is gone: its files are deleted, its metadata too.
        "packages/galax.deleted/src/galax/deleted/__init__.py",
        "packages/loose_file.md",
    ],
)
def test_anything_shared_or_unknown_selects_everything(path: str) -> None:
    assert select("docs/index.md", path) == set(NEEDS)


def test_docs_and_cross_package_tests_select_no_package() -> None:
    assert select("docs/index.md", "tests/repo/test_x.py", "README.md") == set()


@pytest.mark.parametrize("path", sel.NO_PACKAGE)
def test_no_exempt_path_is_stale(path: str) -> None:
    assert (ROOT / path).exists()


# --- The rules, on a made-up set of packages ---


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """`top` -> `mid` -> `low`; `mid`'s tests use `plug`, which is built on it."""
    for name, toml in {
        "low": "",
        "side": "",
        "mid": "dependencies = ['low>=1']\n[dependency-groups]\ntest = ['plug']",
        "top": "dependencies = ['mid[extra]; python_version > \"3\"']",
        "plug": "dependencies = ['top', 'side']\n"
        "[project.entry-points.'low.interop']\nplug = 'plug'",
        "tester": "[dependency-groups]\n"
        "test = [{include-group = 'more'}]\nmore = ['top']",
    }.items():
        d = tmp_path / "packages" / name
        d.mkdir(parents=True)
        (d / "pyproject.toml").write_text(f"[project]\nname = '{name}'\n{toml}\n")
        (d / "module.py").write_text(f"# {name}, long enough for git to see a rename\n")
    return tmp_path


@pytest.mark.parametrize(
    ("changed", "selected"),
    [
        ("low", {"low", "mid", "top", "plug", "tester"}),
        ("mid", {"mid", "top", "plug", "tester"}),
        # `mid`'s tests use `plug`, which needs `top`, but `top` is above `mid`.
        ("top", {"top", "plug", "tester"}),
        ("side", {"side", "plug"}),
        # `low` loads it as a plug-in, `mid` asks for it in its test group.
        ("plug", {"plug", "low", "mid"}),
        ("tester", {"tester"}),
    ],
)
def test_rules(repo: Path, changed: str, selected: set[str]) -> None:
    assert set(sel.select([f"packages/{changed}/x"], sel.needs(repo))) == selected


def test_deleted_and_moved_files_count_in_their_old_package(repo: Path) -> None:
    def git(*args: str) -> None:
        config = ("-c", "user.name=a", "-c", "user.email=a", "-c", "commit.gpgsign=0")
        subprocess.run(["git", *config, *args], cwd=repo, check=True)  # noqa: S603, S607

    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "base")
    git("rm", "-q", "packages/side/module.py")
    git("mv", "packages/low/module.py", "packages/tester/moved.py")
    git("commit", "-qm", "change")
    assert sorted(sel.changed_paths("HEAD^1", repo)) == [
        "packages/low/module.py",
        "packages/side/module.py",
        "packages/tester/moved.py",
    ]
