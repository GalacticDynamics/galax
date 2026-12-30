"""The API reference pages match the code.

`scripts/gen_api_pages.py` writes one page per public object and the table of
each area page from `docs/reference/api/pages.toml`. If this test fails, add any new
public name to its area in that file and run

    uv run --extra interop-expcode python scripts/gen_api_pages.py

then commit the pages it writes.
"""

import importlib.util
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts" / "gen_api_pages.py"

_spec = importlib.util.spec_from_file_location("gen_api_pages", SCRIPT)
assert _spec is not None
assert _spec.loader is not None
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

_FAKE_INIT = '''
    """A fake package."""

    from .sub import Shared

    __all__ = ["Md", "Rst", "Linker", "Shared", "sub", "kern", "rkern"]


    class Md:
        """A Markdown class.

        Second line.
        """


    class Rst:
        """A reST class, see :class:`Md`."""


    class Linker:
        """Links to [`Rst`][fakepkg.Rst]."""


    from . import kern, rkern
'''

_FAKE_SUB = '''
    """A fake submodule."""

    __all__ = ["Shared"]


    class Shared:
        """Reached from two modules."""
'''


_FAKE_KERN = '''
    """A kernel module next to [`Shared`][fakepkg.Shared]."""

    from .sub import Shared

    __all__ = ["Shared", "h", "f"]


    def f():
        """A Markdown function."""


    if True:

        def h():
            """Defined in an indented block."""


    UNLISTED = 1
'''

_FAKE_RKERN = '''
    """A kernel module whose function is still reST."""

    __all__ = ["g"]


    def g():
        """See :func:`print`."""
'''


@pytest.fixture
def fake(tmp_path, monkeypatch):
    pkg = tmp_path / "src" / "fakepkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(textwrap.dedent(_FAKE_INIT))
    (pkg / "sub.py").write_text(textwrap.dedent(_FAKE_SUB))
    (pkg / "kern.py").write_text(textwrap.dedent(_FAKE_KERN))
    (pkg / "rkern.py").write_text(textwrap.dedent(_FAKE_RKERN))
    monkeypatch.syspath_prepend(str(tmp_path / "src"))
    yield {
        "name": "fakepkg",
        "docs_dir": "reference/api/fake",
        "modules": ["fakepkg", "fakepkg.sub"],
        "areas": {
            "things": {
                "members": ["fakepkg.Md", "fakepkg.Rst", "fakepkg.Linker"],
            },
            "common": {"members": ["fakepkg.Shared"]},
            "index": {"members": ["fakepkg.kern", "fakepkg.rkern"]},
        },
        "options": {},
    }
    for name in [m for m in sys.modules if m.startswith("fakepkg")]:
        del sys.modules[name]


def _config(pkg):
    return {"package": {pkg["name"]: pkg}}


def _docs(tmp_path, pkg):
    """Write each area page with an intro and empty table markers."""
    docs = tmp_path / "docs"
    for slug in pkg["areas"]:
        path = docs / pkg["docs_dir"] / f"{slug}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {slug}\n\nIntro.\n\n{gen.TABLE_START}\n{gen.TABLE_END}\n")
    return docs


def test_reexport_gets_one_page(fake):
    objects = gen.collect(fake)
    assert sorted(objects) == [
        "fakepkg.Linker",
        "fakepkg.Md",
        "fakepkg.Rst",
        "fakepkg.Shared",
        "fakepkg.kern",
        "fakepkg.rkern",
    ]


def test_shared_function_has_the_docstring_of_its_package():
    """`solve` is one function; each package documents its own method."""
    config = gen.load_config()["package"]
    summaries = {
        name: gen._summary(gen.collect(config[name])[f"{name}.solve"])
        for name in ("galax.integrate", "galax.potential")
    }
    assert "problem" in summaries["galax.integrate"]
    assert "PhiBVP" in summaries["galax.potential"]


def test_page_path_follows_the_dotted_name(fake):
    assert gen.page_path("fakepkg.Md", fake) == Path("reference/api/fake/Md.md")
    assert gen.page_path("fakepkg.sub.Thing", fake) == Path(
        "reference/api/fake/sub/Thing.md"
    )


def test_ready_needs_ready_link_targets(fake):
    assert gen.ready(gen.collect(fake)) == {
        "fakepkg.Md",
        "fakepkg.Shared",
        "fakepkg.kern",
    }


def test_kernel_module_page_leaves_out_objects_with_their_own_page(fake, tmp_path):
    docs = _docs(tmp_path, fake)
    gen.sync(_config(fake), docs, check=False)
    page = (docs / "reference/api/fake/kern.md").read_text()
    assert "::: fakepkg.kern" in page
    assert 'members: ["h", "f"]' in page


def test_ready_row_links_and_unready_row_is_plain_code(fake):
    objects = gen.collect(fake)
    table = gen.area_table(
        ["fakepkg.Md", "fakepkg.Rst"], objects, gen.ready(objects), fake
    )
    assert "| [`Md`][fakepkg.Md] | A Markdown class. |" in table
    assert "| `fakepkg.Rst` | |" in table


def test_object_page_renders_once_with_options():
    page = gen.object_page("fakepkg.Md", {"members": ["a"]})
    assert page.splitlines()[0] == gen.GENERATED
    assert page.count("::: fakepkg.Md") == 1
    assert '      members: ["a"]' in page


def test_sync_writes_pages_and_tables(fake, tmp_path):
    docs = _docs(tmp_path, fake)
    gen.sync(_config(fake), docs, check=False)
    assert (docs / "reference/api/fake/Md.md").read_text().startswith(gen.GENERATED)
    assert not (docs / "reference/api/fake/Rst.md").exists()
    things = (docs / "reference/api/fake/things.md").read_text()
    assert things.startswith("# things\n\nIntro.\n")
    assert gen.TABLE_START in things
    assert gen.TABLE_END in things
    assert gen.sync(_config(fake), docs, check=True) == []


def test_area_table_is_kept_from_prettier(fake, tmp_path):
    docs = _docs(tmp_path, fake)
    gen.sync(_config(fake), docs, check=False)
    things = (docs / "reference/api/fake/things.md").read_text()
    block = things.split(gen.TABLE_START, 1)[1].split(gen.TABLE_END, 1)[0]
    assert block.strip().startswith("<!-- prettier-ignore-start -->")
    assert block.strip().endswith("<!-- prettier-ignore-end -->")


def test_missing_area_page_is_reported_not_written(fake, tmp_path):
    docs = tmp_path / "docs"
    report = gen.sync(_config(fake), docs, check=False)
    assert any("things.md" in line and "missing" in line for line in report)
    assert not (docs / "reference/api/fake/things.md").exists()


def test_stale_generated_page_is_reported(fake, tmp_path):
    docs = _docs(tmp_path, fake)
    gen.sync(_config(fake), docs, check=False)
    stale = docs / "reference/api/fake/Gone.md"
    stale.write_text(gen.GENERATED + "\n\n# fakepkg.Gone\n")
    assert any("Gone.md" in line for line in gen.sync(_config(fake), docs, check=True))
    gen.sync(_config(fake), docs, check=False)
    assert not stale.exists()


def test_hand_written_page_is_kept(fake, tmp_path):
    docs = _docs(tmp_path, fake)
    gen.sync(_config(fake), docs, check=False)
    mine = docs / "reference/api/fake/notes.md"
    mine.write_text("# Notes\n")
    gen.sync(_config(fake), docs, check=False)
    assert mine.exists()


def test_case_collision_is_reported(fake):
    fake["areas"]["things"]["members"].append("fakepkg.md")
    found = gen.problems(_config(fake))
    assert any("Md.md" in p and "md.md" in p for p in found)


def test_unmapped_name_is_reported(fake):
    fake["areas"]["things"]["members"].remove("fakepkg.Linker")
    assert any("fakepkg.Linker" in p for p in gen.problems(_config(fake)))


def test_name_in_two_areas_is_reported(fake):
    fake["areas"]["common"]["members"].append("fakepkg.Md")
    assert any("fakepkg.Md" in p for p in gen.problems(_config(fake)))


def test_unlisted_submodule_is_reported(fake):
    fake["modules"] = ["fakepkg"]
    fake["areas"]["common"]["members"] = ["fakepkg.Shared"]
    assert any("fakepkg.sub" in p for p in gen.problems(_config(fake)))


def test_committed_pages_are_in_sync():
    # The generator imports every documented package, and this one is an extra.
    pytest.importorskip("galax.interop.expcode")
    result = subprocess.run(  # noqa: S603
        [sys.executable, str(SCRIPT), "--check"],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )
    assert result.returncode == 0, result.stdout + result.stderr
