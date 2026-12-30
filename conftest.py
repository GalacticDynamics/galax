"""Doctest configuration."""

import importlib.util
from doctest import ELLIPSIS, NORMALIZE_WHITESPACE
from pathlib import Path

from typing import Any

import pytest
from sybil import Sybil
from sybil.document import PythonDocStringDocument
from sybil.example import Example, NotEvaluated
from sybil.parsers import myst, rest
from sybil.sybil import SybilCollection

from optional_dependencies import OptionalDependencyEnum, auto
from optional_dependencies.utils import chain_checks, get_version, is_installed

_ROOT = Path(__file__).parent
# Every tree that contributes to the `galax` namespace. `packages/*/src` is
# globbed rather than listed so adding a distribution needs no conftest edit.
_SRC_ROOTS = tuple(p.resolve() for p in sorted(_ROOT.glob("packages/*/src")))


def _module_name_for(path: Path, /) -> str | None:
    """Return the true dotted module name for `path`, or `None` if foreign.

    Resolves against the source roots rather than walking up looking for
    `__init__.py`: `galax/` and `galax/interop/` are namespace directories, so
    that walk stops too deep and drops the leading parts of the name.
    """
    path = Path(path).resolve()
    for root in _SRC_ROOTS:
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue
        parts = relative.parts[:-1]
        if relative.name != "__init__.py":
            parts += (relative.stem,)
        return ".".join(parts)
    return None


class NamespacePackageDocument(PythonDocStringDocument):
    """Import doctested modules by their true name under a namespace package.

    `sybil.python.import_path` derives a module name by walking up from the file
    until it finds a directory without `__init__.py`. Each portion's
    `packages/<dist>/src/galax` is a PEP 420
    namespace directory, so that walk stops one level too deep and yields
    `potential._src.api` instead of `galax.potential._src.api`. Resolving the
    path against the source roots instead gives the true dotted name.

    Sybil does not support namespace packages: simplistix/sybil#59 was closed
    unfixed with "pull request to fix would be welcome". Until that lands, this
    subclass is the supported way to override the behaviour -- `Sybil` takes a
    `document_types` mapping of file extension to `Document` subclass, so no
    patching of Sybil internals is needed.

    Note this is unrelated to pytest's `--import-mode`, which Sybil does not use.
    """

    def import_document(self, example: Example) -> None:
        """Import the document's source file, resolving names against the roots."""
        name = _module_name_for(Path(self.path))
        if name is None:  # outside every source root -- Sybil's usual behaviour
            super().import_document(example)
            return

        module = importlib.import_module(name)
        self.namespace.update(module.__dict__)
        self.pop_evaluator(self.import_document)
        raise NotEvaluated


optionflags = ELLIPSIS | NORMALIZE_WHITESPACE


class PyconCodeBlockParser(myst.PythonCodeBlockParser):
    """Doctests in ```` ```pycon ```` blocks, the docs pages' interactive sessions.

    Sybil's parser reads only ```` ```python ```` blocks. The pages use `pycon`,
    the lexer for an interpreter session, which `blacken-docs` also formats.
    """

    codeblock_parser_class = staticmethod(
        lambda _, evaluator: myst.CodeBlockParser("pycon", evaluator)
    )


parsers = [
    myst.PythonCodeBlockParser(doctest_optionflags=optionflags),
    PyconCodeBlockParser(doctest_optionflags=optionflags),
    myst.SkipParser(),
]

docs = Sybil(parsers=parsers, patterns=["*.md"])
python = Sybil(  # TODO: get working with myst parsers
    parsers=[
        rest.DocTestParser(optionflags=optionflags),
        rest.PythonCodeBlockParser(),
        rest.SkipParser(),
    ],
    patterns=["*.py"],
    document_types={".py": NamespacePackageDocument},
)

pytest_collect_file = SybilCollection((docs, python)).pytest()


class OptDeps(OptionalDependencyEnum):
    """Optional dependencies for ``galax``."""

    ASTROPY = auto()
    GALA = chain_checks(get_version("gala"), is_installed("gala.dynamics"))
    GALPY = auto()
    MATPLOTLIB = auto()


collect_ignore_glob = [
    # Local-only agent working artifacts (gitignored, never shipped). Sybil
    # collects every `*.md`, and these carry illustrative snippets -- signature
    # sketches, proposed APIs for other libraries, shell transcripts -- that are
    # deliberately not runnable. Listed here so a local checkout that happens to
    # contain them still collects cleanly.
    "docs/superpowers/*",
    ".superpowers/*",
]


# A package's own tests (and its doctests) import its own distribution at module
# scope, so none of it can be collected unless that distribution is installed
# *and* the library it wraps is usable. Both are checked: a plain `uv sync`
# installs matplotlib itself (a test dependency) without the
# `galax.interop.matplotlib` distribution. `*` crosses `/` in pytest's matcher,
# so one pattern covers a package's `src/` and `tests/` trees.
def _module_exists(name: str, /) -> bool:
    """Whether `name` is importable, without raising on a missing parent.

    `importlib.util.find_spec` imports the parent package, so a dotted name
    whose intermediate parent is absent raises `ModuleNotFoundError` rather than
    returning `None` -- `find_spec("galax.interop.gala")` raises outright when
    no interop distribution is installed. That is exactly the case this is
    asked about, so the exception is the answer "no", not an error.
    """
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


collect_ignore_glob.extend(
    f"packages/galax.interop.{lib}/*"
    for lib in ("astropy", "gala", "galpy", "matplotlib")
    if not (OptDeps[lib.upper()].installed and _module_exists(f"galax.interop.{lib}"))
)
# h5py, the library galax.interop.expcode wraps, is one of its own dependencies.
# A docs page that needs it is skipped with it.
if not _module_exists("galax.interop.expcode"):
    collect_ignore_glob += [
        "packages/galax.interop.expcode/*",
        "docs/how-to/load-an-exp-expansion.md",
    ]
if not _module_exists("galax.interop.numpyro"):
    collect_ignore_glob += [
        "packages/galax.interop.numpyro/*",
        "docs/how-to/put-a-prior-on-any-parameter.md",
        "docs/how-to/use-an-orbit-in-a-likelihood.md",
        "docs/tutorials/fit-a-potential-with-numpyro.md",
    ]
# The potential-conversion page needs both the gala and the galpy interop.
_interop_pkgs = {"packages/galax.interop.gala/*", "packages/galax.interop.galpy/*"}
if _interop_pkgs & set(collect_ignore_glob):
    collect_ignore_glob.append("docs/how-to/convert-potentials.md")


# agama comparisons are opt-in. The flag owns opting in; whether agama is
# installed is each portion's own `optional_deps` probe. Keyed on a flag rather
# than a default `-m "not agama"`, which any other `-m` -- CI's `-m"not slow"`
# among them -- would silently replace.
def pytest_addoption(parser: pytest.Parser) -> None:  # noqa: D103
    parser.addoption(
        "--run-agama",
        action="store_true",
        help="run tests that compare against agama "
        "(agama must be built by hand; see .github/CONTRIBUTING.md)",
    )


def pytest_collection_modifyitems(config: Any, items: list[Any]) -> None:  # noqa: D103
    if config.getoption("--run-agama"):
        return
    skip = pytest.mark.skip(reason="compares against agama; pass --run-agama")
    for item in items:
        if "agama" in item.keywords:
            item.add_marker(skip)


def pytest_report_header(config: Any) -> str:  # noqa: D103, ARG001
    hdr = []

    if OptDeps.ASTROPY.installed:
        hdr.append(f"astropy: {get_version('astropy')}")
    if OptDeps.GALA.installed:
        hdr.append(f"gala: {get_version('gala')}")
    if OptDeps.GALPY.installed:
        hdr.append(f"galpy: {get_version('galpy')}")

    return "\n".join(hdr)
