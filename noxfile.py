"""Configuration for Nox."""

import argparse
import os
import pathlib
import shutil

import nox

DIR = pathlib.Path(__file__).parent.resolve()

nox.needs_version = ">=2024.3.2"
nox.options.sessions = ["lint", "tests", "doctests"]
nox.options.default_venv_backend = "uv|virtualenv"


def _xdist_args(posargs: list[str]) -> list[str]:
    """`-n logical --dist=loadfile`, unless `--pdb`/`--trace` want a serial run."""
    debugging = any(arg == "--trace" or arg.startswith("--pdb") for arg in posargs)
    return [] if debugging else ["-n", "logical", "--dist=loadfile"]


@nox.session
def lint(session: nox.Session) -> None:
    """Run the linter."""
    session.install("prek")
    # Not a real commit -- no-commit-to-branch would always fail here. And the
    # graph rebuild is not byte-reproducible across platforms, so a lint run that
    # rebuilt it would fail for anyone not on the machine that built the committed
    # copy. Merge into any SKIP already set, rather than clobber it.
    skip = ",".join(
        filter(None, [os.environ.get("SKIP"), "no-commit-to-branch,graphify-update"])
    )
    session.run(
        "prek",
        "run",
        "--all-files",
        "--show-diff-on-failure",
        *session.posargs,
        env={"SKIP": skip},
    )


@nox.session
def pylint(session: nox.Session) -> None:
    """Run PyLint."""
    # This needs to be installed into the package environment, and is slower
    # than a pre-commit check
    session.install(".", "pylint")
    session.run("pylint", "galax", *session.posargs)


@nox.session
def tests(session: nox.Session) -> None:
    """Run the unit and regular tests."""
    session.install("-e", ".[test]")
    session.run("pytest", *_xdist_args(session.posargs), *session.posargs)


@nox.session
def tests_all(session: nox.Session) -> None:
    """Run the unit and regular tests."""
    session.install("-e", ".[test-all]")
    session.run("pytest", *_xdist_args(session.posargs), *session.posargs)


@nox.session
def doctests(session: nox.Session) -> None:
    """Run the regular tests and doctests."""
    session.install(".[test]")
    session.run("pytest", "docs", "packages", *session.posargs)


@nox.session(reuse_venv=True)
def docs(session: nox.Session) -> None:
    """Build the docs, failing on warnings. Pass "--serve" to serve them instead."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true", help="Serve while editing")
    args, posargs = parser.parse_known_args(session.posargs)

    session.run_install(
        "uv",
        "sync",
        "--group=docs",
        "--extra=plot-matplotlib",
        "--extra=interop-expcode",
        "--extra=interop-numpyro",
        env={"UV_PROJECT_ENVIRONMENT": session.virtualenv.location},
    )
    if args.serve:
        session.run("zensical", "serve", *posargs)
    else:
        session.run("zensical", "build", "--strict", *posargs)
        # `--strict` misses a figure block that raises; its traceback is in the page.
        session.run("bash", "-c", '! grep -rl "&lt;code block:" site/', external=True)


@nox.session
def build(session: nox.Session) -> None:
    """Build an SDist and wheel."""
    build_path = DIR.joinpath("build")
    if build_path.exists():
        shutil.rmtree(build_path)

    session.install("build")
    session.run("python", "-m", "build")
