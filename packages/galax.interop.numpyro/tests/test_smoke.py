"""The numpyro interop distribution imports, and the core never imports numpyro."""

import subprocess
import sys


def test_import() -> None:
    import galax.interop.numpyro as gnp

    assert gnp.__name__ == "galax.interop.numpyro"


def test_core_does_not_import_numpyro() -> None:
    code = (
        "import sys, galax.orbits, galax.potential;"
        " assert 'numpyro' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603
