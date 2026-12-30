"""
sparrow
Next generation package for sequence parameter calculation

sparrow is pure Python, so no compiler is needed to install it, and everything
about it is declared in pyproject.toml. This file is here so that
`python setup.py ...` works, and to stop pip installing sparrow over another
package that uses the same folder (see sparrow/_install_check.py).
"""

import runpy
import sysconfig

from setuptools import setup

# Run as a file, since importing it from the package would import sparrow, whose
# dependencies are not installed yet. pip builds with the Python it is installing for,
# so this looks where sparrow is about to go; uv does not, so there it finds nothing
install_check = runpy.run_path("sparrow/_install_check.py")
message = install_check["other_sparrow_message"]([sysconfig.get_path("purelib")])
if message is not None:
    raise SystemExit(message)

setup()
