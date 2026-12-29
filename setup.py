"""
sparrow
Next generation package for sequence parameter calculation

sparrow is pure Python. It used to ship Cython extensions for the patterning
metrics; those were replaced by vectorized NumPy implementations, now in
sparrow/properties/patterning.py, so no compiler is needed to install.

Everything else is declared in pyproject.toml. This file remains so that
`python setup.py ...` invocations keep working, and to stop pip installing sparrow
over another package that uses the same folder (see sparrow/_install_check.py).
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
