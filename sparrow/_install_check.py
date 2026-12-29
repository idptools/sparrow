"""Is another package called ``sparrow`` installed alongside this one?

This package is imported as ``sparrow`` but installed as ``idptools-sparrow``. It
used to be installed as ``sparrow`` too, and PyPI has an unrelated package of that
name. All of them put their files in a folder called ``sparrow``, so with two
installed Python can run the old code without saying so, and uninstalling one can
delete the files of the other. pip and uv treat the names as different packages,
so neither notices.

``setup.py`` runs this before pip installs sparrow from source, and
``sparrow/__init__.py`` runs it on import, which is the only chance there is to
check with uv, which builds packages without access to the environment they are
for. ``setup.py`` runs it on its own, before sparrow's dependencies are
installed, so it can import only the standard library.
"""

from __future__ import annotations

import sys
from importlib import metadata

OTHER_NAME = "sparrow"

_MESSAGE = """
Another package called 'sparrow' is installed: version {version} ({summary}).

It is either an old copy of this package, which is now called idptools-sparrow, or
the unrelated 'sparrow' on PyPI. Both use the same folder as idptools-sparrow, so
Python may run the wrong one. Remove both, then install idptools-sparrow again:

    pip uninstall sparrow idptools-sparrow        (or: uv pip uninstall ...)
"""


def other_sparrow_message(path: list[str] | None = None) -> str | None:
    """What to tell the user if another package called ``sparrow`` is installed.

    Parameters
    ----------
    path : list of str or None, optional
        The folders to look for installed packages in. Default None, everywhere
        this Python imports from.

    Returns
    -------
    str or None
        Which package it is and how to fix it, or None if there isn't one.
    """
    folders = sys.path if path is None else path
    for package in metadata.distributions(name=OTHER_NAME, path=folders):
        # pip and uv record themselves as the installer. A source folder can still hold
        # a sparrow.egg-info from before the rename, which is not an installed package
        if package.read_text("INSTALLER"):
            return _MESSAGE.format(version=package.version, summary=package.metadata["Summary"])
    return None
