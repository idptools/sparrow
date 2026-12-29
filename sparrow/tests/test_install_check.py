"""Noticing another package called sparrow, which would share a folder with this one."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import sparrow
from sparrow._install_check import other_sparrow_message

REPOSITORY = Path(sparrow.__file__).parents[1]


def add_package(folder, directory, name, installer):
    """Write the metadata pip leaves for a package, which is all that the check reads."""
    info = folder / directory
    info.mkdir()
    # an installed package's metadata is called METADATA, and a source folder's PKG-INFO
    metadata_file = "METADATA" if directory.endswith(".dist-info") else "PKG-INFO"
    (info / metadata_file).write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.1\nSummary: The other one\n")
    if installer is not None:
        (info / "INSTALLER").write_text(installer)


@pytest.mark.parametrize("installer", ["pip", "uv"])
def test_another_installed_sparrow_is_found(tmp_path, installer):
    add_package(tmp_path, "sparrow-0.1.dist-info", "sparrow", installer)
    message = other_sparrow_message([str(tmp_path)])
    assert message is not None
    assert "version 0.1 (The other one)" in message
    assert "pip uninstall sparrow idptools-sparrow" in message


@pytest.mark.parametrize(
    ("directory", "name", "installer"),
    [
        ("idptools_sparrow-0.1.dist-info", "idptools-sparrow", "pip"),
        # left in the source folder by an install made before the rename
        ("sparrow.egg-info", "sparrow", None),
    ],
)
def test_this_package_is_not_taken_for_another(tmp_path, directory, name, installer):
    add_package(tmp_path, directory, name, installer)
    assert other_sparrow_message([str(tmp_path)]) is None


def test_importing_sparrow_warns_about_another_one(tmp_path):
    add_package(tmp_path, "sparrow-0.1.dist-info", "sparrow", "pip")
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPOSITORY), str(tmp_path)])}
    result = subprocess.run(
        [sys.executable, "-c", "import sparrow"], capture_output=True, text=True, check=True, env=environment
    )
    assert "SparrowWarning" in result.stderr
    assert "Another package called 'sparrow' is installed: version 0.1" in result.stderr


def test_the_installed_sparrow_is_the_version_being_tested(tmp_path):
    """The tests use the sparrow in this folder, but everything else uses the one that is installed."""
    script = "import sparrow; print(sparrow.__version__); print(sparrow.__file__)"
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=tmp_path)
    if "No module named 'sparrow'" in result.stderr:
        pytest.skip("sparrow is not installed")
    assert result.returncode == 0, result.stderr

    installed_version, installed_file = result.stdout.split("\n")[:2]
    assert installed_version == sparrow.__version__, (
        f"These tests ran on the sparrow in {REPOSITORY}, but anything else run with this Python uses a different "
        f"one, {installed_file}. To use this one, run in {REPOSITORY}: 'pip uninstall sparrow idptools-sparrow', "
        "then 'pip install -e .'"
    )
