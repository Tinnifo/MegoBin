"""What a built package has to carry besides the Python files.

``pyproject.toml`` lists it under ``[tool.setuptools.package-data]``: the
config files (``configs/**/*.yaml``, reached through the link
``megobin/configs``) and the marker gene file. These tests look at the
checkout. The `pyproject` job of the checks then builds the package, installs
it and runs the test run from another folder.
"""

import tomllib
from pathlib import Path

import megobin

ROOT = Path(__file__).parent.parent


def test_config_dir_holds_the_experiments():
    experiments = megobin.CONFIG_DIR / "experiment"
    assert (experiments / "semibin2_longread.yaml").is_file()
    assert (experiments / "uncertain_gen_dbscan.yaml").is_file()


def test_package_data_covers_every_config_file():
    package_data = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"][
        "package-data"
    ]["megobin"]
    assert "configs/**/*.yaml" in package_data

    # A config file with another ending (.yml, .json) would work from a clone
    # and be missing from an installed package.
    files = [path for path in megobin.CONFIG_DIR.rglob("*") if path.is_file()]
    assert files
    assert [path.name for path in files if path.suffix != ".yaml"] == []


def test_package_data_covers_the_marker_gene_file():
    package_data = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"][
        "package-data"
    ]["megobin"]
    assert "utils/marker.hmm" in package_data
    assert (Path(megobin.__file__).parent / "utils" / "marker.hmm").is_file()


def test_the_link_itself_is_not_package_data():
    """git lists the link ``megobin/configs`` as a file, and setuptools-scm hands
    every tracked path to setuptools as package data. A link to a folder cannot
    be copied as a regular file, so the build stops unless the link is excluded."""
    setuptools = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]
    assert "configs" in setuptools["exclude-package-data"]["megobin"]
