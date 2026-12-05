"""What a built package has to carry, and what a release shows on pypi.org.

``pyproject.toml`` lists what goes into the package besides the Python files,
under ``[tool.setuptools.package-data]``: the config files
(``configs/**/*.yaml``, reached through the link ``megobin/configs``) and the
marker gene file. A release also carries the license files, and pypi.org shows
the README as ``setup.py`` prepares it.

These tests look at the checkout. The checks of a pull request then build the
package, install it and run the test run from another folder (the `pyproject`
job in ``ci.yml`` and the `build` job in ``publish.yml``).
"""

import hashlib
import importlib.util
import re
import struct
import tomllib
from pathlib import Path

import pytest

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


# --- A release: license files, and the page on pypi.org ------------------------


def test_the_license_files_go_into_the_package():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE", "THIRD_PARTY_NOTICES.md"]
    assert "MIT License" in (ROOT / "LICENSE").read_text()


def test_every_adapted_file_is_named_in_the_notices():
    """A file taken from another project says so in its first lines, with the
    address of its source. The license of that project asks that its notice
    travels with the code, so the file has to be listed in
    ``THIRD_PARTY_NOTICES.md``, which goes into every built package."""
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text()
    package = Path(megobin.__file__).parent
    adapted = [
        path.relative_to(package.parent).as_posix()
        for path in sorted(package.rglob("*.py"))
        if re.search(
            r"(adapted from|code from).{0,120}github\.com/",
            "".join(path.read_text().splitlines(keepends=True)[:6]),
            flags=re.IGNORECASE | re.DOTALL,
        )
    ]
    assert len(adapted) >= 11
    assert [name for name in adapted if f"`{name}`" not in notices] == []


def test_the_reference_file_is_not_in_the_package():
    """``UG.utils.py`` comes from a repository without a license file, so a
    release must not pass it on. It lies in ``msc/``, which is neither part of
    the Python package nor of the source archive (``MANIFEST.in``)."""
    package = Path(megobin.__file__).parent
    assert [path.name for path in package.rglob("UG*")] == []
    assert "prune msc" in (ROOT / "MANIFEST.in").read_text().splitlines()


def _setup_module():
    """``setup.py`` as a module. Loading it starts no build: its call to
    ``setup()`` only runs when the file is the program that is run."""
    spec = importlib.util.spec_from_file_location("megobin_setup", ROOT / "setup.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _addresses(page: str) -> list[str]:
    """Every address that a page links to or shows a picture from."""
    return re.findall(r"\]\(([^)\s]+)", page) + re.findall(r'(?:src|href)="([^"]+)"', page)


def _relative(addresses: list[str]) -> list[str]:
    return [address for address in addresses if not re.match(r"https?://|#|mailto:", address)]


def test_the_page_on_pypi_has_no_relative_address():
    """pypi.org shows the README. An address such as ``docs/x.md`` works on
    GitHub and leads nowhere there, so ``setup.py`` turns each one into the
    full address on GitHub at the tag of the release."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert len(_relative(_addresses(readme))) > 30  # otherwise this test checks nothing

    page = _setup_module().pypi_readme(readme, "1.2.3")

    assert _relative(_addresses(page)) == []
    github = "https://github.com/Tinnifo/MegoBin"
    assert f"({github}/blob/v1.2.3/docs/02-getting-started/installation.md)" in page
    assert f"({github}/tree/v1.2.3/configs/binner/)" in page
    assert 'src="https://raw.githubusercontent.com/Tinnifo/MegoBin/v1.2.3/msc/pipeline_1680.png"' in page
    # Addresses that were complete already are left as they are.
    assert "(https://hydra.cc/)" in page


def test_readme_addresses_exist_and_folders_end_with_a_slash():
    """GitHub shows a file under ``blob/`` and a folder under ``tree/``.
    ``setup.py`` tells the two apart by the slash at the end of the address."""
    if not (ROOT / "msc").is_dir():
        pytest.skip("the source archive leaves msc/ out, and the README shows a picture from it")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for address in _relative(_addresses(readme)):
        target = ROOT / address.split("#")[0]
        assert target.exists(), address
        assert target.is_dir() == address.endswith("/"), address


def _png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def _png_notes(data: bytes) -> dict[str, str]:
    """The text notes stored inside a PNG file (its ``tEXt`` chunks)."""
    notes, position = {}, 8
    while position < len(data):
        length, kind = struct.unpack(">I4s", data[position : position + 8])
        if kind == b"tEXt":
            key, _, value = data[position + 8 : position + 8 + length].partition(b"\x00")
            notes[key.decode("latin-1")] = value.decode("latin-1")
        position += 12 + length
    return notes


def test_the_small_picture_was_made_from_the_readme_picture():
    """pypi.org shows a smaller copy of the README picture. The copy stores a
    fingerprint of the picture it was made from. If this fails, the picture
    has changed since: run ``pixi run small-picture`` and commit the result."""
    if not (ROOT / "msc").is_dir():
        pytest.skip("the source archive leaves msc/ out")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    copies = _setup_module().SMALLER_COPY
    assert copies
    for big, small in copies.items():
        assert f'src="{big}"' in readme
        big_data, small_data = (ROOT / big).read_bytes(), (ROOT / small).read_bytes()
        assert _png_notes(small_data).get("source-sha256") == hashlib.sha256(big_data).hexdigest()
        (big_width, big_height), (small_width, small_height) = _png_size(big_data), _png_size(small_data)
        assert small_width < big_width
        assert abs(small_width / small_height - big_width / big_height) < 0.01
        assert len(small_data) < 2_000_000
