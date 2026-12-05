"""MegoBin: a modular research pipeline for metagenomic binning."""

from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent


def _find_config_dir() -> Path:
    """The folder with the YAML config groups (``experiment/``, ``binner/``, ...).

    In the repository the folder is ``configs/`` at the top, and
    ``megobin/configs`` is a link to it. The link is what puts the YAML files
    inside a built package, so that ``pip install`` from a wheel or from a git
    address gives a MegoBin that finds its configs without the repository.
    A checkout that could not create the link (git on Windows without symlink
    support) still finds the folder one level up.
    """
    packaged = _PACKAGE_DIR / "configs"
    if packaged.is_dir():
        return packaged.resolve()
    return _PACKAGE_DIR.parent / "configs"


CONFIG_DIR: Path = _find_config_dir()
