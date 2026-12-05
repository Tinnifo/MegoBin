"""Where a run came from: code version, environment, flattened config.

Shared by the experiment trackers (TensorBoard, MLflow, Weights & Biases) so
that all of them record the same facts under the same names.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def git_sha() -> str:
    """Commit of the MegoBin checkout, or ``"unknown"`` where there is none.

    An installed package (``pip install`` without ``-e``) is not a checkout: its
    folder may still sit inside some other git repository, whose commit says
    nothing about MegoBin, so git is only asked next to MegoBin's own
    ``pyproject.toml``.
    """
    if not (PROJECT_ROOT / "pyproject.toml").is_file():
        return "unknown"
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, cwd=PROJECT_ROOT
            )
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, OSError):
        return "unknown"


def file_hash(path: Path) -> str:
    if not path.exists():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def env_hash() -> str:
    """Short hash of ``pixi.lock``, which pins every package of the environment."""
    return file_hash(PROJECT_ROOT / "pixi.lock")


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """``{"a": {"b": 1}}`` -> ``{"a.b": 1}``; lists become their text."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key))
        elif isinstance(v, list):
            out[key] = str(v)
        else:
            out[key] = v
    return out


def require_package(module: str, extra: str) -> Any:
    """Import an optional tracker package, or say how to install it."""
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(
            f"logger={extra} needs the Python package `{module}`, which is not installed. "
            f"With pixi, run in the tracking environment: `pixi run -e tracking ...`. "
            f'With pip: `pip install -e ".[{extra}]"`. '
            "See docs/05-experiment-tracking/choosing-a-tracker.md."
        ) from e
