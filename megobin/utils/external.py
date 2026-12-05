"""Programs MegoBin starts that are not Python packages.

MegoBin calls a few command-line programs (HMMER's ``hmmsearch``, ``bedtools``,
...). pixi installs them next to Python (see ``pixi.toml``); a plain ``pip``
install does not. This module is the one place that knows which programs
exist, what each is for, and how to say so when one is missing.

* :func:`require` is called right before a program is started, and by the
  pipeline before any compute, so a missing program is reported at once and by
  name instead of after an hour of training.
* :func:`report` lists what is found; ``python -m megobin.testrun`` prints it.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass


class ExternalToolError(RuntimeError):
    """An outside program is missing, or it started and failed."""


@dataclass(frozen=True)
class Program:
    name: str
    package: str  # name of the conda package that installs it
    used_for: str
    optional: bool = False  # optional: only some configurations start it
    version_args: tuple[str, ...] = ("--version",)


PROGRAMS: dict[str, Program] = {
    p.name: p
    for p in (
        Program(
            "hmmsearch",
            "hmmer",
            "finding marker genes for the DBSCAN binner",
            version_args=("-h",),
        ),
        Program(
            "bedtools",
            "bedtools",
            "reading depth from BAM files (megobin.features.run_features)",
        ),
        Program(
            "prodigal",
            "prodigal",
            "gene finding, only with binner.orf_finder=prodigal",
            optional=True,
            version_args=("-v",),
        ),
        Program(
            "checkm2",
            "checkm2",
            "scoring bins (megobin.evaluate); lives in the separate `checkm2` environment",
            optional=True,
        ),
    )
}


def require(name: str) -> str:
    """Return the full path of program *name*, or raise :class:`ExternalToolError`."""
    path = shutil.which(name)
    if path is not None:
        return path
    program = PROGRAMS.get(name)
    purpose = f" It is needed for {program.used_for}." if program else ""
    package = program.package if program else name
    raise ExternalToolError(
        f"The program `{name}` was not found on PATH.{purpose} "
        f"`pixi install` installs it (run MegoBin with `pixi run ...` or inside `pixi shell`); "
        f"with conda: `conda install -c conda-forge -c bioconda {package}`. "
        "See docs/02-getting-started/installation.md."
    )


def _version(path: str, args: tuple[str, ...]) -> str | None:
    """First line of output that carries a version number, or None."""
    try:
        proc = subprocess.run(
            [path, *args], capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
        text = line.strip().lstrip("# ").strip()
        if any(ch.isdigit() for ch in text):
            return text
    return None


@dataclass(frozen=True)
class Found:
    program: Program
    path: str | None
    version: str | None

    @property
    def ok(self) -> bool:
        return self.path is not None and self.version is not None


def report() -> list[Found]:
    """What is installed: one entry per known program, in a fixed order."""
    found = []
    for program in PROGRAMS.values():
        path = shutil.which(program.name)
        version = _version(path, program.version_args) if path else None
        found.append(Found(program, path, version))
    return found


def format_report(found: list[Found] | None = None) -> str:
    """The report as lines of text, for the test run."""
    lines = ["Outside programs:"]
    for item in found if found is not None else report():
        p = item.program
        if item.ok:
            state = f"found    {item.version}"
        elif item.path is not None:
            state = f"BROKEN   {item.path} is there but does not start"
        elif p.optional:
            state = "not here (optional)"
        else:
            state = "MISSING"
        lines.append(f"  {p.name:<10} {state}")
        if not item.ok:
            lines.append(f"  {'':<10} used for {p.used_for}")
    return "\n".join(lines)
