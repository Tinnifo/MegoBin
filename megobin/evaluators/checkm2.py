import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd

from megobin.utils.external import ExternalToolError


class CheckM2Evaluator:
    """Wrapper around the CheckM2 CLI.

    Calls ``checkm2 predict`` on a directory of bin FASTA files and parses the
    resulting ``quality_report.tsv`` into a DataFrame.
    """

    def __init__(
        self,
        threads: int = 1,
        extra_args: list[str] | None = None,
        command: str | list[str] = "checkm2",
    ):
        self.threads = threads
        self.extra_args = list(extra_args or [])
        # How to start CheckM2. A list runs it through a launcher, e.g.
        # ["pixi", "run", "-e", "checkm2", "checkm2"] when CheckM2 lives in an
        # environment of its own.
        self.command = [command] if isinstance(command, str) else [str(c) for c in command]

    def _extension_args(self, bins_dir: Path) -> list[str]:
        """``-x <suffix>`` for the bin files in *bins_dir*.

        CheckM2 only reads files ending in ``.fna`` unless told otherwise, and
        the pipeline writes ``bin_NNNN.fasta``. Left alone if the caller already
        chose an extension through ``extra_args``.
        """
        if "-x" in self.extra_args or "--extension" in self.extra_args:
            return []
        if not bins_dir.is_dir():  # CheckM2 reports the missing directory itself
            return []
        counts = Counter(p.suffix for p in bins_dir.iterdir() if p.is_file() and p.suffix)
        if not counts:
            return []
        return ["-x", counts.most_common(1)[0][0]]

    def score(self, bins_dir: Path) -> pd.DataFrame:
        """Run CheckM2 on *bins_dir* and return completeness / contamination.

        Args:
            bins_dir: Directory containing one FASTA file per bin.

        Returns:
            DataFrame indexed by bin name with at least ``completeness``
            and ``contamination`` columns.
        """
        bins_dir = Path(bins_dir)

        with tempfile.TemporaryDirectory(prefix="checkm2_") as tmp:
            output_dir = Path(tmp)

            cmd = [
                *self.command, "predict",
                "-i", str(bins_dir),
                "-o", str(output_dir),
                "--threads", str(self.threads),
                *self._extension_args(bins_dir),
                *self.extra_args,
            ]

            try:
                subprocess.run(cmd, check=True)
            except FileNotFoundError as e:
                raise ExternalToolError(
                    f"`{self.command[0]}` was not found on PATH, so CheckM2 could not "
                    "be started. CheckM2 lives in an environment of its own: use "
                    "`pixi run evaluate bins_dir=...`, or pass "
                    "'evaluator.command=[pixi,run,-e,checkm2,checkm2]'. "
                    "See docs/02-getting-started/installation.md."
                ) from e
            except subprocess.CalledProcessError as e:
                raise ExternalToolError(
                    f"CheckM2 exited with code {e.returncode} "
                    f"(command: {' '.join(cmd)}). Its own message is above. "
                    "If it reports a missing database, download it once with "
                    "`pixi run -e checkm2 checkm2 database --download`."
                ) from e

            report = output_dir / "quality_report.tsv"
            if not report.is_file():
                raise ExternalToolError(
                    "CheckM2 finished without an error but wrote no quality_report.tsv"
                )

            df = pd.read_csv(report, sep="\t")

        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

        for col in ("completeness", "contamination"):
            if col not in df.columns:
                raise KeyError(
                    f"CheckM2 report missing '{col}' column. "
                    f"Found: {list(df.columns)}"
                )

        if "name" in df.columns:
            df = df.set_index("name")

        return df[["completeness", "contamination"]]
