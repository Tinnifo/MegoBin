"""Rewrite the expected results in tests/data/semibin_single_sample/expected/.

Usage:
    pixi run python tests/update_expected.py

Run this only after a deliberate change to the feature step or to marker
calling, and read ``git diff`` afterwards: the diff is the change in behaviour.
Needs ``bedtools`` and ``hmmsearch`` (pixi installs both).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

SAMPLE = Path(__file__).parent / "data" / "semibin_single_sample"
EXPECTED = SAMPLE / "expected"
MIN_CONTIG_LENGTH = 1000  # what load_fasta chooses for this sample


def contig_order(name: str) -> tuple[str, int]:
    group, number = name.rsplit("_", 1)
    return group, int(number)


def call_markers(fasta: Path, workdir: Path) -> dict[str, list[str]]:
    """Contig -> sorted marker genes, called with the real hmmsearch."""
    from megobin.utils.markers import estimate_seeds, get_marker

    estimate_seeds(str(fasta), MIN_CONTIG_LENGTH, 1, output=str(workdir), orf_finder="fast-naive")
    found = get_marker(
        str(workdir / "markers.hmmout"),
        fasta_path=str(fasta),
        min_contig_len=MIN_CONTIG_LENGTH,
        orf_finder="fast-naive",
        contig_to_marker=True,
    )
    return {contig: sorted(genes) for contig, genes in dict(found).items()}


def read_markers(path: Path) -> dict[str, list[str]]:
    rows = [line.split("\t") for line in path.read_text().splitlines()[1:]]
    return {contig: genes.split(",") for contig, genes in rows}


def write_markers(markers: dict[str, list[str]], path: Path) -> None:
    lines = ["contig\tmarkers"]
    lines += [f"{c}\t{','.join(markers[c])}" for c in sorted(markers, key=contig_order)]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    from megobin.features import run_features

    EXPECTED.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "features"
        run_features.main(
            [
                "--contigs", str(SAMPLE / "input.fasta"),
                "--bams", str(SAMPLE / "input.sorted.bam"),
                "--out", str(out),
            ]
        )
        for name in ("data.csv", "data_split.csv"):
            # The depth columns are named after the BAM path; keep the file
            # name only, so the result does not depend on where the repo lives.
            text = (out / name).read_text().replace(f"{SAMPLE}/", "", 2)
            (EXPECTED / name).write_text(text)
        write_markers(call_markers(SAMPLE / "input.fasta", Path(tmp) / "markers"), EXPECTED / "markers.tsv")
    print(f"Rewrote {EXPECTED}. Now read `git diff {EXPECTED}`.")


if __name__ == "__main__":
    main()
