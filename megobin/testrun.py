"""Test run: check that an installation of MegoBin works end to end.

Usage:
    python -m megobin.testrun
    python -m megobin.testrun --require-programs    (what `pixi run testrun` does)

Does three things, in about a minute on a laptop CPU:

1. Builds a small synthetic dataset with a known answer (3 genomes, 12 contigs
   each), runs the ``semibin2_longread`` experiment on it (features -> embedder
   -> filter -> binner) and compares the bins with the genomes the contigs were
   drawn from. Marker genes are given as a table here, so this part needs no
   outside program.
2. Lists the outside programs MegoBin can start (``hmmsearch``, ``bedtools``,
   ...) and whether each is found.
3. If ``hmmsearch`` is found, runs it once on the test contigs with MegoBin's
   marker gene file, to see that the two work together.

After a plain ``pip install`` the outside programs are absent; that is
reported but does not fail the test run. With ``--require-programs`` a missing
or broken ``hmmsearch`` or ``bedtools`` fails it: use that in an environment
that is supposed to contain them, such as the pixi one.

The data are made up. A pass says the installation works; it says nothing
about binning quality on real metagenomes.
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from megobin import CONFIG_DIR
from megobin.ports import Bins

N_GENOMES = 3
CONTIGS_PER_GENOME = 12
CONTIG_LENGTH = 25_000  # bp; 12 contigs = 300 kb per genome, above minfasta
KMER_DIM = 136
N_MARKERS = 107
MEAN_DEPTH = (5.0, 20.0, 80.0)  # one per genome


def make_dataset(root: Path, seed: int = 0) -> tuple[dict[str, int], dict[str, list[str]]]:
    """Write ``data.csv``, ``data_split.csv`` and ``contigs.fasta`` into ``root``.

    Returns ``(contig -> genome, contig -> marker genes)``. Every genome
    carries each of the 107 marker genes exactly once, spread over its contigs,
    so a bin that holds exactly one genome is complete and uncontaminated.
    """
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)

    genome_of: dict[str, int] = {}
    markers: dict[str, list[str]] = {}
    whole, split, split_names = [], [], []
    with open(root / "contigs.fasta", "w") as fasta:
        for g in range(N_GENOMES):
            centre = rng.dirichlet(np.full(KMER_DIM, 2.0))
            names = [f"genome{g + 1}_contig{c + 1:02d}" for c in range(CONTIGS_PER_GENOME)]
            for name in names:
                genome_of[name] = g
                markers[name] = []
                kmer = rng.dirichlet(centre * 2000)
                depth = MEAN_DEPTH[g] * rng.uniform(0.9, 1.1)
                whole.append(np.concatenate([kmer, [depth, depth * 0.1]]))
                for half in (1, 2):
                    split_names.append(f"{name}_{half}")
                    split.append(rng.dirichlet(centre * 1000))
                seq = "".join(rng.choice(list("ACGT"), size=CONTIG_LENGTH))
                fasta.write(f">{name}\n{seq}\n")
            for m in range(N_MARKERS):
                markers[names[m % CONTIGS_PER_GENOME]].append(f"marker{m + 1:03d}")

    pd.DataFrame(np.array(whole), index=list(genome_of)).to_csv(root / "data.csv")
    pd.DataFrame(np.array(split), index=split_names).to_csv(root / "data_split.csv")
    return genome_of, markers


def bins_by_genome(bins: Bins, genome_of: dict[str, int]) -> pd.DataFrame:
    """One row per bin: how many contigs it holds and which genomes they come from.

    ``genome_of`` is the known answer that :func:`make_dataset` returns. A
    correct result has one row per genome, each with ``CONTIGS_PER_GENOME``
    contigs of a single genome. Contigs without a bin (label -1) are not listed.
    """
    names = [str(n) for n in bins.names]
    rows = []
    for label in sorted({int(x) for x in bins.labels if x >= 0}):
        members = [n for n, x in zip(names, bins.labels) if x == label]
        genomes = sorted({genome_of[n] + 1 for n in members})
        rows.append(
            {
                "bin": label,
                "contigs": len(members),
                "genomes": ", ".join(f"genome{g}" for g in genomes),
                "n_genomes": len(genomes),
            }
        )
    return pd.DataFrame(rows, columns=["bin", "contigs", "genomes", "n_genomes"])


def recovers_genomes(table: pd.DataFrame) -> bool:
    """True if a :func:`bins_by_genome` table is exactly the known answer.

    That is one bin per genome, each with all ``CONTIGS_PER_GENOME`` contigs of
    that genome and no contig of another.
    """
    return (
        len(table) == N_GENOMES
        and bool((table["contigs"] == CONTIGS_PER_GENOME).all())
        and bool((table["n_genomes"] == 1).all())
    )


def check_programs(fasta: Path, workdir: Path, required: bool) -> list[tuple[str, bool]]:
    """Report the outside programs and try ``hmmsearch`` once. Returns checks."""
    from megobin.utils import external

    found = external.report()
    print()
    print(external.format_report(found))

    checks: list[tuple[str, bool]] = []
    by_name = {item.program.name: item for item in found}
    if required:
        for item in found:
            if not item.program.optional:
                checks.append((f"{item.program.name} is installed and starts", item.ok))
    if by_name["hmmsearch"].ok:
        from megobin.utils.markers import estimate_seeds

        try:
            # Random sequences carry no marker genes: what is checked is that
            # hmmsearch reads MegoBin's marker file and finishes.
            estimate_seeds(str(fasta), 1000, 1, output=str(workdir), orf_finder="fast-naive")
            ran = (workdir / "markers.hmmout").is_file()
        except external.ExternalToolError as e:
            print(f"  hmmsearch: {e}")
            ran = False
        checks.append(("hmmsearch ran on the test contigs with MegoBin's marker file", ran))
    return checks


def run(workdir: Path, seed: int = 42, require_programs: bool = False) -> bool:
    """Run the pipeline on the synthetic dataset. Returns True on a pass."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from megobin.pipeline import run_pipeline

    genome_of, markers = make_dataset(workdir / "dataset")
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="experiment/semibin2_longread",
            overrides=[
                f"dataset.path={workdir / 'dataset'}",
                f"seed={seed}",
                "logger=none",
                "trainer.checkpoint_path=null",
                "trainer.device=cpu",
            ],
        )
    OmegaConf.set_struct(cfg, False)
    cfg.binner.contig_to_marker = markers

    result = run_pipeline(cfg, run_dir=workdir / "run")

    bins = result.data["bins"]
    table = bins_by_genome(bins, genome_of)

    print()
    print(f"{'bin':<6}{'contigs':>8}   genomes in the bin")
    for row in table.itertuples(index=False):
        print(f"{row.bin:<6}{row.contigs:>8}   {row.genomes}")
    pure = bool((table["n_genomes"] == 1).all())
    n_binned = int(table["contigs"].sum())

    checks = [
        ("the run finished with status OK", result.status["status"] == "OK"),
        (f"{N_GENOMES} bins were written (got {len(table)})", len(table) == N_GENOMES),
        ("every bin holds contigs of one genome only", pure and len(table) > 0),
        (
            f"all {len(bins.names)} contigs were binned (got {n_binned})",
            n_binned == len(genome_of),
        ),
    ]
    checks += check_programs(
        workdir / "dataset" / "contigs.fasta", workdir / "programs", require_programs
    )
    print()
    for text, ok in checks:
        print(f"  [{'ok' if ok else 'FAILED'}] {text}")
    passed = all(ok for _, ok in checks)
    print()
    print("Test run passed." if passed else "Test run FAILED.")
    print(f"Output is in {workdir / 'run'}")
    return passed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Directory to keep the dataset and the run in (default: a temporary one).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--require-programs",
        action="store_true",
        help="Fail if hmmsearch or bedtools is missing (default: report only).",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Show the pipeline log.")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if args.out is not None:
        return 0 if run(args.out.resolve(), args.seed, args.require_programs) else 1
    with tempfile.TemporaryDirectory(prefix="megobin-testrun-") as tmp:
        ok = run(Path(tmp), args.seed, args.require_programs)
        print("(temporary directory, removed now; pass --out DIR to keep it)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
