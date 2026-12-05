"""Tests on a small stored sample with real file formats.

The other tests build their input in memory, so they never read a FASTA or a
BAM file the way a user's run does, and never start ``bedtools`` or
``hmmsearch``. These do. Results are compared with files that were checked
once and stored in ``tests/data/semibin_single_sample/expected/``; see the
README there for where the sample comes from and how to rewrite the files.
"""

import json
import logging
import shutil

import numpy as np
import pandas as pd
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from megobin.features import run_features
from megobin.features.generate_abundance import generate_cov
from megobin.features.generate_kmers import generate_kmer_features_from_fasta
from megobin.pipeline import run_pipeline
from megobin.utils.fasta import fasta_iter
from megobin.utils.SemiBin_utils import load_fasta
from tests.conftest import CONFIG_DIR, require_program
from tests.toy_components import RecordingLogger
from tests.update_expected import SAMPLE, call_markers, read_markers

FASTA = SAMPLE / "input.fasta"
BAM = SAMPLE / "input.sorted.bam"
EXPECTED = SAMPLE / "expected"
N_CONTIGS = 40
KMER_DIM = 136


def expected_table(name: str) -> pd.DataFrame:
    return pd.read_csv(EXPECTED / name, index_col=0)


def assert_same_numbers(got: pd.DataFrame, expected: pd.DataFrame) -> None:
    assert list(got.index) == list(expected.index)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got.to_numpy(), expected.to_numpy(), rtol=1e-6, atol=1e-9)


def test_the_sample_is_what_its_readme_says():
    lengths = {name: len(seq) for name, seq in fasta_iter(str(FASTA))}
    assert len(lengths) == N_CONTIGS
    assert set(lengths.values()) == {20_000}
    groups = sorted({name.rsplit("_", 1)[0] for name in lengths})
    assert groups == ["g1k", "g2k", "g3k", "g4k"]


def test_kmer_frequencies_match_the_expected_file():
    # No outside program: this part runs after a plain `pip install` too.
    min_length, _, _ = load_fasta(str(FASTA), 0.05)
    got = generate_kmer_features_from_fasta(str(FASTA), min_length, 4)
    assert_same_numbers(got, expected_table("data.csv").iloc[:, :KMER_DIM])
    np.testing.assert_allclose(got.sum(axis=1), 1.0)


def test_kmer_frequencies_of_the_contig_halves_match_the_expected_file():
    _, must_link_threshold, _ = load_fasta(str(FASTA), 0.05)
    got = generate_kmer_features_from_fasta(
        str(FASTA), 1000, 4, split=True, split_threshold=must_link_threshold
    )
    expected = expected_table("data_split.csv")
    assert_same_numbers(got, expected)
    assert list(got.index[:2]) == ["g1k_0_1", "g1k_0_2"]


def test_feature_step_reads_fasta_and_bam_and_matches_the_expected_files(tmp_path):
    require_program("bedtools")
    out = tmp_path / "dataset"
    run_features.main(["--contigs", str(FASTA), "--bams", str(BAM), "--out", str(out)])

    whole = pd.read_csv(out / "data.csv", index_col=0)
    # 136 k-mer columns, then depth mean and variance named after the BAM file.
    assert whole.shape == (N_CONTIGS, KMER_DIM + 2)
    assert whole.columns[-2].endswith("input.sorted.bam_mean")
    assert whole.columns[-1].endswith("input.sorted.bam_var")
    assert_same_numbers(whole, expected_table("data.csv"))
    assert_same_numbers(
        pd.read_csv(out / "data_split.csv", index_col=0), expected_table("data_split.csv")
    )
    # The dataset folder is complete: the pipeline can read it as it is.
    assert (out / "contigs.fasta").read_bytes() == FASTA.read_bytes()


def test_depth_read_from_the_bam_file_matches_the_expected_file(tmp_path):
    """The depth calculation alone, in this process.

    ``run_features`` starts it in a worker process per BAM file; calling it
    directly as well shows a failure here with a plain traceback.
    """
    require_program("bedtools")
    min_length, must_link_threshold, _ = load_fasta(str(FASTA), 0.05)
    generate_cov(
        str(BAM), 0, str(tmp_path), must_link_threshold, False, min_length,
        logging.getLogger("test"),
    )
    got = pd.read_csv(tmp_path / "input.sorted.bam_0_data_cov.csv", index_col=0)
    expected = expected_table("data.csv").iloc[:, KMER_DIM:]

    # bedtools lists a contig only if reads map to it. For those, mean and
    # variance of the depth must match the stored table.
    assert 0 < len(got) <= N_CONTIGS
    assert_same_numbers(got, expected.loc[got.index])
    assert (got.to_numpy() > 0).all()
    # The feature step gives the contigs without reads a tiny positive depth
    # instead of leaving them out.
    without_reads = expected.drop(index=got.index)
    assert (without_reads.to_numpy() == 1e-5).all()


def test_marker_genes_called_with_hmmsearch_match_the_expected_file(tmp_path):
    require_program("hmmsearch")
    got = call_markers(FASTA, tmp_path)
    assert got == read_markers(EXPECTED / "markers.tsv")
    # The raw table is kept next to a description of what it was made from.
    assert (tmp_path / "markers.hmmout").stat().st_size > 0
    assert json.loads((tmp_path / "markers.hmmout.json").read_text())["orf_finder"] == "fast-naive"


def test_pipeline_runs_from_real_files_to_bins_with_real_hmmsearch(tmp_path):
    """Feature tables + FASTA in, bin FASTA files out, markers from hmmsearch.

    The sample is too small and too artificial to judge the bins, so this
    checks that the run is complete and consistent, not that the bins are good.
    """
    require_program("hmmsearch")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    shutil.copyfile(EXPECTED / "data.csv", dataset / "data.csv")
    shutil.copyfile(EXPECTED / "data_split.csv", dataset / "data_split.csv")
    shutil.copyfile(FASTA, dataset / "contigs.fasta")

    min_bin_bp = 50_000  # the default of 200 kb is a quarter of this whole sample
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(
            config_name="experiment/semibin2_longread",
            overrides=[
                f"dataset.path={dataset}",
                "seed=42",
                "trainer.epochs=3",
                "trainer.checkpoint_path=null",
                "trainer.device=cpu",
                "binner.num_process=1",
                f"binner.minfasta={min_bin_bp}",
            ],
        )
    OmegaConf.set_struct(cfg, False)
    cfg.logger = {"_target_": "tests.toy_components.RecordingLogger"}

    result = run_pipeline(cfg, run_dir=tmp_path / "run")

    assert result.status["status"] == "OK"
    summary = result.status["summary"]
    assert summary["n_contigs"] == N_CONTIGS
    assert summary["n_bins"] >= 1

    # hmmsearch really ran, inside the run folder.
    assert (tmp_path / "run" / "markers" / "markers.hmmout").stat().st_size > 0

    # Every contig is in at most one bin file, and the counts add up.
    in_bins: list[str] = []
    bin_files = sorted((tmp_path / "run" / "bins").iterdir())
    assert len(bin_files) == summary["n_bins"]
    for path in bin_files:
        contigs = dict(fasta_iter(str(path)))
        assert sum(len(seq) for seq in contigs.values()) >= min_bin_bp
        in_bins += list(contigs)
    assert len(in_bins) == len(set(in_bins)) == N_CONTIGS - summary["n_unbinned"]

    # Training made progress: the loss of the last epoch is below the first.
    losses = [v for key, v, _ in RecordingLogger.scalars if key == "train/epoch_loss"]
    assert len(losses) == 3
    assert losses[-1] < losses[0]
