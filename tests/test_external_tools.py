"""What happens when an outside program is missing or broken.

MegoBin starts ``hmmsearch``, ``bedtools`` and ``checkm2``. On a user's machine
any of them can be absent, or present and failing. These tests put a fake
program first on ``PATH`` (a two-line shell script) or take the real one away,
and check that the user is told which program, and that nothing half-written is
left behind. The idea is borrowed from SemiBin's ``test_external_tools.py``.
"""

import json
import os
import stat
import sys
from pathlib import Path

import pandas as pd
import pytest

from megobin.binners.semibin_2 import DBSCANEnsembleBinner
from megobin.evaluators.checkm2 import CheckM2Evaluator
from megobin.features import run_features
from megobin.pipeline import run_pipeline
from megobin.utils import external
from megobin.utils.external import ExternalToolError
from megobin.utils.fasta import fasta_iter
from megobin.utils.markers import estimate_seeds
from tests.conftest import compose_experiment
from tests.update_expected import SAMPLE

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="fake programs are shell scripts")

FASTA = SAMPLE / "input.fasta"
BAM = SAMPLE / "input.sorted.bam"


def fake_program(folder: Path, name: str, script: str) -> Path:
    """Write an executable shell script called *name* into *folder*."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("#!/bin/sh\n" + script + "\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


@pytest.fixture
def only_on_path(tmp_path, monkeypatch):
    """PATH holds one empty folder: every outside program is 'not installed'.

    Returns the folder, so a test can put fake programs into it.
    """
    folder = tmp_path / "fake-bin"
    folder.mkdir()
    monkeypatch.setenv("PATH", str(folder))
    # joblib asks the system for the core count with a program that is now gone.
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")
    return folder


# ---------------------------------------------------------------- lookup / report


def test_a_missing_program_is_named_with_its_purpose_and_how_to_install(only_on_path):
    with pytest.raises(ExternalToolError) as err:
        external.require("hmmsearch")
    message = str(err.value)
    assert "`hmmsearch` was not found" in message
    assert "marker genes" in message
    assert "pixi install" in message
    assert "bioconda hmmer" in message  # the conda package is `hmmer`, not `hmmsearch`


def test_require_returns_the_full_path_of_a_program_that_is_there(only_on_path):
    path = fake_program(only_on_path, "bedtools", "echo 'bedtools v2.31.1'")
    assert external.require("bedtools") == str(path)


def test_report_tells_missing_from_broken_from_found(only_on_path):
    fake_program(only_on_path, "hmmsearch", "echo '# HMMER 3.4 (Aug 2023)'")
    fake_program(only_on_path, "bedtools", "exit 127")  # there, but does not start
    states = {item.program.name: item for item in external.report()}

    assert states["hmmsearch"].ok and states["hmmsearch"].version == "HMMER 3.4 (Aug 2023)"
    assert states["bedtools"].path is not None and not states["bedtools"].ok
    assert states["prodigal"].path is None and states["prodigal"].program.optional

    text = external.format_report()
    assert "hmmsearch  found    HMMER 3.4" in text
    assert "bedtools   BROKEN" in text
    assert "prodigal   not here (optional)" in text


# ---------------------------------------------------------------- hmmsearch


def test_missing_hmmsearch_stops_the_run_before_any_training(
    dataset, tmp_path, only_on_path, monkeypatch
):
    cfg = compose_experiment("semibin2_longread", dataset)
    cfg.binner.contig_to_marker = None  # markers must come from hmmsearch

    def no_training(*args, **kwargs):
        raise AssertionError("training started although hmmsearch is missing")

    monkeypatch.setattr("megobin.trainers.single_phase.SinglePhaseTrainer.fit", no_training)

    with pytest.raises(ExternalToolError, match="hmmsearch"):
        run_pipeline(cfg, run_dir=tmp_path / "run")

    status = json.loads((tmp_path / "run" / "status.json").read_text())
    assert status["status"] == "ERROR"
    assert "hmmsearch" in status["error"]
    assert status["contract"]["status"] == "OK"  # the method itself was fine


def test_a_marker_table_from_the_caller_needs_no_hmmsearch(dataset, tmp_path, only_on_path):
    cfg = compose_experiment("semibin2_longread", dataset, "trainer.epochs=1")
    result = run_pipeline(cfg, run_dir=tmp_path / "run")
    assert result.status["status"] == "OK"


def test_prodigal_is_looked_up_only_when_it_was_asked_for(dataset, tmp_path, only_on_path):
    fake_program(only_on_path, "hmmsearch", "exit 0")
    cfg = compose_experiment("semibin2_longread", dataset, "binner.orf_finder=prodigal")
    cfg.binner.contig_to_marker = None
    with pytest.raises(ExternalToolError, match="prodigal") as err:
        run_pipeline(cfg, run_dir=tmp_path / "run")
    assert "`hmmsearch` was not found" not in str(err.value)


def test_hmmsearch_that_fails_is_reported_with_its_own_message(tmp_path, only_on_path):
    fake_program(
        only_on_path,
        "hmmsearch",
        # Writes a partial table first, like a program killed half way.
        'while [ "$1" != "--domtblout" ]; do shift; done; echo partial > "$2"\n'
        "echo 'Error: bad format in the HMM file' >&2; exit 1",
    )
    out = tmp_path / "markers"
    with pytest.raises(ExternalToolError) as err:
        estimate_seeds(str(FASTA), 1000, 1, output=str(out), orf_finder="fast-naive")
    assert "hmmsearch exited with code 1" in str(err.value)
    assert "bad format in the HMM file" in str(err.value)
    # No half-written table that a later run would take for a finished one.
    assert not (out / "markers.hmmout").exists()
    assert not (out / "markers.hmmout.json").exists()


def test_hmmsearch_that_writes_nothing_is_reported(tmp_path, only_on_path):
    fake_program(only_on_path, "hmmsearch", "exit 0")
    with pytest.raises(ExternalToolError, match="wrote no result table"):
        estimate_seeds(str(FASTA), 1000, 1, output=str(tmp_path / "m"), orf_finder="fast-naive")


def test_hmmsearch_without_hits_gives_no_markers_and_no_error(tmp_path, only_on_path):
    fake_program(
        only_on_path,
        "hmmsearch",
        'while [ "$1" != "--domtblout" ]; do shift; done\n'
        "echo '# target name  accession  tlen  query name' > \"$2\"",
    )
    seeds = estimate_seeds(str(FASTA), 1000, 1, output=str(tmp_path / "m"), orf_finder="fast-naive")
    assert list(seeds) == []


@pytest.mark.parametrize("asked, used", [(0, os.cpu_count() or 1), (1, 1), (3, 3)])
def test_zero_processes_means_all_cpus_as_in_semibin(asked, used):
    assert DBSCANEnsembleBinner(num_process=asked)._workers() == used


def test_marker_step_runs_with_the_default_number_of_processes(tmp_path, only_on_path):
    """The default ``num_process: 0`` once reached the ORF finder as a pool of
    0 processes, and the run stopped there with a ``ValueError``."""
    fake_program(
        only_on_path,
        "hmmsearch",
        'while [ "$1" != "--domtblout" ]; do shift; done\n'
        "echo '# target name  accession  tlen  query name' > \"$2\"",
    )
    names = [header for header, _ in fasta_iter(str(FASTA))]
    binner = DBSCANEnsembleBinner(
        contig_fasta=FASTA, contig_names=names, output_dir=tmp_path / "markers"
    )
    assert binner.num_process == 0
    assert binner._resolve_markers(len(names)) == [[] for _ in names]


# ---------------------------------------------------------------- bedtools


def features_args(out: Path) -> list[str]:
    return ["--contigs", str(FASTA), "--bams", str(BAM), "--out", str(out)]


def test_missing_bedtools_is_named(tmp_path, only_on_path):
    with pytest.raises(ExternalToolError) as err:
        run_features.main(features_args(tmp_path / "ds"))
    assert "`bedtools` was not found" in str(err.value)
    assert not (tmp_path / "ds" / "data.csv").exists()


def test_bedtools_that_fails_is_reported(tmp_path, only_on_path):
    fake_program(only_on_path, "bedtools", "echo 'not a BAM file' >&2; exit 1")
    with pytest.raises(ExternalToolError, match="bedtools exited with code 1"):
        run_features.main(features_args(tmp_path / "ds"))
    assert not (tmp_path / "ds" / "data.csv").exists()


def test_bedtools_that_returns_nothing_is_reported(tmp_path, only_on_path):
    fake_program(only_on_path, "bedtools", "exit 0")
    with pytest.raises(ExternalToolError, match="bedtools returned nothing"):
        run_features.main(features_args(tmp_path / "ds"))


# ---------------------------------------------------------------- CheckM2


@pytest.fixture
def bins(tmp_path) -> Path:
    folder = tmp_path / "bins"
    folder.mkdir()
    (folder / "bin_0000.fasta").write_text(">c1\nACGT\n")
    return folder


def test_missing_checkm2_points_to_its_own_environment(bins, only_on_path):
    with pytest.raises(ExternalToolError) as err:
        CheckM2Evaluator().score(bins)
    assert "`checkm2` was not found" in str(err.value)
    assert "pixi run evaluate" in str(err.value)


def test_checkm2_that_fails_is_reported_with_the_database_hint(bins, only_on_path):
    fake_program(only_on_path, "checkm2", "echo 'DIAMOND database not found' >&2; exit 1")
    with pytest.raises(ExternalToolError) as err:
        CheckM2Evaluator().score(bins)
    assert "CheckM2 exited with code 1" in str(err.value)
    assert "database --download" in str(err.value)


def test_checkm2_that_writes_no_report_is_reported(bins, only_on_path):
    fake_program(only_on_path, "checkm2", "exit 0")
    with pytest.raises(ExternalToolError, match="wrote no quality_report.tsv"):
        CheckM2Evaluator().score(bins)


def test_a_working_checkm2_is_read_and_told_the_bin_file_extension(bins, only_on_path, tmp_path):
    seen = tmp_path / "arguments.txt"
    fake_program(
        only_on_path,
        "checkm2",
        f'echo "$@" > {seen}\n'
        'while [ "$1" != "-o" ]; do shift; done\n'
        'printf "Name\\tCompleteness\\tContamination\\nbin_0000\\t91.5\\t1.2\\n" '
        '> "$2/quality_report.tsv"',
    )
    scores = CheckM2Evaluator(threads=2).score(bins)
    assert isinstance(scores, pd.DataFrame)
    assert scores.loc["bin_0000", "completeness"] == 91.5
    assert scores.loc["bin_0000", "contamination"] == 1.2
    arguments = seen.read_text().split()
    assert arguments[0] == "predict"
    assert arguments[arguments.index("-x") + 1] == ".fasta"
    assert arguments[arguments.index("--threads") + 1] == "2"


def test_fake_programs_are_really_what_is_started(only_on_path):
    # Guards the tests above: if PATH were not honoured they would test nothing.
    assert os.environ["PATH"] == str(only_on_path)
    assert external.report()[0].path is None
