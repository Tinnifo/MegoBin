"""The installation check (`python -m megobin.testrun`) must itself keep working."""

from megobin import testrun


def test_dataset_has_one_complete_marker_set_per_genome(tmp_path):
    genome_of, markers = testrun.make_dataset(tmp_path / "ds")
    assert len(genome_of) == testrun.N_GENOMES * testrun.CONTIGS_PER_GENOME
    for g in range(testrun.N_GENOMES):
        found = [m for name, ms in markers.items() if genome_of[name] == g for m in ms]
        assert len(found) == len(set(found)) == testrun.N_MARKERS
    for name in ("data.csv", "data_split.csv", "contigs.fasta"):
        assert (tmp_path / "ds" / name).exists()


def test_testrun_recovers_the_three_genomes(tmp_path):
    assert testrun.run(tmp_path, seed=42)
