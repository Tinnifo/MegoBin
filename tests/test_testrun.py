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


def test_bins_by_genome_lists_each_bin_with_its_genomes():
    import numpy as np

    from megobin.ports import Bins

    genome_of = {"a1": 0, "a2": 0, "b1": 1, "b2": 1, "c1": 2}
    bins = Bins(labels=np.array([0, 0, 0, 1, -1]), names=np.array(list(genome_of)))
    table = testrun.bins_by_genome(bins, genome_of)

    assert table.to_dict("records") == [
        # bin 0 mixes two genomes; bin 1 is pure; c1 has no bin and is not listed
        {"bin": 0, "contigs": 3, "genomes": "genome1, genome2", "n_genomes": 2},
        {"bin": 1, "contigs": 1, "genomes": "genome2", "n_genomes": 1},
    ]


def test_bins_by_genome_with_no_bins_is_an_empty_table():
    import numpy as np

    from megobin.ports import Bins

    table = testrun.bins_by_genome(Bins(labels=np.array([-1]), names=np.array(["a1"])), {"a1": 0})
    assert len(table) == 0
    assert list(table.columns) == ["bin", "contigs", "genomes", "n_genomes"]


def test_recovers_genomes_only_for_the_exact_answer(tmp_path):
    import numpy as np

    from megobin.ports import Bins

    genome_of, _ = testrun.make_dataset(tmp_path / "ds")
    names = np.array(list(genome_of))
    right = np.array([genome_of[n] for n in names])

    def table(labels):
        return testrun.bins_by_genome(Bins(labels=labels, names=names), genome_of)

    assert testrun.recovers_genomes(table(right))
    # Bin numbers carry no meaning: any renaming of the three bins is as good.
    assert testrun.recovers_genomes(table((right + 1) % 3))

    one_missing = right.copy()
    one_missing[0] = -1
    assert not testrun.recovers_genomes(table(one_missing))

    merged = np.where(right == 2, 1, right)
    assert not testrun.recovers_genomes(table(merged))

    split = right.copy()
    split[:6] = 3
    assert not testrun.recovers_genomes(table(split))
