# A small real-format sample

`input.fasta` and `input.sorted.bam` are copied unchanged from the SemiBin
repository, folder `test/single_sample_data/`
(<https://github.com/BigDataBiology/SemiBin>). SemiBin is distributed under the
MIT license, Copyright (c) 2020-2026 SemiBin Authors; the license text is in
`LICENSE-SemiBin.txt` next to this file.

What is in it:

- 40 contigs of exactly 20,000 bp, in four groups of ten (`g1k_0` ... `g4k_9`).
  The sample is constructed (no community was sequenced for it). It gives the
  programs real file formats to read, and it cannot be used to measure binning
  quality.
- one sorted BAM file. Reads map to 28 of the 40 contigs; the other 12 have
  no reads, which the feature step has to cope with.

What it is used for (`tests/test_real_sample.py`):

- the feature step (`megobin.features.run_features`) reads the FASTA and the
  BAM file, the BAM through `bedtools`;
- marker genes are called with the real `hmmsearch`;
- one short pipeline run goes from these files to bins.

## `expected/`

Results that were checked once and are compared against on every test run:

| file | made by | compared how |
|---|---|---|
| `data.csv` | `run_features` (k-mer frequencies, depth mean and variance) | numbers within 1e-6 |
| `data_split.csv` | `run_features` (k-mer frequencies of the two halves of each contig) | numbers within 1e-6 |
| `markers.tsv` | `hmmsearch` on the genes of each contig | exact |

If you change the feature step or marker calling on purpose, rewrite them with

    pixi run python tests/update_expected.py

and look at `git diff` before you commit: the diff is the change in behaviour.
