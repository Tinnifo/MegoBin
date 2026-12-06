# How MegoBin is tested

There are seven kinds of check. Each answers a different question, and they go from quick and narrow to slow and whole.

| Kind | The question it answers | Files | Needs |
|---|---|---|---|
| Unit tests | Does each part do what its Protocol and its contract promise? | `tests/test_interfaces.py`, `test_contracts.py`, `test_semibin2_sampler.py`, `test_semibin2_training.py`, `test_dataset_compatibility.py`, `test_loggers.py`, `test_packaging.py` | Python only |
| Docs | Can the commands in the docs be pasted into a terminal as they are? | `tests/test_docs.py` | Python only |
| Integration tests | Do the parts work together in a whole pipeline run? | `tests/test_pipeline_contracts.py`, `test_end_to_end.py`, `test_testrun.py` | Python only |
| Tests on real files | Do real FASTA and BAM files, `bedtools` and `hmmsearch` give the results we stored? | `tests/test_real_sample.py` | `bedtools`, `hmmsearch` |
| Missing and broken programs | What does a user see when an outside program is absent or fails? | `tests/test_external_tools.py` | nothing: the programs are faked |
| Notebooks | Do the two notebooks still run from start to finish and reach their result? | `tests/test_notebooks.py` | the `notebooks` environment (marimo, matplotlib) |
| Test run | Does *this installation* work? | `python -m megobin.testrun` | Python; HMMER and bedtools with `--require-programs` |

A unit test builds its input in memory and checks one part. An integration test runs the pipeline from a dataset folder to bins. Both kinds are needed, because a part can be correct alone and still not fit its neighbour.

## Running the checks

| Command | What it runs |
|---|---|
| `pixi run test` | all tests, about a minute |
| `pixi run test-cov` | the same, plus the coverage table (see below) |
| `pixi run lint` | ruff: unused imports, undefined names, risky patterns |
| `pixi run typecheck` | mypy: do the components fit their Protocols? |
| `pixi run testrun` | the installation check |
| `pixi run pytest tests/test_real_sample.py` | one file |
| `pixi run pytest -k hmmsearch` | every test with "hmmsearch" in its name |
| `pixi run -e notebooks pytest tests/test_notebooks.py` | the notebooks, a few minutes |

The notebook tests are skipped in the default environment, because marimo is only in the `notebooks` environment. See [the notebooks](../04-tutorials/notebooks.md#how-the-notebooks-are-checked).

Without pixi, `pytest`, `ruff check megobin tests` and `mypy megobin` do the same after `pip install -e ".[dev]"`.

## The stored sample and the expected results

Most tests make up their input, so they never read a file the way a user's run does. `tests/data/semibin_single_sample/` holds a small sample in real file formats: 40 contigs in a FASTA file and one sorted BAM file. It is copied from SemiBin's own test data (MIT license, credited in the README of that folder). The sample is constructed, so it can show that the programs and file formats work but cannot measure how good the bins are.

Next to it, `expected/` holds results that were checked once and stored:

| File | What it is | Compared how |
|---|---|---|
| `data.csv` | k-mer frequencies, and mean and variance of the read depth, per contig | numbers equal within 1e-6 |
| `data_split.csv` | k-mer frequencies of the two halves of each contig | numbers equal within 1e-6 |
| `markers.tsv` | the marker genes `hmmsearch` finds on each contig | exactly equal |

Every test run computes these again and compares. If someone changes the feature step and a number moves, the test fails and names the file. This is the idea of an expected-results file (also called a golden file): the stored file is the definition of "unchanged".

When you change the feature step or marker calling on purpose, rewrite the files and read the difference before you commit, because the difference is exactly the change in behaviour:

```bash
pixi run python tests/update_expected.py
git diff tests/data/semibin_single_sample/expected
```

The trained model and the bins are not stored as expected results. Training gives slightly different numbers on a Mac and on Linux, so an exact comparison would fail for no good reason. Those tests check properties instead: the run ends with status `OK`, every contig is in at most one bin, each bin is at least `minfasta` long, the loss goes down.

## Tests that need an outside program

`bedtools` and `hmmsearch` are not Python packages. pixi installs them; `pip` does not. So a test that starts one of them begins with `require_program("hmmsearch")` (from `tests/conftest.py`), which does one of three things:

| Situation | What happens |
|---|---|
| the program is installed | the test runs |
| it is missing, after a plain `pip install` | the test is skipped, with the reason shown |
| it is missing inside the pixi environment | the test fails |

The third row is there because a skipped test looks like a passing one. The pixi environment is meant to contain these programs (`pixi.toml` sets `MEGOBIN_EXTERNAL_TOOLS=required`), so a missing program there is a fault, and the test reports it as one.

## Missing and broken programs

`tests/test_external_tools.py` puts a fake program first on `PATH`, a two-line shell script that exits with an error, writes nothing, or writes half a file. Or it empties `PATH` so the program is not found. Then it checks what MegoBin does:

- the error names the program, says what it is needed for and how to install it (`megobin.utils.external.ExternalToolError`);
- a missing `hmmsearch` stops a run before training starts. The pipeline asks every stage which programs it will start and looks them up right after the contract check. `status.json` then says `ERROR` with the message, and the command line exits with code 3;
- a program that fails leaves no half-written result behind that a later run could mistake for a finished one;
- `hmmsearch` finding no marker genes at all is not an error: the binner goes on without markers.

## Commands in the docs

`tests/test_docs.py` reads the README, the pages in `docs/` and the notebooks, and fails when a shell block holds a `#` comment. The reason is zsh, the shell of a Mac. At the prompt it does not treat `#` as the start of a comment unless the user has switched that on. A comment after a command then reaches the command as more words, so `pixi install  # CPU by default` stops with `unexpected argument '#'`. What a comment would say goes into the text beside the block, or into a table.

## Coverage

Coverage is the share of the lines in `megobin/` that the tests run. `pixi run test-cov` prints it per file, with the line numbers that no test reached.

- Measured on 2026-12-05: 71% of all lines, and above 85% for the pipeline, the contracts, the stages, the trainers and the binner.
- The low files are utilities ported from SemiBin for modes MegoBin's tests do not use yet (several samples at once, prodigal, compressed FASTA): `megobin/utils/SemiBin_utils.py`, `megobin/features/feature_merge.py`, `megobin/utils/orffinding.py`.
- The floor is 65% (`fail_under` in `pyproject.toml`). `pixi run test-cov` fails below it, so coverage cannot drop without someone deciding that it may. Raise the floor when coverage rises.

Coverage tells you which lines ran and nothing about whether the results were right. A file at 100% can still be wrong, and a file at 20% is mostly unchecked.

## Lint

`pixi run lint` runs [ruff](https://docs.astral.sh/ruff/), which reads the code without running it and reports things like an unused import, a name that is never defined, or a file opened and never closed. The rules are ruff's default set. The exceptions are written down with their reasons in `pyproject.toml` under `[tool.ruff]`: one rule is off because components declare their contracts as class-level dicts on purpose, and the files ported from SemiBin are excused from style-only rules.

## What runs automatically

`.github/workflows/ci.yml` runs all of this on every pull request and on `main`, on a Mac and on Linux. The table is in [installation.md](../02-getting-started/installation.md#what-is-checked).

`.github/workflows/publish.yml` builds the package on every pull request, as a release would, and installs and runs it. [Publishing a release](../08-releasing/publishing-a-release.md) describes it.

## Where the ideas come from

| Idea | Seen in | Here |
|---|---|---|
| A small stored sample in real formats | SemiBin2 (`test/`, `integration-tests/`) | `tests/data/semibin_single_sample/` |
| Fake outside programs that fail on purpose | SemiBin2 (`test/test_external_tools.py`) | `tests/test_external_tools.py` |
| A report of which programs are installed | SemiBin2 (`SemiBin2 check_install`) | printed by `python -m megobin.testrun` |
| Expected-results files compared on every run | Binette (functional tests) | `expected/` and `tests/update_expected.py` |
| Coverage and lint in the automatic checks | Binette | `pixi run test-cov`, `pixi run lint` |
| A test run that ships with the tool | CheckM2 (`checkm2 testrun`), SemiBin2 | `python -m megobin.testrun` |

One borrowed idea is not here yet: Binette installs its *published* package on a schedule to see that it still installs. MegoBin has no published package yet, so there is nothing to install on a schedule. On every pull request the checks build the package, install it and start the test run from it.

## What is not tested

- Binning quality on real metagenomes. The test data are made up or constructed.
- The `gpu` environment (the automatic checks run on machines without a GPU).
- A real CheckM2 scoring. Its database is about 3 GB and is not downloaded; CheckM2 is replaced by a fake program in the tests.
- Features from several samples at once, and the `prodigal` and `fraggenescan` gene finders.
- Uploading to Weights & Biases or to an MLflow server. Both trackers are tested against local storage only.
- Running the notebooks on molab. They are run on a Mac and on Linux in the `notebooks` environment.
