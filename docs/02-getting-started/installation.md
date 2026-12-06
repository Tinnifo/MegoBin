# Installation

MegoBin is a framework you change (new encoders, losses, binners), so it is installed from a clone of the repository, in *editable* mode: the environment points at your folder, and an edit takes effect on the next run without reinstalling. To run a numbered release as it is, without a clone, see [From PyPI](#from-pypi).

Two kinds of things have to be installed:

| What | Listed in | Installed by |
|---|---|---|
| Python packages (PyTorch, Hydra, scikit-learn, ...) | `pyproject.toml` | pixi |
| Programs that are not Python packages (HMMER, bedtools, samtools, prodigal, CheckM2) | `pixi.toml` | pixi, from conda-forge and bioconda |

MegoBin needs Python 3.11 or newer. It is supported, and checked on every change, on a Mac with Apple Silicon and on 64-bit Linux (see [What is checked](#what-is-checked)).

## Clone

```bash
git clone https://github.com/Tinnifo/MegoBin.git
cd MegoBin
```

## Install with pixi

[pixi](https://pixi.sh/latest/#installation) is a single program. Install it once, then open a new terminal so that the `pixi` command is found:

```bash
curl -fsSL https://pixi.sh/install.sh | sh      # or, with Homebrew: brew install pixi
```

Then, in the MegoBin folder:

```bash
pixi install         # builds the environment in .pixi/ from pixi.lock
pixi run testrun     # checks that the installation works, about a minute
```

`pixi.lock` pins the exact version of every package, so everyone gets the same environment. Use the environment in one of two ways:

```bash
pixi run python megobin/pipeline.py --config-name experiment/semibin2_longread dataset.path=data/mydata
pixi shell           # or: open a shell inside the environment and run commands as usual
```

The default environment uses the CPU build of PyTorch and works the same on a Mac and on Linux.

### GPU (Linux with an NVIDIA card)

```bash
pixi run -e gpu python megobin/pipeline.py --config-name experiment/semibin2_longread dataset.path=data/mydata
```

The `gpu` environment is the default one with the CUDA build of PyTorch. It needs an NVIDIA driver; check with `pixi run -e gpu python -c "import torch; print(torch.cuda.is_available())"`. On a login node without a GPU, build it with `CONDA_OVERRIDE_CUDA=12 pixi install -e gpu`.

### CheckM2 (scoring bins)

CheckM2 pins package versions that do not fit next to the training stack, so it has an environment of its own. Only `megobin.evaluate` needs it. A run does not.

```bash
pixi run -e checkm2 checkm2 database --download     # once, about 3 GB
pixi run evaluate bins_dir=outputs/<date>/<time>/bins
```

`pixi run evaluate` runs `python -m megobin.evaluate` in the default environment and starts CheckM2 from the `checkm2` environment (`evaluator.command=[pixi,run,-e,checkm2,checkm2]`).

### Other experiment trackers (MLflow, Weights & Biases)

TensorBoard is in the default environment. MLflow and Weights & Biases are optional and live in the `tracking` environment, which is the default environment plus those two packages:

```bash
pixi run -e tracking python megobin/pipeline.py --config-name experiment/semibin2_longread dataset.path=data/mydata logger=mlflow
```

See [choosing a tracker](../05-experiment-tracking/choosing-a-tracker.md).

### Notebooks

Two marimo notebooks make a new experiment from start to finish. They live in the `notebooks` environment, which is the default environment plus marimo and matplotlib:

```bash
pixi run notebook-binner     # swap a large part: the binner
pixi run notebook-loss       # swap a small part: the loss inside the Encoder slot
```

See [the notebooks](../04-tutorials/notebooks.md).

## Without pixi

pixi reads ordinary conda packages, so the same environment can be built by hand with conda. This route is not pinned by a lock file and is not checked automatically.

```bash
conda create -n megobin -c conda-forge -c bioconda python=3.11 hmmer bedtools samtools
conda activate megobin
pip install -e ".[dev]"
python -m megobin.testrun
```

The Python packages alone also install with `pip install -e ".[dev]"` into any Python 3.11 environment. That is enough for the test run and the tests. A real run with the marker-aware DBSCAN binner also needs `hmmsearch` on your PATH, and `megobin.features.run_features` needs `bedtools`.

## From PyPI

Numbered releases of MegoBin are on [PyPI](https://pypi.org/project/megobin/), the public index where `pip` looks for Python packages. A release installs as an ordinary package, without a clone:

```bash
python3 -m venv megobin-env                 # a new, empty Python environment; needs Python 3.11 or newer
megobin-env/bin/pip install megobin         # the newest release, or megobin==0.1.0 for one exact release
megobin-env/bin/python -m megobin.testrun   # checks the installation, about a minute
```

The package carries the config files, so `python -m megobin.testrun` and `python -m megobin.pipeline` work from any folder. `pip` installs the Python packages only, so the test run lists `hmmsearch` and `bedtools` as `MISSING`. To have them as well, make the conda environment of [Without pixi](#without-pixi) and type `pip install megobin` there in place of `pip install -e ".[dev]"`. An extra from the table in [Optional extras](#optional-extras) goes in square brackets, as in `pip install "megobin[mlflow]"`.

The README writes its commands for the clone. With the package they are typed like this, where `python` is the Python of the environment that holds the package (`megobin-env/bin/python` above):

| In the README | With the package from PyPI |
|---|---|
| `pixi run testrun` | `python -m megobin.testrun` |
| `pixi run python -m megobin.features.run_features ...` | `python -m megobin.features.run_features ...`, which needs `bedtools` |
| `pixi run python megobin/pipeline.py ...` | `python -m megobin.pipeline ...` |
| `pixi run tensorboard --logdir outputs/` | `tensorboard --logdir outputs/`, the `tensorboard` of the same environment |
| `pixi run evaluate ...` | `python -m megobin.evaluate ...`, which needs `checkm2` on your PATH |
| `pixi run test`, `lint`, `typecheck` and the notebook commands | these need the clone |

Use this route to run MegoBin as it is, and to name the exact version behind a result. To change MegoBin, use the clone. Between releases, the current state of `main` installs with `pip install "megobin @ git+https://github.com/Tinnifo/MegoBin"`.

How a release gets to PyPI is in [publishing a release](../08-releasing/publishing-a-release.md).

## The test run

```bash
pixi run testrun                 # or: python -m megobin.testrun
pixi run testrun --out testrun   # keep the dataset and the run folder
```

It does three things:

1. It builds a small made-up dataset with a known answer (3 genomes, 12 contigs each), runs the `semibin2_longread` experiment on it and checks that the 3 genomes come back as 3 clean bins.
2. It lists the outside programs MegoBin can start, and whether each one is found.
3. If `hmmsearch` is found, it runs it once on the test contigs with MegoBin's marker gene file, to see that the two work together.

```
bin    contigs   genomes in the bin
0           12   genome3
1           12   genome2
2           12   genome1

Outside programs:
  hmmsearch  found    HMMER 3.4 (Aug 2023); http://hmmer.org/
  bedtools   found    bedtools v2.31.1
  prodigal   found    Prodigal V2.6.3: February, 2016
  checkm2    not here (optional)
             used for scoring bins (megobin.evaluate); lives in the separate `checkm2` environment

  [ok] the run finished with status OK
  [ok] 3 bins were written (got 3)
  [ok] every bin holds contigs of one genome only
  [ok] all 36 contigs were binned (got 36)
  [ok] hmmsearch is installed and starts
  [ok] bedtools is installed and starts
  [ok] hmmsearch ran on the test contigs with MegoBin's marker file

Test run passed.
```

`checkm2 not here` is expected: CheckM2 lives in its own environment.

`pixi run testrun` passes `--require-programs`, so a missing or broken `hmmsearch` or `bedtools` fails the test run there, because the pixi environment is supposed to contain them. Plain `python -m megobin.testrun` only reports them. After a `pip install` without those programs it still passes, and the list shows `MISSING` for what you would need to install before a real run.

A pass means the installation works. It says nothing about binning quality on real data.

## Optional extras

| Extra | Install | For |
|---|---|---|
| `dev` | `pip install -e ".[dev]"` (included by pixi) | pytest, pytest-cov, mypy, ruff, black |
| `workflow` | `pip install -e ".[workflow]"` | Snakemake, for `hpc/Snakefile` |
| `mlflow` | `pip install -e ".[mlflow]"` (pixi: the `tracking` environment) | `logger=mlflow` |
| `wandb` | `pip install -e ".[wandb]"` (pixi: the `tracking` environment) | `logger=wandb` |

## External programs

| Program | Used by | In the pixi environment |
|---|---|---|
| [`hmmsearch`](http://hmmer.org/documentation.html) (HMMER 3) | marker genes for the DBSCAN binner (`megobin/utils/markers.py`) | yes |
| `bedtools` | `megobin.features.run_features` (depth from BAM files) | yes |
| `samtools` | not started by MegoBin; there for sorting and indexing your BAM files first | yes |
| [`prodigal`](https://github.com/hyattpd/Prodigal) | only with `binner.orf_finder=prodigal` | yes |
| [`FragGeneScan`](https://sourceforge.net/projects/fraggenescan/) | only with `binner.orf_finder=fraggenescan` | no; install it yourself |
| [`CheckM2`](https://github.com/chklovski/CheckM2) | `python -m megobin.evaluate` | yes, in the `checkm2` environment |

The default `orf_finder=fast-naive` is pure Python ([megobin/utils/naive_orffinder.py](../../megobin/utils/naive_orffinder.py)) and needs no external program.

The marker HMM database (107 single-copy marker genes) is [megobin/utils/marker.hmm](../../megobin/utils/marker.hmm), taken verbatim from [SemiBin](https://github.com/BigDataBiology/SemiBin/blob/main/SemiBin/marker.hmm).

If a program is missing, MegoBin says so by name, says what it is needed for and how to install it, and stops before any training (exit code 3). `python -m megobin.testrun` lists what is found.

To skip the marker step, pass `+binner.contig_to_marker={}` on the command line. Without marker genes the binner cannot choose any bin: `dbscan_ensemble` then puts every contig in a bin of its own, and `dbscan_ensemble_semibin` writes no bins. So this only checks that a run goes through all its stages.

## Changing the dependencies

- A Python package: edit `dependencies` in `pyproject.toml`, then run `pixi lock`.
- A program that is not a Python package: edit `pixi.toml`, then run `pixi lock`.
- Commit `pixi.lock` together with the change. On a machine without an NVIDIA driver, run `CONDA_OVERRIDE_CUDA=12 pixi lock` so the `gpu` environment can be solved too.

## What is checked

`.github/workflows/ci.yml` runs on every pull request and on `main`:

| Check | Mac (Apple Silicon) | Linux |
|---|---|---|
| pixi default environment: test run (with HMMER and bedtools required), all tests with coverage | yes | yes, plus lint and the type check |
| pixi `tracking` environment: the tracker tests (TensorBoard, MLflow, Weights & Biases offline) | yes | yes |
| pixi `notebooks` environment: both notebooks run from start to finish and reach their result | yes | yes |
| pixi `checkm2` environment installs and starts | yes | yes |
| Python packages of `pyproject.toml` alone (installed with pip, no HMMER or bedtools): test run and tests, then the test run once more from the built package | no | yes |

The last row guards three things. It guards the dependency list itself: pixi brings extra packages along with PyTorch, so only an install from `pyproject.toml` alone shows that nothing is missing from it. It shows that MegoBin behaves well without the outside programs: the test run reports them as missing, and the tests that need them are skipped instead of failing. And it shows that the built package carries its config files: the package is installed in place of the editable one, and the test run is started from another folder.

`.github/workflows/publish.yml` adds two checks to every pull request. It builds the two files of a release, checks that pypi.org can show their description, installs the wheel on its own and starts the test run from it, and then fetches the files the way the upload does. Nothing is uploaded on a pull request. See [publishing a release](../08-releasing/publishing-a-release.md).

What the tests are, and what coverage and lint mean, is in [how MegoBin is tested](../07-testing/how-megobin-is-tested.md).

Not checked automatically: the `gpu` environment (the runners have no GPU), a real CheckM2 scoring (the database is not downloaded), uploading to wandb.ai or an MLflow server, running the notebooks on molab, the conda route, Intel Macs, Windows, and `environment.def`.

## Apptainer / Singularity

`environment.def` in the repository root predates this page. It has not been updated or tested with the current dependency list, so expect to fix it before it builds.
