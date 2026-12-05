# Installation

MegoBin is a framework you change (new encoders, losses, binners), so it is installed from a clone of the repository, in *editable* mode: the environment points at your folder, and an edit takes effect on the next run without reinstalling.

Two kinds of things have to be installed:

| What | Listed in | Installed by |
|---|---|---|
| Python packages (PyTorch, Hydra, scikit-learn, ...) | `pyproject.toml` | pixi |
| Programs that are not Python packages (HMMER, bedtools, samtools, prodigal, CheckM2) | `pixi.toml` | pixi, from conda-forge and bioconda |

Python 3.11 or newer. Supported and checked on every change: Mac with Apple Silicon and 64-bit Linux (see [What is checked](#what-is-checked)).

## Clone

```bash
git clone https://github.com/Tinnifo/MegoBin.git
cd MegoBin
```

## Install with pixi

[pixi](https://pixi.sh/latest/#installation) is a single program; install it once with the command on its website. Then:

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

CheckM2 pins package versions that do not fit next to the training stack, so it has an environment of its own. It is only needed for `megobin.evaluate`, never for a run.

```bash
pixi run -e checkm2 checkm2 database --download     # once, about 3 GB
pixi run evaluate bins_dir=outputs/<date>/<time>/bins
```

`pixi run evaluate` runs `python -m megobin.evaluate` in the default environment and starts CheckM2 from the `checkm2` environment (`evaluator.command=[pixi,run,-e,checkm2,checkm2]`).

## Without pixi

pixi reads ordinary conda packages, so the same environment can be built by hand with conda. This route is not pinned by a lock file and is not checked automatically.

```bash
conda create -n megobin -c conda-forge -c bioconda python=3.11 hmmer bedtools samtools
conda activate megobin
pip install -e ".[dev]"
python -m megobin.testrun
```

The Python packages alone also install with `pip install -e ".[dev]"` into any Python 3.11 environment. That is enough for the test run and the tests. A real run with the marker-aware DBSCAN binner also needs `hmmsearch` on your PATH, and `megobin.features.run_features` needs `bedtools`.

## The test run

```bash
pixi run testrun                 # or: python -m megobin.testrun
pixi run testrun --out testrun   # keep the dataset and the run folder
```

It builds a small made-up dataset with a known answer (3 genomes, 12 contigs each), runs the `semibin2_longread` experiment on it and checks that the 3 genomes come back as 3 clean bins:

```
bin    contigs   genomes in the bin
0           12   genome3
1           12   genome2
2           12   genome1

  [ok] the run finished with status OK
  [ok] 3 bins were written (got 3)
  [ok] every bin holds contigs of one genome only
  [ok] all 36 contigs were binned (got 36)

Test run passed.
```

The marker genes are given as a table, so it needs neither `hmmsearch` nor CheckM2. A pass means the installation works. It says nothing about binning quality on real data.

## Optional extras

| Extra | Install | For |
|---|---|---|
| `dev` | `pip install -e ".[dev]"` (included by pixi) | pytest, mypy, ruff, black |
| `workflow` | `pip install -e ".[workflow]"` | Snakemake, for `hpc/Snakefile` |

## External programs

| Program | Used by | In the pixi environment |
|---|---|---|
| [`hmmsearch`](http://hmmer.org/documentation.html) (HMMER 3) | marker genes for the DBSCAN binner (`megobin/utils/markers.py`) | yes |
| `bedtools`, `samtools` | `megobin.features.run_features` (depth from BAM files) | yes |
| [`prodigal`](https://github.com/hyattpd/Prodigal) | only with `binner.orf_finder=prodigal` | yes |
| [`FragGeneScan`](https://sourceforge.net/projects/fraggenescan/) | only with `binner.orf_finder=fraggenescan` | no; install it yourself |
| [`CheckM2`](https://github.com/chklovski/CheckM2) | `python -m megobin.evaluate` | yes, in the `checkm2` environment |

The default `orf_finder=fast-naive` is pure Python ([megobin/utils/naive_orffinder.py](../../megobin/utils/naive_orffinder.py)) and needs no external program.

The marker HMM database (107 single-copy marker genes) is [megobin/utils/marker.hmm](../../megobin/utils/marker.hmm), taken verbatim from [SemiBin](https://github.com/BigDataBiology/SemiBin/blob/main/SemiBin/marker.hmm).

To skip the marker step entirely, pass `+binner.contig_to_marker={}` on the command line. DBSCAN then runs without marker-based bin selection, so this is for plumbing tests, not real runs.

## Changing the dependencies

- A Python package: edit `dependencies` in `pyproject.toml`, then run `pixi lock`.
- A program that is not a Python package: edit `pixi.toml`, then run `pixi lock`.
- Commit `pixi.lock` together with the change. On a machine without an NVIDIA driver, run `CONDA_OVERRIDE_CUDA=12 pixi lock` so the `gpu` environment can be solved too.

## What is checked

`.github/workflows/ci.yml` runs on every pull request and on `main`:

| Check | Mac (Apple Silicon) | Linux |
|---|---|---|
| pixi default environment: test run, tests | yes | yes, plus the type check |
| pixi `checkm2` environment installs and starts | yes | yes |
| Python packages of `pyproject.toml` alone (installed with pip): test run | no | yes |

The last row guards the dependency list itself: pixi brings extra packages along with PyTorch, so only an install from `pyproject.toml` alone shows that nothing is missing from it.

Not checked automatically: the `gpu` environment (the runners have no GPU), a real CheckM2 scoring (the database is not downloaded), the conda route, Intel Macs, Windows, and `environment.def`.

## Apptainer / Singularity

`environment.def` in the repository root predates this page. It has not been updated or tested with the current dependency list, so treat it as a starting point, not a working recipe.
