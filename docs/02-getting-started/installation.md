# Installation

MegoBin is a framework you change (new encoders, losses, binners), so it is installed from a clone of the repository, in *editable* mode: the environment points at your folder, and an edit takes effect on the next run without reinstalling. To run a numbered release as it is, without a clone, see [From PyPI](#from-pypi).

Two kinds of things have to be installed:

| What | Listed in | Installed by |
|---|---|---|
| Python packages (PyTorch, Hydra, scikit-learn, ...) | `pyproject.toml` | pixi |
| Programs that are not Python packages (HMMER, bedtools, samtools, prodigal, CheckM2) | `pixi.toml` | pixi, from conda-forge and bioconda |

MegoBin needs Python 3.11 or newer. It is supported on a Mac with Apple Silicon and on 64-bit Linux. On both, the install from the clone with pixi is checked on every change, and pixi builds the environment for these two systems only (`platforms` in `pixi.toml`). Other systems, such as a Mac with an Intel processor or Windows, have not been tried. [What is checked](#what-is-checked) lists what the checks cover and what they leave out.

## Clone

```bash
git clone https://github.com/Tinnifo/MegoBin.git
cd MegoBin
```

The first command copies the repository into a new folder `MegoBin`, and the second goes into it. On a Mac that has not used git before, `git` opens a window that offers to install Apple's command line developer tools. Accept it, wait until the installation has finished, and type the two commands again.

## Install with pixi

[pixi](https://pixi.sh/latest/#installation) is a single program. Install it once, with this command or, if you use Homebrew, with `brew install pixi`:

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

Open a new terminal afterwards, so that the `pixi` command is found. A new terminal starts in your home folder, so go into the MegoBin folder again first (`cd MegoBin`, if you cloned it into your home folder). Then build the environment and check it:

```bash
pixi install
pixi run testrun
```

`pixi install` builds the environment in the folder `.pixi/` from `pixi.lock`. That file pins the exact version of every package, so everyone gets the same environment. `pixi run testrun` checks that the installation works and takes about a minute. [The test run](#the-test-run) shows what it prints.

Use the environment in one of two ways. Put `pixi run` in front of a command:

```bash
pixi run python megobin/pipeline.py --config-name experiment/semibin2_longread dataset.path=data/mydata
```

Or open a shell inside the environment with `pixi shell`, and type the commands there without `pixi run`. In the command above, `data/mydata` stands for the folder of a dataset of your own. Step 2 of the [README](../../README.md#2-run-an-experiment-on-your-data) shows how that folder is made.

The default environment uses the CPU build of PyTorch and works the same on a Mac and on Linux.

### GPU (Linux with an NVIDIA card)

```bash
pixi run -e gpu python megobin/pipeline.py --config-name experiment/semibin2_longread dataset.path=data/mydata
```

The `gpu` environment is the default one with the CUDA build of PyTorch. It needs an NVIDIA driver; check with `pixi run -e gpu python -c "import torch; print(torch.cuda.is_available())"`. On a login node without a GPU, build it with `CONDA_OVERRIDE_CUDA=12 pixi install -e gpu`.

### CheckM2 (scoring bins)

CheckM2 pins package versions that do not fit next to the training stack, so it has an environment of its own. Only `megobin.evaluate` needs it. A run does not. The first command below downloads CheckM2's database, about 3 GB, and is needed only once. The second scores the bins of one run. A run writes to a folder `outputs/<date>/<time>/`, named after the date and the time at which it started, and `2026-04-23/14-27-51` in the command is an example: put the date and time of your own run in its place.

```bash
pixi run -e checkm2 checkm2 database --download
pixi run evaluate bins_dir=outputs/2026-04-23/14-27-51/bins
```

`pixi run evaluate` runs `python -m megobin.evaluate` in the default environment and starts CheckM2 from the `checkm2` environment (`evaluator.command=[pixi,run,-e,checkm2,checkm2]`). pixi starts it in the folder of the clone, wherever inside the clone you type it. So a `bins_dir` that does not start with `/` is read from the clone folder, and the scores go to a new `outputs/<date>/<time>/` there, named after the date and time of the scoring, as `quality.tsv` and `evaluation.json`.

### Other experiment trackers (MLflow, Weights & Biases)

TensorBoard is in the default environment. MLflow and Weights & Biases are optional and live in the `tracking` environment, which is the default environment plus those two packages:

```bash
pixi run -e tracking python megobin/pipeline.py --config-name experiment/semibin2_longread dataset.path=data/mydata logger=mlflow
```

See [choosing a tracker](../05-experiment-tracking/choosing-a-tracker.md).

### Notebooks

Two marimo notebooks make a new experiment from start to finish. They live in the `notebooks` environment, which is the default environment plus marimo and matplotlib. Each command opens one notebook:

| Command | Its notebook |
|---|---|
| `pixi run notebook-binner` | swaps a large part: the binner |
| `pixi run notebook-loss` | swaps a small part: the loss inside the Encoder slot |

See [the notebooks](../04-tutorials/notebooks.md).

## Without pixi

pixi reads ordinary conda packages, so the same environment can be built by hand with conda. Type the four commands one after the other, in the folder of [the clone](#clone). This route is not pinned by a lock file and is not checked automatically. If `conda` is not found, [With conda](#with-conda-the-package-and-the-outside-programs) below says how to get it.

```bash
conda create -n megobin-dev -c conda-forge -c bioconda python=3.11 pip hmmer prodigal bedtools samtools
conda activate megobin-dev
pip install -e ".[dev]"
python -m megobin.testrun --require-programs
```

The first command makes an environment with Python, `pip` and the same outside programs as the pixi environment. conda shows what it will install and asks `Proceed ([y]/n)?`. Type `y`. The environment is named `megobin-dev` so that it can exist next to the environment `megobin` of a release from PyPI. The second command switches the terminal to it, which every new terminal needs again. The third installs MegoBin from the clone in editable mode, with the tools for testing. The fourth is the test run in its strict form: with `--require-programs` it fails when `hmmsearch` or `bedtools` is missing.

With this environment active, the README's commands are typed without `pixi run` in front, for example `python megobin/pipeline.py ...`. The commands with `-e`, the two notebook commands and `pixi run evaluate` use environments that only pixi builds. For the other trackers, `pip install -e ".[mlflow]"` or `pip install -e ".[wandb]"` puts the tracker into this environment. Scoring needs pixi or a CheckM2 of your own (see [Using the package](#using-the-package)). The notebooks have been run with pixi only.

The Python packages alone also install with `pip install -e ".[dev]"` into any environment with Python 3.11 or newer. That is enough for the tests and for the test run without `--require-programs`. A real run with the marker-aware DBSCAN binner also needs the program `hmmsearch`, and `megobin.features.run_features` needs `bedtools`. Both have to be installed where the terminal finds them, which is the case when typing `hmmsearch -h` prints its help.

## From PyPI

Numbered releases of MegoBin are on [PyPI](https://pypi.org/project/megobin/), the public index where `pip` looks for Python packages. A release installs as an ordinary package, without a clone. Use this route when you want a numbered version, so that you can name the exact version behind a result. The clone with pixi runs MegoBin as it is too, and it is the better tried route: it is checked on every change, on a Mac and on Linux, and it also scores bins, which the package alone does not. To change MegoBin, use the clone.

`pip` installs Python packages only. HMMER (the program `hmmsearch`) and bedtools are not Python packages, so `pip` cannot bring them. That leaves two ways to install a release:

| Way | What it installs | Use it for |
|---|---|---|
| [With conda](#with-conda-the-package-and-the-outside-programs) | Python, MegoBin and the outside programs (HMMER, bedtools, prodigal, samtools) | runs on your own data |
| [With pip alone](#with-pip-alone-the-python-packages) | MegoBin, into a Python that you already have | a first look, on the made-up dataset of the test run |

Before a release is uploaded, its package is built, installed with `pip` alone on Linux and put through the test run. The download from PyPI, the conda way and an install on a Mac are not checked automatically ([What is checked](#what-is-checked) has the list). No lock file fixes the versions of the other packages here, so conda and `pip` take the newest ones that fit on the day you install.

### With conda: the package and the outside programs

This way needs conda. `conda --version` prints a version number when conda is installed. If the command is not found, install Miniforge, which brings conda. These two commands download its installer and start it. They are the ones of [Miniforge's own instructions](https://github.com/conda-forge/miniforge#install):

```bash
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh
```

The installer asks you to press Enter, shows its license (the space bar pages through it) and asks whether you accept it. It then asks where to install, and Enter keeps its proposal, the folder `miniforge3` in your home folder. Its last question is whether to initialize conda for your shell. Type `yes` there: the default is no, and a terminal finds `conda` only after that step. Open a new terminal when the installer has finished.

If `conda` is still not found then, make up for the step with `~/miniforge3/bin/conda init zsh` and open a new terminal once more. That command is for zsh, the shell of the Mac's terminal. Where the terminal runs bash, as on most Linux systems, write `bash` in place of `zsh`.

Then type these four commands, one after the other:

```bash
conda create -n megobin -c conda-forge -c bioconda python=3.11 pip hmmer prodigal bedtools samtools
conda activate megobin
pip install megobin
python -m megobin.testrun --require-programs
```

The first command makes an environment named `megobin` with Python 3.11, `pip` and the outside programs. conda shows what it will install and asks `Proceed ([y]/n)?`. Type `y`. The second command switches the terminal to that environment: the prompt then starts with `(megobin)`, and `python` and `pip` are the ones of the environment. The third installs the newest release of MegoBin into it. The fourth checks the installation and takes about a minute. When the installation works, its last line is `Test run passed.` ([The test run](#the-test-run) shows the whole output). With `--require-programs` it fails when `hmmsearch` or `bedtools` is missing.

### With pip alone: the Python packages

This way needs Python 3.11 or newer on your computer. `python3 --version` shows what you have. If it shows an older version, or if `python3` is not found, take the conda way. On a Mac, `python3` can open a window that offers to install Apple's command line developer tools. You can close it and take the conda way, which brings a Python of its own.

```bash
python3 -m venv ~/megobin-env
source ~/megobin-env/bin/activate
pip install megobin
python -m megobin.testrun
```

The first command makes a new, empty Python environment in the folder `megobin-env` in your home folder. The second switches the terminal to it: the prompt then starts with `(megobin-env)`, and `python` and `pip` are the ones of the environment. The third installs the newest release of MegoBin into it. The fourth checks the installation and takes about a minute.

The test run passes, with `Test run passed.` as its last line, and its list of outside programs shows what is missing:

```
Outside programs:
  hmmsearch  MISSING
             used for finding marker genes for the DBSCAN binner
  bedtools   MISSING
             used for reading depth from BAM files (megobin.features.run_features)
  prodigal   not here (optional)
             used for gene finding, only with binner.orf_finder=prodigal
  checkm2    not here (optional)
             used for scoring bins (megobin.evaluate); lives in the separate `checkm2` environment
```

`MISSING` marks the two programs that a run on your own data needs: a run with the marker-aware DBSCAN binner stops without `hmmsearch`, and `megobin.features.run_features` stops without `bedtools`. So this way is enough to watch MegoBin bin the made-up dataset. For your own data, take the conda way. The two installs can exist side by side. `deactivate` leaves the environment of this way, and the folder `megobin-env` can be deleted when you no longer want it.

### Using the package

The environment has to be active in every new terminal: type `conda activate megobin`, or `source ~/megobin-env/bin/activate`. If the terminal answers `command not found: python`, or Python answers `No module named megobin`, the environment is not active. `conda deactivate` leaves the conda environment again.

Type the commands outside a clone of the repository. In the folder of a clone, `python -m megobin...` takes the code of the clone in place of the installed release.

`pip show megobin` prints the installed version. `pip install megobin==0.1.0` installs release 0.1.0 exactly, in place of the version that is there. The PyPI page lists the releases.

The package carries MegoBin's config files, the YAML files that describe the experiments and their parts (`configs/` in the repository). So the commands need no clone and work from any folder. A run writes its record to `outputs/<date>/<time>/` under the folder you start it from, and a relative path such as `dataset.path=data/mydata` is read from that folder too.

The README writes its commands for the clone, and its steps 2 to 5 say what each command does. With the package the commands are typed as in this table, where `...` stands for the rest of a command, which stays as it is in the README:

| In the README | With the package from PyPI |
|---|---|
| `pixi run testrun` | `python -m megobin.testrun --require-programs`, or without `--require-programs` after the install with pip alone |
| `pixi run python -m megobin.features.run_features ...` | `python -m megobin.features.run_features ...`, which needs `bedtools` |
| `pixi run python megobin/pipeline.py ...` | `python -m megobin.pipeline ...` |
| `pixi run tensorboard --logdir outputs/` | `tensorboard --logdir outputs/` |
| `pixi run -e tracking python megobin/pipeline.py ... logger=mlflow` | first `pip install "megobin[mlflow]"`, once, then `python -m megobin.pipeline ... logger=mlflow`. For `logger=wandb` the install is `pip install "megobin[wandb]"` |
| `pixi run evaluate ...` and `pixi run -e checkm2 ...` | these need the clone and pixi, or a CheckM2 of your own, see below |
| `pixi run test`, `test-cov`, `lint`, `typecheck` and the notebook commands | these need the clone |

The run of the README's step 2, for example, becomes:

```bash
python -m megobin.pipeline --config-name experiment/semibin2_longread dataset.path=data/mydata
```

Scoring bins needs CheckM2, which neither way of installing a release brings. `python -m megobin.evaluate` starts CheckM2, and CheckM2 pins package versions that do not fit next to MegoBin's, so it needs an environment of its own. MegoBin sets that environment up with pixi, in the clone. So for scoring, get the clone and pixi as in [Clone](#clone) and [Install with pixi](#install-with-pixi). `pixi install` and `pixi run testrun` can be left out for this, because pixi builds what the scoring needs when it first runs. Then type these two commands in the clone folder. The first downloads CheckM2's database, about 3 GB, and is needed only once. The second names the bins by their full path:

```bash
pixi run -e checkm2 checkm2 database --download
pixi run evaluate bins_dir=$HOME/projects/run1/outputs/2026-04-23/14-27-51/bins
```

In this example the run was started in the folder `projects/run1` of the home folder, and `2026-04-23/14-27-51` is the date and time of that run. Put the path of your own run in its place. Write `$HOME` for the home folder: after an `=`, zsh, the shell of the Mac's terminal, does not replace the short form `~`. The same holds for `dataset.path=`. The scores go to a new `outputs/<date>/<time>/` in the clone folder, as [CheckM2](#checkm2-scoring-bins) describes.

A CheckM2 that is installed on your computer in another way can be used in place of pixi's. If the command `checkm2` is found in your terminal, `python -m megobin.evaluate bins_dir=...` starts it as it is. If CheckM2 is started by a longer command, name that command with `evaluator.command`. `pixi run evaluate` does this itself. In the clone, with the bins of the earlier example, it runs this command inside the pixi environment:

```bash
python -m megobin.evaluate 'evaluator.command=[pixi,run,-e,checkm2,checkm2]' bins_dir=outputs/2026-04-23/14-27-51/bins
```

The words between the brackets are the command that starts CheckM2, separated by commas and without spaces. The quotes keep the shell from reading the brackets itself. No CheckM2 other than the one of the `checkm2` environment has been tried with MegoBin.

A change that is on GitHub and not yet in a release installs with `pip install "megobin @ git+https://github.com/Tinnifo/MegoBin"`. That takes the newest state of the repository and needs `git`. Such an install carries the version number in `pyproject.toml`, which can be the number of the last release although the code is newer. So when a result depends on it, note the line that `pip freeze` prints for `megobin` as well: it ends with the id of the exact state that was installed.

How a release gets to PyPI is in [publishing a release](../08-releasing/publishing-a-release.md).

## The test run

```bash
pixi run testrun
```

With `--out testrun` at the end, the test run keeps its dataset and its run folder, in a folder `testrun`. `pixi run testrun` is short for `python -m megobin.testrun --require-programs` inside the pixi environment. Without pixi, type that command yourself, and leave out `--require-programs` where HMMER and bedtools are not installed. What the option changes is described below.

The test run does three things:

1. It builds a small made-up dataset with a known answer (3 genomes, 12 contigs each), runs the `semibin2_longread` experiment on it and checks that the 3 genomes come back as 3 clean bins. The marker genes of the made-up contigs come from a table that the test run brings along, so this part needs no `hmmsearch`. A run on your own data has no such table: both experiments use a marker-aware DBSCAN binner, which starts `hmmsearch`.
2. It lists four outside programs that MegoBin can start (`hmmsearch`, `bedtools`, `prodigal`, `checkm2`), and whether each one is found.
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

These commands are for the clone. With the package from PyPI the last two are written `pip install "megobin[mlflow]"` and `pip install "megobin[wandb]"`.

## External programs

| Program | Used by | In the pixi environment |
|---|---|---|
| [`hmmsearch`](http://hmmer.org/documentation.html) (HMMER 3) | marker genes for the DBSCAN binner (`megobin/utils/markers.py`) | yes |
| `bedtools` | `megobin.features.run_features` (depth from BAM files) | yes |
| `samtools` | not started by MegoBin; there for sorting your BAM files first (the feature step needs no index) | yes |
| [`prodigal`](https://github.com/hyattpd/Prodigal) | only with `binner.orf_finder=prodigal` | yes |
| [`FragGeneScan`](https://sourceforge.net/projects/fraggenescan/) | only with `binner.orf_finder=fraggenescan` | no; install it yourself |
| [`CheckM2`](https://github.com/chklovski/CheckM2) | `python -m megobin.evaluate` | yes, in the `checkm2` environment |

The default `orf_finder=fast-naive` is pure Python ([megobin/utils/naive_orffinder.py](../../megobin/utils/naive_orffinder.py)) and needs no external program.

The marker HMM database (107 single-copy marker genes) is [megobin/utils/marker.hmm](../../megobin/utils/marker.hmm), taken verbatim from [SemiBin](https://github.com/BigDataBiology/SemiBin/blob/main/SemiBin/marker.hmm).

If a program is missing, MegoBin says so by name, says what it is needed for and how to install it, and stops before any training (exit code 3). `python -m megobin.testrun` lists what is found.

To skip the marker step, add `+binner.contig_to_marker={}` to the run command. Without marker genes the binner cannot choose any bin: `dbscan_ensemble` then puts every contig in a bin of its own, and `dbscan_ensemble_semibin` writes no bins. So this only checks that a run goes through all its stages.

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

`.github/workflows/publish.yml` adds two checks to every pull request. The first builds the two files of a release, checks that pypi.org can show their description, installs the wheel on its own and starts the test run from it. The second fetches the built files the way the upload does. Nothing is uploaded on a pull request. See [publishing a release](../08-releasing/publishing-a-release.md).

What the tests are, and what coverage and lint mean, is in [how MegoBin is tested](../07-testing/how-megobin-is-tested.md).

Not checked automatically: the `gpu` environment (the runners have no GPU), a real CheckM2 scoring (the database is not downloaded), uploading to wandb.ai or an MLflow server, running the notebooks on molab, the two conda routes (the clone without pixi, and a release with conda), a release as it is downloaded from PyPI, Intel Macs, Windows, and `environment.def`.

The two ways of installing a release from PyPI were tried by hand on Linux with release 0.1.0. For the conda way, pixi installed the same packages from the same channels in place of conda. Neither way has been tried on a Mac. The Miniforge installer was not run for this page: what it asks is taken from the text of the installer, version 26.9.4.

## Apptainer / Singularity

`environment.def` in the repository root predates this page. It has not been updated or tested with the current dependency list, so expect to fix it before it builds.
