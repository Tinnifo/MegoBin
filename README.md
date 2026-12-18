# MegoBin

[![PyPI](https://img.shields.io/pypi/v/megobin)](https://pypi.org/project/megobin/)
[![CI](https://github.com/Tinnifo/MegoBin/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Tinnifo/MegoBin/actions/workflows/ci.yml)
[![Python](https://img.shields.io/pypi/pyversions/megobin)](https://pypi.org/project/megobin/)
[![License](https://img.shields.io/pypi/l/megobin)](LICENSE)
[![Hydra](https://img.shields.io/badge/config-Hydra-blue)](https://hydra.cc/)
[![marimo](https://img.shields.io/badge/notebooks-marimo-green)](https://marimo.io/)

<p align="center"><img src="msc/pipeline.png" width="840" alt="MegoBin pipeline, left to right: contigs pass through the Features, Encoder, Filter and Binner slots to give bins, with an optional Refiner; the Evaluator is a separate entry point that scores completeness and contamination. Each slot is drawn as a stack of cards because its part can be swapped: above the Encoder slot, which holds SemiBin2, an UncertainGen encoder card is shown with a swap arrow."></p>

MegoBin is a modular research pipeline for metagenomic binning. It is built from slots. A slot is a place that takes one part, and the part can be swapped. The encoder and the binner are two of the slots, and the table below lists them all.

A slot is defined by a Python `Protocol` and filled through a [Hydra](https://hydra.cc/) YAML config. You can add / swap a new part by writing one Python file (a file written to follow the base protocol for that slot) and one config (for that part), plus a test (that runs as part of the CI/CD pipeline).

This page is laid out in the four phases of George Pólya's *How to Solve It*:

- **Understand the problem** (what is your experiment?)
- **Plan** (implement the parts needed to run the experiment)
- **Carry out the plan** (check the installation and run experiments, all from the command line)
- **Look back** (review the output / results of your experiment)

## Understand the problem

In MegoBin a method is a chain of parts that turns contigs (input data) into bins (final clusters), and a new method is an existing chain in which one or more parts are added or swapped by you.

Each slot is a `@runtime_checkable` Protocol, and a config selects a part by name. The names (for a part) are the YAML files in the slot's config folder.

For example, if you want to find what binners you have to work with, you can look in the config folder `configs/binner`. In there is a YAML file called `configs/binner/dbscan_ensemble.yaml`. This config file sets the binner part in the binner slot to the DBSCAN ensemble binner from SemiBin2. To see all the binners without looking through the files, run `ls configs/binner` in your terminal.

Remember that the configs define the parts you put in the slots of your experiment. Most config files point to the Python code of their part in a `_target_:` line, such as `_target_: megobin.binners.semibin_2.DBSCANEnsembleBinner` in the binner config above.

The same principle holds for the other slots shown in the table below.

The table below has more slots than the image above, because the image shows only the main chain that turns contigs into bins: features → encoder → filter → binner → refiner. The evaluator is drawn after a dashed line, because it scores the bins in a separate step.

Three of the extra slots sit inside the encoder slot: the loss, the pair sampler and the trainer. You can think of them as "sub-slots": they work the same way as all other slots, but they are a part of the encoder. For example, the encoder is a slot and the loss is also a slot, but the loss is a part of the encoder, so it is a sub-slot.

The other two extra slots, the dataset and the logger, sit outside the chain. The list under the table says what they do.

This table shows all the slots available.

| Slot           | Source                                                | Configs                              |
|----------------|-------------------------------------------------------|--------------------------------------|
| Dataset        | [megobin/manifest.py](megobin/manifest.py)            | [configs/dataset/](configs/dataset/) |
| Features       | [megobin/features/](megobin/features/)                | [configs/features/](configs/features/) |
| Encoder        | [megobin/encoders/](megobin/encoders/)                | [configs/encoder/](configs/encoder/) |
| Loss           | [megobin/losses/](megobin/losses/)                    | [configs/loss/](configs/loss/)       |
| Pair sampler   | [megobin/data/](megobin/data/)                        | [configs/pair_sampler/](configs/pair_sampler/) |
| Trainer        | [megobin/trainers/](megobin/trainers/)                | [configs/trainer/](configs/trainer/) |
| Filter         | [megobin/filters/](megobin/filters/)                  | [configs/filter/](configs/filter/)   |
| Binner         | [megobin/binners/](megobin/binners/)                  | [configs/binner/](configs/binner/)   |
| Refiner (optional) | [megobin/refiners/](megobin/refiners/)            | none yet |
| Evaluator (separate entry point) | [megobin/evaluators/](megobin/evaluators/) | [configs/evaluator/](configs/evaluator/) |
| Logger (TensorBoard, MLflow, Weights & Biases\*, none) | [megobin/utils/](megobin/utils/logger.py) | [configs/logger/](configs/logger/) |

\* Now part of [CoreWeave Forge](https://coreweave.com/news/coreweave-forge-launches-turning-the-ai-loop-production-run-into-a-better-model-and-agent).

The table follows the order of a run from top to bottom. Four of the slots work together in one step of the chain, the training of the encoder: Encoder, Loss, Pair sampler and Trainer (as discussed above with sub-slots).

- The Dataset is the input of a run: the folder with the feature tables that a command of its own computes once (step 2 below).

- The Features slot reads those tables into the run, and its config says which features the dataset has to offer: k-mer frequencies alone, or k-mer frequencies and read depth.

- The Logger records the run, and the Evaluator scores its bins afterwards.

- The Refiner has no config group yet: you add a refiner stage to the pipeline config by hand, and it runs only when `pipeline.target` is `bins_refined`. `TestOptionalRefiner` in [tests/test_pipeline_contracts.py](tests/test_pipeline_contracts.py) shows the entry.

You have now seen some of the main ideas behind the structure. However, you may be thinking: how do I define and run my experiment as a chain of slots?

An experiment is a config that names a part for each slot it uses.

MegoBin has two ready-made experiments, in [configs/experiment/](configs/experiment/):
- `semibin2_longread` is the self-supervised long-read method of SemiBin2
- `uncertain_gen_dbscan` is UncertainGen, whose encoder also learns a variance and is trained in two phases.

When you run your experiment, MegoBin runs it as a chain of stages: features → encoder → filter → binner [→ refiner]. The encoder stage trains the encoder, with its loss, pair sampler and trainer, and turns the features into embeddings. In error messages and in `status.json` it is called `embedder`. In general the stages form a DAG (a directed graph without cycles), and here that DAG is a chain.

Every stage and every part declares what it `needs` and what it `provides`, by port and content label.
- A port is a named piece of data, such as the embedding `z`, and its labels say what is in it, such as `mu` or `var`.

MegoBin resolves the order of the stages backwards from the output that was asked for (`pipeline.target`), and it checks that all parts declare what they need and that all parts provide what the next stage needs, before it computes anything ([contracts and stages](docs/03-architecture/contracts-and-stages.md)).

If this sounds familiar to you, that is because it is inspired by how [Snakemake Rules](https://snakemake.readthedocs.io/en/stable/snakefiles/rules.html) work.

## Plan

A new experiment goes through the five steps below. The two notebooks after the list carry out all five on a small made-up dataset, and each one writes a new part from scratch, so they are the place to see how a part is implemented.

1. Install MegoBin and check the installation with the test run.
2. Compute the features of your data and run an existing experiment on them (for example, if you want a baseline to compare with your new experiment).
3. Swap a part.
4. Choose where the run is recorded (you can choose TensorBoard, MLflow or Weights & Biases).
5. Score the bins (CheckM2 is standard in MegoBin, but you may also swap this like any other slot).

| Notebook | What it swaps | Read it in the browser |
|---|---|---|
| [swap_the_binner.py](notebooks/swap_the_binner.py) | a large part: the binner. The Binner slot gets a K-medoid binner that is written in the notebook | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/Tinnifo/MegoBin/blob/main/notebooks/swap_the_binner.py) |
| [swap_the_loss.py](notebooks/swap_the_loss.py) | a small part: the loss, one of the slots inside the Encoder slot of the figure. It is swapped twice: for a loss that MegoBin already has, and for one that is written in the notebook | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/Tinnifo/MegoBin/blob/main/notebooks/swap_the_loss.py) |

The badges open a read-only view on [molab](https://molab.marimo.io), marimo's notebook service. After step 1 below, `pixi run notebook-binner` and `pixi run notebook-loss` open the notebooks on your computer, where you can change them. See more in [the notebooks](docs/04-tutorials/notebooks.md).

## Carry out the plan

Now you can run some code.

### 1. Install and check

MegoBin is meant to be changed, so you install it from a clone (your own copy of the repository). The clone runs MegoBin as it is, and it is also the install that is checked on every change.

For the clone you need two programs:

- **git**, to get the code.
- **[pixi](https://pixi.sh)**, a program that builds the environment (Python, PyTorch, HMMER, bedtools) for you, on a Mac with Apple Silicon and on 64-bit Linux.

If you want a numbered release without a clone, go to [Install without pixi, or without a clone](#install-without-pixi-or-without-a-clone) at the end of this step.

Install pixi once, with this command (or with `brew install pixi` if you use Homebrew):

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

Open a new terminal afterwards, so that the `pixi` command is found. Then get MegoBin and check it with these four commands:

```bash
git clone https://github.com/Tinnifo/MegoBin.git
cd MegoBin
pixi install
pixi run testrun
```

What the last two commands do:

- `pixi install` builds the environment, with the CPU build of PyTorch by default. For a GPU and the other options see [installation.md](docs/02-getting-started/installation.md).
- `pixi run testrun` checks that the installation works and takes about a minute. It bins a small made-up dataset with a known answer and ends with `Test run passed.` If a check fails, its line starts with `[FAILED]` and the last line is `Test run FAILED.`

pixi installs everything the commands on this page need, so you don't install any of it yourself:

- Python 3.11
- the Python packages listed in `pyproject.toml`
- the programs that are not Python packages, listed in `pixi.toml`. Two of them are used on your own data: HMMER, which finds the marker genes for the marker-aware DBSCAN binner, and bedtools, which reads the BAM file in the feature step.

CheckM2 is needed only to score the bins (`python -m megobin.evaluate`, step 5), and it lives in an environment of its own. Full details are in [installation.md](docs/02-getting-started/installation.md).

#### How the commands on this page are written

Every command on this page is written as `pixi run <command>`, which runs the command inside the environment. Type the commands in the MegoBin folder.

Some commands name another environment with `-e`:

- `tracking` adds MLflow and Weights & Biases (step 4)
- `checkm2` holds CheckM2 (step 5)
- `notebooks` adds marimo


#### Install without pixi, or without a clone

- **A clone without pixi:** use the conda route in [installation.md](docs/02-getting-started/installation.md#without-pixi).
- **A numbered release without a clone:** install it from [PyPI](https://pypi.org/project/megobin/), where the package is named `megobin`. [From PyPI](docs/02-getting-started/installation.md#from-pypi) has the commands.

A few things to know about the PyPI route:

- `pip` brings the Python packages only, so the way described there for your own data uses conda, which brings HMMER and bedtools as well.
- It is less well tried than the clone: it was tried by hand on Linux and never on a Mac.
- Scoring the bins (step 5) still needs the clone and pixi, unless you have a CheckM2 of your own.
- The commands on this page are written for the clone. The same section shows how each one is typed with the package, and which ones need the clone.

Usually you only want this if, for example, you want to run MegoBin in an HPC environment.

### 2. Run an experiment on your data

Before you can run an experiment, your data has to be turned into features. You start with two files of your own:

- your contigs, as a FASTA file
- a sorted BAM file of the reads mapped to them (an index is not needed). MegoBin does not map reads, so make the BAM file with your usual mapper first. Both experiments (already in MegoBin) use the read depth in addition to the k-mer frequencies, which is why the BAM file is needed.

The feature step is a command of its own, and you run it once per dataset:

```bash
pixi run python -m megobin.features.run_features \
  --contigs contigs.fasta --bams reads.sorted.bam --out data/mydata
```

- Put the names of your own two files in place of `contigs.fasta` and `reads.sorted.bam`.
- `data/mydata` is the folder that the command writes, and its name is yours to choose.
- `--bams` takes one BAM file per sample. MegoBin's tests cover only a single sample, so with several samples, check the results yourself. The files are separated by spaces, for example `--bams sample1.sorted.bam sample2.sorted.bam`.

The command writes a dataset folder with three files, and this folder is what a run reads:

- `data.csv`: the k-mer frequencies and the read depth of every contig
- `data_split.csv`: the k-mer frequencies of the two halves of every contig, which training uses as pairs (for the self-supervised encoders)
- `contigs.fasta`: the contigs

Then run an experiment on that folder, for example `semibin2_longread` as your baseline.

```bash
pixi run python megobin/pipeline.py --config-name experiment/semibin2_longread dataset.path=data/mydata
```

The run writes its record to a new folder `outputs/<date>/<time>/` under the folder you start it from. The two names are the date and the time at which the run started, as in `outputs/2026-04-23/14-27-51/`. In that folder:

- `status.json` says `"status": "OK"` when the run finished.
- `bins/` holds the bins, as FASTA files.

### 3. Swap a part

If you want to swap a part, give the slot another part by name on the command line. The name is the name of the part's YAML file in the slot's config folder, as described in Understand the problem:

```bash
pixi run python megobin/pipeline.py --config-name experiment/uncertain_gen_dbscan \
  dataset.path=data/mydata binner=dbscan_ensemble_semibin loss=hinge trainer=single_phase
```

This is one run of the UncertainGen experiment config (experiment/uncertain_gen_dbscan) with three parts swapped:

- `binner=dbscan_ensemble_semibin` drops bins under 200 kb, where the experiment's own binner keeps every bin.
- `loss=hinge` is the hinge loss in place of the Mahalanobis BCE loss.
- `trainer=single_phase` has one phase in place of two.

MegoBin checks that the new chain fits (the `needs` and `provides` check from Understand the problem) before it computes anything.

If it does not fit, the run stops with a message that names the part, the port and the missing label.

### 4. Choose where the run is recorded

The Logger slot records a run, and like any other slot you pick its part by name:

- `logger=tensorboard`, the default
- `logger=mlflow`
- `logger=wandb`, Weights & Biases
- `logger=none` for no tracker

`pixi run tensorboard --logdir outputs/` starts TensorBoard on the runs in `outputs/`. It prints an address to open in a browser, `http://localhost:6006/` unless that port is taken.

MLflow and Weights & Biases are optional and live in the `tracking` environment, so their runs start with `pixi run -e tracking` ([choosing a tracker](docs/05-experiment-tracking/choosing-a-tracker.md)):

```bash
pixi run -e tracking python megobin/pipeline.py --config-name experiment/semibin2_longread \
  dataset.path=data/mydata logger=mlflow
```

### 5. Score the bins

The Evaluator is a separate program, `python -m megobin.evaluate`, so that every method is judged the same way. It uses CheckM2, which is not part of the method run.

`pixi run evaluate` starts the Evaluator and takes CheckM2 from the `checkm2` environment.

```bash
pixi run -e checkm2 checkm2 database --download
pixi run evaluate bins_dir=outputs/2026-04-23/14-27-51/bins
```

- The first command downloads CheckM2's database, and you need it only once.
- The second command scores the bins of one run. Its folder `2026-04-23/14-27-51` is an example: put the date and time of your own run in its place.

The scoring command has an output folder of its own, a new `outputs/<date>/<time>/` with the date and time of the scoring.

The scores go there, to `quality.tsv` and `evaluation.json`.

## Look back

Now that your experiment has run, you can check what came out of it, and check that MegoBin still works after your change.

### Check the result

Every run writes its record to `outputs/<date>/<time>/`.

In that folder you find:

- `.hydra/config.yaml`: the config that ran
- `status.json`: whether the run finished, the stage order, the result of the contract check, a hash of the config, and the interventions (notes in the config on how the run departs from the reference method), for example, if you change a part on the command line that was different in the experiment YAML.
- `encoder.pt`: the trained encoder
- `bins/`: the bin FASTA files
- `tb/`: the logger's record, when the logger is TensorBoard (the default)

See [reading the output](docs/02-getting-started/reading-the-output.md).


### Check that MegoBin still works

If you added or swapped a part, the tests tell you whether MegoBin still works after your change:

| Command | What it runs |
|---|---|
| `pixi run test` | all tests, about a minute |
| `pixi run test-cov` | the same, with a table of which lines the tests ran |
| `pixi run lint` | ruff |
| `pixi run typecheck` | mypy |

The tests cover:

- each part alone
- whole pipeline runs
- a small stored sample in real file formats (FASTA, BAM), with stored expected results
- what happens when an outside program is missing or broken

All of it runs on a Mac and on Linux for every pull request. See [how MegoBin is tested](docs/07-testing/how-megobin-is-tested.md).

It is a good idea to run these tests before you run an experiment, although it is not necessary.

If you add a part that does not fit the pipeline, you get an error before anything runs. If you want to share a new experiment with a new part, run these tests before you push its branch.

That way you make sure that all shared branches work for everyone and you keep the codebase clean for you and your coworkers.
