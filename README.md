# MegoBin

<p align="center"><img src="msc/pipeline.png" width="840" alt="MegoBin pipeline, left to right: contigs pass through the Features, Encoder, Filter and Binner slots to give bins, with an optional Refiner; the Evaluator is a separate entry point that scores completeness and contamination. Each slot is drawn as a stack of cards because its part can be swapped: above the Encoder slot, which holds SemiBin2, an UncertainGen encoder card is shown with a swap arrow."></p>

MegoBin is a modular research pipeline for metagenomic binning. It is built from slots. A slot is a place that takes one part, and the part can be swapped. The encoder and the binner are two of the slots, and the table below lists them all. A slot is defined by a Python `Protocol` and filled through a [Hydra](https://hydra.cc/) YAML config, so adding a new method means writing one Python file and one config, plus a test.

This page is laid out in the four phases of George Pólya's *How to Solve It*: understand the problem, plan, carry out the plan, look back.

## Understand the problem

*What is the unknown?* A binning method that you want to try. In MegoBin a method is a chain of parts that turns contigs into bins, and a new method is an existing chain in which one part is yours.

*What is given?* The slots, and the parts that MegoBin already has for each. Each slot is a `@runtime_checkable` Protocol, and a config selects a part by name. The names are the YAML files in the slot's config folder: `configs/binner/dbscan_ensemble.yaml` is the part `binner=dbscan_ensemble`, and `ls configs/binner` lists the binners.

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
| Logger (TensorBoard, MLflow, Weights & Biases, none) | [megobin/utils/](megobin/utils/logger.py) | [configs/logger/](configs/logger/) |

The table follows the order of a run. Four of the slots work together in one step of the chain, the training of the encoder: Encoder, Loss, Pair sampler and Trainer. The figure draws that step as one box, the Encoder slot, so the other three sit inside it, and a run calls the step the `embedder` stage. The Dataset is the input of a run: the folder with the feature tables that a command of its own computes once (step 2 below). The Features slot reads those tables into the run, and its config says which features the dataset has to offer: k-mer frequencies alone, or k-mer frequencies and read depth. The Logger records the run, and the Evaluator scores its bins afterwards. The Refiner has no config group yet: you add a refiner stage to the pipeline config by hand, and it runs only when `pipeline.target` is `bins_refined`. `TestOptionalRefiner` in [tests/test_pipeline_contracts.py](tests/test_pipeline_contracts.py) shows the entry.

An experiment is a config that names a part for each slot it uses. MegoBin has two, in [configs/experiment/](configs/experiment/): `semibin2_longread` is the self-supervised long-read method of SemiBin2, and `uncertain_gen_dbscan` is UncertainGen, whose encoder also learns a variance and is trained in two phases.

*What is the condition?* The parts have to fit each other. A run is a DAG of stages, a directed graph without cycles, which here is a chain: `features → embedder → filter → binner [→ refiner]`. Every stage and every part declares what it `needs` and what it `provides`, by port and content label. A port is a named piece of data, such as the embedding `z`, and its labels say what is in it, such as `mu` or `var`. MegoBin resolves the order of the stages backwards from the output that was asked for (`pipeline.target`), and it checks all these contracts before it computes anything ([contracts and stages](docs/03-architecture/contracts-and-stages.md)).

## Plan

Adding a part of your own takes one Python file, one YAML file and one test. [Add a new encoder](docs/04-tutorials/add-a-new-encoder.md) walks through it for an encoder.

A new experiment goes through the same steps each time:

1. Install MegoBin and check the installation with the test run.
2. Compute the features of your data and run an existing experiment on them.
3. Swap a part.
4. Choose where the run is recorded.
5. Score the bins.

*Have you seen it before?* Two [marimo](https://marimo.io) notebooks solve a problem of this kind from start to finish, on a small made-up dataset with a known answer. Each follows the same four phases as this page.

| Notebook | What it swaps | Read it in the browser |
|---|---|---|
| [swap_the_binner.py](notebooks/swap_the_binner.py) | a large part: the binner. The Binner slot gets a K-medoid binner that is written in the notebook | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/Tinnifo/MegoBin/blob/main/notebooks/swap_the_binner.py) |
| [swap_the_loss.py](notebooks/swap_the_loss.py) | a small part: the loss, one of the slots inside the Encoder slot of the figure. It is swapped twice: for a loss that MegoBin already has, and for one that is written in the notebook | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/Tinnifo/MegoBin/blob/main/notebooks/swap_the_loss.py) |

The badges open a read-only view on [molab](https://molab.marimo.io), marimo's notebook service. After step 1 below, `pixi run notebook-binner` and `pixi run notebook-loss` open the notebooks on your computer, where you can change them. See [the notebooks](docs/04-tutorials/notebooks.md).

## Carry out the plan

### 1. Install and check

MegoBin is meant to be changed, so you install it from a clone. You need git and [pixi](https://pixi.sh), a program that builds the environment (Python, PyTorch, HMMER, bedtools) on Mac and Linux. Install pixi once, then open a new terminal so that the `pixi` command is found:

```bash
curl -fsSL https://pixi.sh/install.sh | sh      # or: brew install pixi
```

Then get MegoBin:

```bash
git clone https://github.com/Tinnifo/MegoBin.git
cd MegoBin
pixi install            # CPU by default; GPU and other options: see installation.md
pixi run testrun        # about a minute: checks that the installation works
```

The test run bins a small made-up dataset with a known answer and ends with `Test run passed.` If a check fails, its line starts with `[FAILED]` and the last line is `Test run FAILED.`

pixi installs everything MegoBin needs, so you install none of it yourself: Python 3.11, the Python packages listed in `pyproject.toml`, and the programs that are not Python packages, listed in `pixi.toml` (HMMER, which finds the marker genes for the marker-aware DBSCAN binner, and bedtools, which reads the BAM file in the feature step). CheckM2 is needed only by `python -m megobin.evaluate` and lives in an environment of its own. Full details in [installation.md](docs/02-getting-started/installation.md).

`pixi run <command>` runs a command inside the environment, and every command on this page is written that way. Some commands name another environment with `-e`: `tracking` adds MLflow and Weights & Biases, `checkm2` holds CheckM2, and `notebooks` adds marimo. The two notebook commands need no `-e`, because pixi knows that they belong to the `notebooks` environment. pixi builds an environment the first time it is used.

Without pixi, use the conda route in [installation.md](docs/02-getting-started/installation.md).

To run MegoBin as it is, without a clone, install a release from [PyPI](https://pypi.org/project/megobin/) with `pip install megobin`, in an environment with Python 3.11 or newer. `pip` brings the Python packages and leaves out HMMER and bedtools. The commands on this page are written for the clone, and [from PyPI](docs/02-getting-started/installation.md#from-pypi) shows how each one is typed with the package.

### 2. Run an experiment on your data

A run reads a dataset folder with three files: `data.csv` (the k-mer frequencies and the read depth of every contig), `data_split.csv` (the k-mer frequencies of the two halves of every contig, which training uses as pairs) and `contigs.fasta`. The feature step is a command of its own. It writes that folder, once per dataset, from your contigs and from a sorted BAM file of the reads mapped to them (an index is not needed). MegoBin does not map reads, so make the BAM file with your usual mapper first. Both experiments use the read depth in addition to the k-mer frequencies.

```bash
pixi run python -m megobin.features.run_features \
  --contigs contigs.fasta --bams reads.sorted.bam --out data/mydata
```

`--bams` takes one BAM file per sample, separated by spaces. Only a single sample is covered by MegoBin's tests.

Then run an experiment on that folder. The `features` stage of the run reads the two tables:

```bash
pixi run python megobin/pipeline.py --config-name experiment/semibin2_longread dataset.path=data/mydata
```

The run writes its record to `outputs/<date>/<time>/`, under the folder you start it from. `status.json` in that folder says `"status": "OK"` when the run finished, and the bins are the FASTA files in `bins/`.

### 3. Swap a part

On the command line, a slot takes another part by name:

```bash
pixi run python megobin/pipeline.py --config-name experiment/uncertain_gen_dbscan \
  dataset.path=data/mydata binner=dbscan_ensemble_semibin loss=hinge trainer=single_phase
```

This is one run of the UncertainGen experiment with three parts swapped. The binner drops bins under 200 kb, where the experiment's own binner keeps every bin. The loss is the hinge loss in place of the Mahalanobis BCE loss, and the trainer has one phase in place of two. MegoBin checks that the new chain fits before it computes anything. If it does not fit, the run stops with a message that names the part, the port and the missing label.

### 4. Choose where the run is recorded

The Logger slot records a run. TensorBoard is the default, and `pixi run tensorboard --logdir outputs/` starts it on the runs in `outputs/`. MLflow and Weights & Biases are optional and live in the `tracking` environment ([choosing a tracker](docs/05-experiment-tracking/choosing-a-tracker.md)):

```bash
pixi run -e tracking python megobin/pipeline.py --config-name experiment/semibin2_longread \
  dataset.path=data/mydata logger=mlflow        # or logger=wandb, logger=tensorboard, logger=none
```

### 5. Score the bins

The Evaluator is a separate program, `python -m megobin.evaluate`, so that every method is judged the same way. It uses CheckM2, which is not part of the method run. `pixi run evaluate` starts the Evaluator and takes CheckM2 from the `checkm2` environment:

```bash
pixi run -e checkm2 checkm2 database --download     # once
pixi run evaluate bins_dir=outputs/<date>/<time>/bins
```

The scoring command has an output folder of its own, a new `outputs/<date>/<time>/` with the date and time of the scoring. The scores go there, to `quality.tsv` and `evaluation.json`.

## Look back

*Can you check the result?* Every run writes its record to `outputs/<date>/<time>/`: the config that ran, `status.json` (whether the run finished, the stage order, the result of the contract check, a hash of the config, and the interventions, which are notes in the config on how the run departs from the reference method), the trained encoder (`encoder.pt`), the bin FASTA files and the logger's record (TensorBoard events by default). See [reading the output](docs/02-getting-started/reading-the-output.md).

*Does MegoBin still work after your change?* The tests answer that:

```bash
pixi run test        # all tests, about a minute
pixi run test-cov    # the same, with a table of which lines the tests ran
pixi run lint        # ruff
pixi run typecheck   # mypy
```

The tests cover each part alone, whole pipeline runs, a small stored sample in real file formats (FASTA, BAM) with stored expected results, and what happens when an outside program is missing or broken. All of it runs on a Mac and on Linux for every pull request. See [how MegoBin is tested](docs/07-testing/how-megobin-is-tested.md).

*Where can you read on?*

- Introduction: [what is MegoBin](docs/01-introduction/what-is-megobin.md), [design philosophy](docs/01-introduction/design-philosophy.md)
- Getting started: [installation](docs/02-getting-started/installation.md), [reading the output](docs/02-getting-started/reading-the-output.md)
- Architecture: [slots and protocols](docs/03-architecture/slots-and-protocols.md), [contracts and stages](docs/03-architecture/contracts-and-stages.md), [Hydra configs](docs/03-architecture/hydra-configs.md)
- Tutorials: [the notebooks](docs/04-tutorials/notebooks.md), [run experiments from the command line](docs/04-tutorials/how-to-run-experiments-from-cli.md), [add a new encoder](docs/04-tutorials/add-a-new-encoder.md)
- Experiment tracking: [choosing a tracker](docs/05-experiment-tracking/choosing-a-tracker.md) (TensorBoard, MLflow, Weights & Biases), [TensorBoard](docs/05-experiment-tracking/tensorboard.md), [checkpoints](docs/05-experiment-tracking/checkpoints.md)
- Testing: [how MegoBin is tested](docs/07-testing/how-megobin-is-tested.md), [testing new components](docs/07-testing/testing-new-components.md)
- Releasing: [publishing a release](docs/08-releasing/publishing-a-release.md)
