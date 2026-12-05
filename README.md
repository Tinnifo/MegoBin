# MegoBin

<p align="center"><img src="msc/pipeline.png" width="840" alt="MegoBin pipeline, left to right: contigs pass through the Features, Encoder, Filter and Binner slots to give bins, with an optional Refiner; the Evaluator is a separate entry point that scores completeness and contamination. Each slot is drawn as a stack of cards because its module can be swapped: above the Encoder slot, which holds SemiBin2, an UncertainGen encoder card is shown with a swap arrow."></p>
<p align="center"><sub>Figure created with <a href="https://BioRender.com">BioRender.com</a></sub></p>

MegoBin is a modular research pipeline for **metagenomic binning.** Every part of the pipeline — encoders, losses, pair samplers, trainers, binners, evaluators, loggers — is a swappable slot defined by a Python `Protocol` and composed via [Hydra](https://hydra.cc/) YAML configs, so adding a new method means writing one file and dropping in a config.

## Slots

Each slot is a `@runtime_checkable` Protocol; configs select an implementation by name.

| Slot           | Source                                                | Configs                              |
|----------------|-------------------------------------------------------|--------------------------------------|
| Dataset        | [megobin/manifest.py](megobin/manifest.py)            | [configs/dataset/](configs/dataset/) |
| Features       | [megobin/features/](megobin/features/)                | [configs/features/](configs/features/) |
| Encoder        | [megobin/encoders/](megobin/encoders/)                | [configs/encoder/](configs/encoder/) |
| Loss           | [megobin/losses/](megobin/losses/)                    | [configs/loss/](configs/loss/)       |
| Pair sampler   | [megobin/data/](megobin/data/)                        | [configs/pair_sampler/](configs/pair_sampler/) |
| Trainer        | [megobin/trainers/](megobin/trainers/)                | [configs/trainer/](configs/trainer/) |
| Binner         | [megobin/binners/](megobin/binners/)                  | [configs/binner/](configs/binner/)   |
| Filter         | [megobin/filters/](megobin/filters/)                  | [configs/filter/](configs/filter/)   |
| Refiner (optional) | [megobin/refiners/](megobin/refiners/)            | — |
| Evaluator (separate entry point) | [megobin/evaluators/](megobin/evaluators/) | [configs/evaluator/](configs/evaluator/) |
| Logger (TensorBoard, MLflow, Weights & Biases, none) | [megobin/utils/](megobin/utils/logger.py) | [configs/logger/](configs/logger/) |

A run is a DAG of stages (`features → embedder → filter → binner [→ refiner]`). Every stage and component declares what it **needs** and **provides** (by port and content label); the order is resolved backwards from `pipeline.target` and all contracts are checked **before any compute** ([contracts and stages](docs/03-architecture/contracts-and-stages.md)).

Adding a new component = one Python file + one YAML + one test. See [docs/04-tutorials/add-a-new-encoder.md](docs/04-tutorials/add-a-new-encoder.md).


## Quickstart

MegoBin is meant to be changed, so you install it from a clone. [pixi](https://pixi.sh) builds the environment (Python, PyTorch, HMMER) on Mac and Linux:

```bash
git clone https://github.com/Tinnifo/MegoBin.git
cd MegoBin
pixi install            # CPU by default; GPU and other options: see installation.md
pixi run testrun        # about a minute: checks that the installation works
```

The test run bins a small made-up dataset with a known answer and ends with `Test run passed.` Then run an experiment on your own data (a folder with `data.csv`, `data_split.csv` and `contigs.fasta`, written by `python -m megobin.features.run_features`):

```bash
pixi run python megobin/pipeline.py --config-name experiment/semibin2_longread dataset.path=data/mydata
```

No pixi? [installation.md](docs/02-getting-started/installation.md) has a conda route.

`pixi shell` opens a shell inside the environment; the commands below are written for that shell (or prefix each with `pixi run`).

Swap a slot from the CLI:

```bash
python megobin/pipeline.py --config-name experiment/uncertain_gen_dbscan \
  binner=dbscan_ensemble loss=hinge trainer=single_phase
```

Choose where the run is recorded. TensorBoard is the default; MLflow and Weights & Biases are optional and live in the `tracking` environment ([choosing a tracker](docs/05-experiment-tracking/choosing-a-tracker.md)):

```bash
pixi run -e tracking python megobin/pipeline.py --config-name experiment/semibin2_longread \
  dataset.path=data/mydata logger=mlflow        # or logger=wandb, logger=tensorboard, logger=none
```

Score the bins with the standalone judge (CheckM2 is not part of the method run):

```bash
pixi run -e checkm2 checkm2 database --download     # once
pixi run evaluate bins_dir=outputs/<date>/<time>/bins
```

Output lands in `outputs/<date>/<time>/` — fully-resolved config, `status.json` (stage order, contract result, config hash, interventions), checkpoint, bin FASTAs, and the tracker's record (TensorBoard events by default). See [docs/02-getting-started/reading-the-output.md](docs/02-getting-started/reading-the-output.md).


## Tests

```bash
pixi run test        # all tests, about a minute
pixi run test-cov    # the same, with a table of which lines the tests ran
pixi run lint        # ruff
pixi run typecheck   # mypy
```

The tests cover each part alone, whole pipeline runs, a small stored sample in real file formats (FASTA, BAM) with stored expected results, and what happens when an outside program is missing or broken. All of it runs on a Mac and on Linux for every pull request. See [how MegoBin is tested](docs/07-testing/how-megobin-is-tested.md).

## Documentation

- **Introduction** — [what is MegoBin](docs/01-introduction/what-is-megobin.md), [design philosophy](docs/01-introduction/design-philosophy.md)
- **Getting started** — [installation](docs/02-getting-started/installation.md), [reading the output](docs/02-getting-started/reading-the-output.md)
- **Architecture** — [slots and protocols](docs/03-architecture/slots-and-protocols.md), [contracts and stages](docs/03-architecture/contracts-and-stages.md), [Hydra configs](docs/03-architecture/hydra-configs.md)
- **Tutorials** — [run experiments from the command line](docs/04-tutorials/how-to-run-experiments-from-cli.md), [add a new encoder](docs/04-tutorials/add-a-new-encoder.md)
- **Experiment tracking** — [choosing a tracker](docs/05-experiment-tracking/choosing-a-tracker.md) (TensorBoard, MLflow, Weights & Biases), [TensorBoard](docs/05-experiment-tracking/tensorboard.md), [checkpoints](docs/05-experiment-tracking/checkpoints.md)
- **Testing** — [how MegoBin is tested](docs/07-testing/how-megobin-is-tested.md), [testing new components](docs/07-testing/testing-new-components.md)

## Requirements

Python ≥3.11. The Python packages are listed in `pyproject.toml`; the programs that are not Python packages (HMMER for the marker-aware DBSCAN binner, bedtools for the feature step) are listed in `pixi.toml`. CheckM2 is needed only by `python -m megobin.evaluate` and lives in an environment of its own. Full details in [installation.md](docs/02-getting-started/installation.md).
