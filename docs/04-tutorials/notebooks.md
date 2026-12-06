# The notebooks

Two [marimo](https://marimo.io) notebooks in `notebooks/` make a new experiment out of an existing one, from start to finish. Both start from the `semibin2_longread` experiment and replace one part of it.

An experiment is a config that names a part for each slot it uses, and a slot is a place in the pipeline that takes one part. The figure in the README draws four slots in a row: Features, Encoder, Filter, Binner. The Encoder slot holds three more: the loss, the pair sampler and the trainer. Before a run, MegoBin checks that the parts fit each other. That is the contract check ([contracts and stages](../03-architecture/contracts-and-stages.md)).

| Notebook | What it swaps | What it shows | Time to run |
|---|---|---|---|
| [swap_the_binner.py](../../notebooks/swap_the_binner.py) | A large part: the binner. In the Binner slot, a K-medoid binner takes the place of the DBSCAN ensemble binner of SemiBin2. It is written in the notebook and modelled on the evaluation code of DNABERT-S. | A class that fits a slot, the contract check before a run, `resume_from` (an override that loads a trained encoder, so a second run bins without training again), and a slider for the threshold of the new binner. | about one minute |
| [swap_the_loss.py](../../notebooks/swap_the_loss.py) | A small part: the loss, one of the slots inside the Encoder slot. First `mahalanobis_bce`, a loss that MegoBin already has, takes the place of the hinge loss. Then comes a loss written in the notebook. | The swap to `mahalanobis_bce` passes the contract check and still gives no bins. The notebook shows how to find the reason and two ways to repair the experiment. | about two minutes |

The times are for a laptop CPU, once the environment is built. Most of the time goes into training a small network: once in the first notebook, three times in the second.

Both notebooks use the made-up dataset of the [test run](../02-getting-started/installation.md#the-test-run): 36 contigs drawn from 3 genomes. The genome of every contig is known, so the bins can be checked. The data are made up, so the notebooks show how to set up an experiment and say nothing about binning quality on real metagenomes.

Each notebook is laid out in the four phases of George Pólya's *How to Solve It*: understand the problem, plan, carry out the plan, look back. Each ends with three lines to keep: the problem, the idea that unlocked it, and where to use it again.

## Open a notebook on your computer

You need a clone of MegoBin and pixi ([installation](../02-getting-started/installation.md) has the commands). Then, in the MegoBin folder, each of these commands opens one notebook, `notebooks/swap_the_binner.py` or `notebooks/swap_the_loss.py`:

```bash
pixi run notebook-binner
pixi run notebook-loss
```

The first time you run one of these, pixi builds the `notebooks` environment, which is the default environment plus marimo and matplotlib. Then marimo starts, opens the notebook in your browser and runs all cells. You can change every cell there, and marimo saves what you change to the `.py` file. Ctrl+C in the terminal stops it.

A marimo notebook is a Python file, and marimo keeps its cells in step with each other: when you change a cell, marimo runs it again together with every cell that uses its results. So you can change a setting near the top, for example the margin of a loss, and the tables and the figure further down follow.

There are two more ways to run a notebook (`-e notebooks` tells pixi to use that environment). The first command runs it as an app, where the code is hidden and fixed and the slider works. The second runs it as a script, which runs all cells and then exits.

```bash
pixi run -e notebooks marimo run notebooks/swap_the_binner.py
pixi run -e notebooks python notebooks/swap_the_binner.py
```

The notebooks need no GPU and no outside program. They run on the CPU, and the marker genes of the made-up contigs come as a table, so `hmmsearch` is not started.

## Read a notebook on molab

| Notebook | Link |
|---|---|
| swap_the_binner.py | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/Tinnifo/MegoBin/blob/main/notebooks/swap_the_binner.py) |
| swap_the_loss.py | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/Tinnifo/MegoBin/blob/main/notebooks/swap_the_loss.py) |

[molab](https://molab.marimo.io) is marimo's notebook service. The link shows the notebook as it is on the `main` branch, with the outputs of a stored run ([how they are stored](#how-the-notebooks-are-checked)). It needs no login, nothing is installed and nothing runs, so this is the quickest way to read a notebook.

To change and run a notebook there, molab's documentation says to fork it into a workspace of your own. That has not been tried with these notebooks and is not part of MegoBin's checks. The first lines of each notebook list the packages it needs, and one of them is MegoBin itself, from GitHub. If molab does not install MegoBin from that list, the same package installs with `pip install "megobin @ git+https://github.com/Tinnifo/MegoBin"`.

## From a notebook to the repository

A class written in a notebook exists only there. To keep a part, move it into MegoBin:

1. Save the class in a file of its own, for example `megobin/binners/kmedoid.py`.
2. Add a config that names it, for example `configs/binner/kmedoid.yaml`. The last cell of each notebook shows what goes into that file.
3. Add a test. [Testing new components](../07-testing/testing-new-components.md) says where it goes.

After that the part is selected by name on the command line:

```bash
pixi run python megobin/pipeline.py --config-name experiment/semibin2_longread \
  dataset.path=data/mydata binner=kmedoid
```

For the loss of the second notebook the two files are `megobin/losses/balanced_hinge.py` and `configs/loss/balanced_hinge.yaml`, and the override is `loss=balanced_hinge`. `data/mydata` stands for a dataset folder of your own ([the README](../../README.md#2-run-an-experiment-on-your-data) says how to make one).

## How the notebooks are checked

`tests/test_notebooks.py` runs every cell of both notebooks and checks the result of each step against the known genomes: the runs whose bins are the three genomes, and the run of the second notebook that gives no bins. It also checks what the captions of the two figures say. The tests run in the `notebooks` environment, on a Mac and on Linux, for every pull request.

The numbers of a run differ a little from computer to computer. The processor and the number of threads change the rounding during training, so the trained encoder is not exactly the same everywhere. In the first notebook, for example, the threshold just under the range in which K-medoid finds the genomes gives two bins on some computers and three on others. So a sentence that depends on a run is computed from that run in its cell, with another sentence for the case that the run comes out differently. The tests check what the sentence says. They hold no number that is true on one computer only.

The outputs that molab shows are stored in `notebooks/__marimo__/session/`. After a change to a notebook, run these three commands in this order, then commit the notebook together with that folder:

```bash
pixi run -e notebooks marimo check notebooks/
pixi run notebook-previews
pixi run -e notebooks pytest tests/test_notebooks.py
```

The first is marimo's own check of the files. The second runs the changed notebook and stores its outputs again. The third runs the tests and takes a few minutes. One of the tests, `test_stored_previews_belong_to_the_current_notebooks`, fails when the stored outputs do not belong to the current notebook, so the second command cannot be forgotten.
