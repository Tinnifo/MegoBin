# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "matplotlib",
#     "megobin @ git+https://github.com/Tinnifo/MegoBin",
# ]
# ///
#
# A marimo notebook. From a clone of MegoBin, open it with
#     pixi run notebook-loss
# or open it in the browser, without installing anything:
#     https://molab.marimo.io/github/Tinnifo/MegoBin/blob/main/notebooks/swap_the_loss.py

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Swap a small part: the loss")

with app.setup(hide_code=True):
    import sys
    import tempfile
    import types
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    from hydra import compose, initialize_config_dir
    from matplotlib.lines import Line2D
    from omegaconf import OmegaConf
    from torch import nn

    import megobin
    from megobin.losses.base import ContrastiveLoss
    from megobin.manifest import Manifest
    from megobin.pipeline import build_stages, make_plan, run_pipeline
    from megobin.testrun import (
        CONTIG_LENGTH,
        N_GENOMES,
        bins_by_genome,
        make_dataset,
        recovers_genomes,
    )
    from megobin.z import as_z


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Swap a small part: the loss

    Binning groups contigs, the assembled pieces of DNA of a metagenome, into bins, ideally
    one bin per genome. MegoBin runs a binning method as a chain of slots: Features,
    Encoder, Filter, Binner. Features reads the feature tables of the contigs, the Encoder
    turns them into an embedding, the Filter can drop contigs, and the Binner groups the
    rest into bins. A slot takes one part, and the part can be swapped. The Encoder slot is
    four slots in one: it holds a pair sampler, an encoder network, a loss and a trainer,
    and each of the four can be swapped on its own. Here you make a new experiment out of `semibin2_longread` by
    replacing one of the four, the loss. You do it twice: first with a loss that MegoBin
    already has (steps 2 and 3), then with a loss written in this notebook (step 4). The
    notebook `swap_the_binner.py` replaces the part of a whole slot, the Binner. This one
    replaces a small part inside the Encoder slot.

    The steps come in the order of George Pólya's *How to Solve It*: understand the problem,
    plan, carry out the plan, look back.

    This is a marimo notebook. Opened with marimo, all its cells run at the start, and when
    you change a cell, marimo runs the cells that depend on it again. Running all cells
    takes about two minutes on a laptop CPU, because a small network is trained three times.
    The data are made up, so the result says nothing about which loss is better on real
    metagenomes.

    The first cell is folded. It holds the imports, so unfold it to see where a name in the
    code comes from. `make_dataset`, `bins_by_genome` and `recovers_genomes` come from
    `megobin.testrun`, the module of MegoBin's test run (`python -m megobin.testrun`).
    `run_pipeline`, `build_stages` and `make_plan` come from `megobin.pipeline`. `mo` is
    marimo. `compose` belongs to Hydra, the config library that MegoBin uses, and
    `OmegaConf` to the library that Hydra builds on.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Understand the problem

    *What is the unknown?* A new experiment: `semibin2_longread` with a different loss.
    During training the loss gets the embeddings of the two members of a pair, together with
    the pair label, and returns one number that says how badly the network placed the two.
    The trainer changes the network to make that number smaller.

    *What is given?*

    - A dataset with a known answer: 36 made-up contigs drawn from 3 genomes, 12 contigs
      each. It is the dataset of MegoBin's test run, and a cell below builds it.
    - The reference experiment, `semibin2_longread`. Its pair sampler sends two kinds of
      pair. A must-link pair is the two halves of one contig and has the pair label 1. A
      cannot-link pair is two different contigs and has the pair label 0. Its loss is the
      hinge loss of SemiBin2.
    - A second loss that MegoBin already has: `mahalanobis_bce`, the loss of UncertainGen,
      a binning method whose encoder also learns a variance for every contig.

    *What is the condition?* The new loss has to fit its place. Every part of MegoBin
    declares what it needs, by port and content label. A port is a named piece of data that
    one part hands to another, and its content labels say what is in it. A loss needs two
    ports: `batch`, the pairs that the pair sampler sends, and `z`, the embedding that the
    encoder network sends. MegoBin compares these declarations with what the two parts send,
    before it computes anything. That comparison is the contract check.

    *Is the condition enough to give a working experiment?* Keep that question open. Step 3
    comes back to it.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.Html(
        """
        <div style="max-width: 860px; margin: 0 auto">
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 540" width="100%" role="img"
             aria-label="The semibin2_longread experiment as a chain of four slots: Features, Encoder, Filter and Binner. Contigs go in, bins come out. A zoom-in panel shows the four parts inside the Encoder slot: pair sampler, encoder network, loss and trainer. The loss is the part that gets a new class. The pair sampler sends contig pairs with a pair label, 1 for two halves of one contig and 0 for two different contigs. The encoder network sends one embedding per contig. The loss turns a pair into one number, and the trainer repeats this for 15 epochs. The Binner measures distances between the embeddings."
             font-family="Helvetica, Arial, sans-serif" fill="#111111">
          <defs><marker id="head-loss" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="#111111"/></marker></defs>
          <rect width="960" height="540" fill="#ffffff"/>
          <text x="60" y="72" font-size="40" font-weight="bold" fill="#0b7bc2">Swap the loss</text>

          <rect x="160" y="104" width="636" height="96" rx="22" fill="#d9d9d9" stroke="#111111" stroke-width="1.5"/>
          <text x="774" y="190" font-size="14" fill="#4d4d4d" text-anchor="end">experiment: semibin2_longread</text>

          <g stroke="#111111" stroke-width="1.5">
            <rect x="182" y="122" width="118" height="40" rx="7" fill="#ffffff"/>
            <rect x="340" y="122" width="118" height="40" rx="7" fill="#ffffff"/>
            <rect x="498" y="122" width="118" height="40" rx="7" fill="#ffffff"/>
            <rect x="656" y="122" width="118" height="40" rx="7" fill="#ffffff"/>
          </g>
          <g font-size="15" text-anchor="middle">
            <text x="241" y="147">Features</text>
            <text x="399" y="147">Encoder</text>
            <text x="557" y="147">Filter</text>
            <text x="715" y="147">Binner</text>
          </g>
          <text x="84" y="147" font-size="15" text-anchor="middle" font-family="'Courier New', monospace">contigs</text>
          <text x="890" y="147" font-size="15" text-anchor="middle" font-family="'Courier New', monospace">bins</text>

          <g stroke="#111111" stroke-width="1.5" marker-end="url(#head-loss)">
            <line x1="122" y1="142" x2="180" y2="142"/>
            <line x1="300" y1="142" x2="338" y2="142"/>
            <line x1="458" y1="142" x2="496" y2="142"/>
            <line x1="616" y1="142" x2="654" y2="142"/>
            <line x1="774" y1="142" x2="862" y2="142"/>
          </g>

          <rect x="130" y="250" width="700" height="108" rx="16" fill="#ececec" stroke="#111111" stroke-width="3" stroke-dasharray="3 6"/>
          <text x="480" y="275" font-size="14" text-anchor="middle">inside the Encoder slot: one training step</text>
          <g stroke="#111111" stroke-width="1.5">
            <rect x="154" y="290" width="130" height="40" rx="7" fill="#ffffff"/>
            <rect x="324" y="290" width="150" height="40" rx="7" fill="#ffffff"/>
            <rect x="514" y="290" width="130" height="40" rx="7" fill="#4d4d4d"/>
            <rect x="684" y="290" width="122" height="40" rx="7" fill="#ffffff"/>
          </g>
          <g font-size="15" text-anchor="middle">
            <text x="219" y="315">Pair sampler</text>
            <text x="399" y="315">Encoder network</text>
            <text x="579" y="315" fill="#ffffff">Loss</text>
            <text x="745" y="315">Trainer</text>
          </g>
          <g stroke="#111111" stroke-width="1.5" marker-end="url(#head-loss)">
            <line x1="284" y1="310" x2="322" y2="310"/>
            <line x1="474" y1="310" x2="512" y2="310"/>
            <line x1="644" y1="310" x2="682" y2="310"/>
          </g>

          <g stroke="#111111" stroke-width="3" stroke-dasharray="3 6" fill="none">
            <line x1="715" y1="76" x2="715" y2="120"/>
            <line x1="399" y1="164" x2="399" y2="248"/>
            <line x1="219" y1="332" x2="219" y2="388"/>
            <line x1="579" y1="332" x2="579" y2="388"/>
            <line x1="399" y1="332" x2="399" y2="474"/>
            <line x1="745" y1="332" x2="745" y2="474"/>
          </g>

          <text x="900" y="64" font-size="17" font-weight="bold" text-anchor="end">Measures distances between the embeddings</text>

          <text x="60" y="408" font-size="17" font-weight="bold">Sends contig pairs with a pair label</text>
          <g font-size="14" text-anchor="middle">
            <rect x="60" y="420" width="26" height="26" fill="#a9cfea" stroke="#111111" stroke-width="1.5"/><text x="73" y="438">1</text>
            <rect x="60" y="452" width="26" height="26" fill="#a9cfea" stroke="#111111" stroke-width="1.5"/><text x="73" y="470">0</text>
          </g>
          <text x="96" y="438" font-size="14">two halves of one contig</text>
          <text x="96" y="470" font-size="14">two different contigs</text>

          <text x="579" y="408" font-size="17" font-weight="bold" text-anchor="middle">This part gets a new class</text>
          <text x="579" y="430" font-size="17" font-weight="bold" text-anchor="middle">It turns a pair into one number</text>

          <text x="399" y="496" font-size="17" font-weight="bold" text-anchor="middle">Sends one embedding per contig</text>
          <text x="745" y="496" font-size="17" font-weight="bold" text-anchor="middle">Repeats this for <tspan fill="#0b7bc2">15</tspan> epochs</text>
        </svg>
        </div>
        """
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The dataset is a folder with three files, in the layout that
    `python -m megobin.features.run_features` writes for real data. `data.csv` has one row
    per whole contig, with its k-mer frequencies and its read depth. `data_split.csv` has
    the k-mer frequencies of the two halves of every contig, and `contigs.fasta` has the
    sequences. The table shows the first two rows of `data_split.csv`: the two halves of one
    contig, which make one must-link pair. A cannot-link pair is any two rows of `data.csv`.
    The pair sampler does not know the genomes, so two contigs of one genome are a
    cannot-link pair as well.

    `genome_of` is the known answer: it maps every contig to its genome. No part of the
    experiment sees it. It is used only to check the bins.
    """)
    return


@app.cell
def _():
    workdir = Path(tempfile.mkdtemp(prefix="megobin-notebook-"))
    genome_of, markers = make_dataset(workdir / "dataset")

    halves = pd.read_csv(workdir / "dataset" / "data_split.csv", index_col=0)
    halves.index.name = "half of a contig"
    halves.columns = [f"k-mer {i + 1}" for i in range(136)]
    halves.iloc[:2, :4].round(4)
    return genome_of, markers, workdir


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Plan

    *Have you seen this before?* The notebook `swap_the_binner.py` solves the same problem
    one level up: a part is a class with declarations, a config names it, and MegoBin checks
    the fit before it runs anything. A loss has the same shape. Its declaration is `needs`
    and its one method is `forward`.

    *Is there a related problem that is already solved?* MegoBin already has a second loss.
    Trying it costs one override, which is one changed value of the config, so it comes
    before writing anything new.

    The plan:

    1. Run the reference experiment.
    2. Swap in the loss that MegoBin already has, and ask MegoBin whether it fits.
    3. Run it and compare the bins with the known genomes.
    4. Write a loss of our own and do the same.

    ## Carry out the plan

    ### Step 1: run the reference experiment

    An experiment is a YAML file in `configs/experiment/`. MegoBin reads its configs with
    Hydra, a library for configs. Hydra's `compose` reads the experiment, and each override
    changes one value, the same way an argument on the command line does. The function below
    composes every run of this notebook.

    Besides the path of the dataset, its fixed overrides switch the logger off, keep the run
    on the CPU and say whether the trained encoder is saved, and where. A run from the
    command line keeps the experiment's own settings: a TensorBoard logger, a CUDA GPU when
    there is one, and `encoder.pt` saved in the output folder of the run.

    The reference Binner uses marker genes, which a complete genome carries once each, to
    choose among its candidate bins. Normally it finds them with the program `hmmsearch`.
    Here the marker genes of the made-up contigs come as a table, so the notebook needs no
    outside program.
    """)
    return


@app.cell
def _(markers, workdir):
    def experiment(*overrides, save_encoder_to=None):
        """The semibin2_longread experiment on the made-up dataset, with overrides."""
        with initialize_config_dir(version_base=None, config_dir=str(megobin.CONFIG_DIR)):
            cfg = compose(
                config_name="experiment/semibin2_longread",
                overrides=[
                    f"dataset.path={workdir / 'dataset'}",
                    "logger=none",
                    "trainer.device=cpu",
                    f"trainer.checkpoint_path={save_encoder_to or 'null'}",
                    *overrides,
                ],
            )
        OmegaConf.set_struct(cfg, False)  # lets the cells below add and replace keys
        cfg.binner.contig_to_marker = markers
        return cfg

    return (experiment,)


@app.cell
def _(experiment, genome_of, workdir):
    reference_cfg = experiment()
    reference = run_pipeline(reference_cfg, run_dir=workdir / "hinge")

    reference_bins = bins_by_genome(reference.data["bins"], genome_of)
    reference_bins
    return reference, reference_bins, reference_cfg


@app.cell(hide_code=True)
def _():
    mo.md(f"""
    *Can you see that the step is correct?* The table lists every bin with the genomes its
    contigs come from. A correct result has {N_GENOMES} rows of 12 contigs, each from one
    genome.

    ### Step 2: swap in the loss that MegoBin already has

    The config names the loss in the group `loss`. The reference experiment takes it from
    the file `configs/loss/hinge.yaml`. The override `loss=mahalanobis_bce` takes it from
    `configs/loss/mahalanobis_bce.yaml`. An override of this form replaces the whole entry.
    One with a dot, such as `loss.margin=3`, changes a single value in it. The cell shows
    both entries. `_target_` is the import path of the class that MegoBin builds from the
    entry. `clamp_threshold` is used only when `include_std` is true, so it plays no part
    here.
    """)
    return


@app.cell
def _(experiment, reference_cfg, workdir):
    shelf_cfg = experiment("loss=mahalanobis_bce", save_encoder_to=workdir / "mahalanobis.pt")

    {
        "reference": OmegaConf.to_container(reference_cfg.loss),
        "new": OmegaConf.to_container(shelf_cfg.loss),
    }
    return (shelf_cfg,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    `make_plan` runs the contract check without computing anything. It resolves the order
    of the stages and compares what each part needs with what the others provide. A stage is
    a slot as the pipeline runs it, and the stage of the Encoder slot is called `embedder`.
    The check includes the inside of that stage: what the loss needs from the pair sampler
    and from the encoder network.

    `make_plan` takes four things: the stages that `build_stages` makes from the config, the
    target (the port that the run has to deliver, here `bins`), the manifest (what the
    dataset folder offers, such as the feature tables and the contig FASTA file) and the
    list of interventions. An intervention is a note in the config
    (`pipeline.interventions`) on one change to the reference method, and `run_pipeline`
    copies the notes into the record of the run. MegoBin does not find such changes by
    itself: the list holds what the author of a config wrote down. `make_plan` checks only
    the form of a note, which needs a name and a level from L0 to L3. A study would note the
    swapped loss there. This notebook leaves the list empty to stay short.
    """)
    return


@app.function
def check(cfg):
    """Ask MegoBin whether the parts of an experiment fit, without running it."""
    plan = make_plan(build_stages(cfg), cfg.pipeline.target, Manifest.from_cfg(cfg), [])
    return {"fits": plan.ok, "problems": [str(problem) for problem in plan.problems]}


@app.cell
def _(shelf_cfg):
    check(shelf_cfg)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    What does a loss that does not fit look like? `mahalanobis_bce` has a setting,
    `include_std`, that makes it need a second content label of `z`: `var`, the variance
    that the UncertainGen encoder learns. The loss then declares `var` in its `needs`. The
    SemiBin2 encoder sends only `mu`, the embedding itself.
    """)
    return


@app.cell
def _(experiment):
    check(experiment("loss=mahalanobis_bce", "loss.include_std=true"))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The message names the stage and the loss, the port, the missing content label and what
    the encoder offers. `run_pipeline` makes the same check before it starts the first
    stage, and stops there with a `ContractError`. With the default setting the loss fits,
    so the run can go ahead.

    ### Step 3: run it and compare with the genomes
    """)
    return


@app.cell
def _(genome_of, shelf_cfg, workdir):
    shelf = run_pipeline(shelf_cfg, run_dir=workdir / "mahalanobis")

    shelf_bins = bins_by_genome(shelf.data["bins"], genome_of)
    {
        "status of the run": shelf.status["status"],
        "bins": len(shelf_bins),
        "contigs without a bin": int((shelf.data["bins"].labels < 0).sum()),
    }
    return shelf, shelf_bins


@app.cell(hide_code=True)
def _(shelf_bins):
    if recovers_genomes(shelf_bins):
        _outcome = (
            "The contract check passed, the run finished without an error and the bins are "
            "the genomes. On this computer the mismatch described below did not show."
        )
    elif len(shelf_bins) == 0:
        _outcome = (
            "The contract check passed and the run finished without an error. Still, no "
            "contig got a bin."
        )
    else:
        _outcome = (
            "The contract check passed and the run finished without an error. Still, the "
            "bins are not the genomes."
        )
    mo.md(f"""
    *Can you see that the step is correct?* {_outcome}

    ### Back to the condition

    When a step fails, Pólya's advice is to go back and read the problem again.

    *Did you use the whole condition?* The condition written down above is about ports and
    content labels. Think about what the Binner does with the embedding it receives, then
    open the answer.
    """)
    return


@app.cell(hide_code=True)
def _(reference_cfg):
    _radii = list(reference_cfg.binner.eps_values)
    mo.accordion(
        {
            "Answer": mo.md(
                f"""
                The reference Binner is a DBSCAN ensemble. It joins two contigs when their
                distance in the embedding is below a radius. It tries {len(_radii)} radii,
                from {min(_radii)} to {max(_radii)} (`binner.eps_values`), and keeps the
                groups that score best on the marker genes, whichever radius they come
                from. A group that adds up to less than
                {reference_cfg.binner.minfasta:,} bases is not kept as a bin
                (`binner.minfasta`).

                No declaration states these radii. The loss decides how far apart the
                contigs end up, so the two parts depend on each other through the scale of
                the embedding.
                """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The next cells measure that scale. For every contig, `nearest` finds the distance to the
    nearest contig of its own genome and to the nearest contig of another genome. `measure`
    puts three of these distances in one row: the smallest and the largest distance to a
    contig of the same genome, and the smallest distance to a contig of another genome. Next
    to them it puts the largest radius of the Binner and the outcome. `correct` says whether
    the bins are the genomes.
    """)
    return


@app.cell
def _(genome_of):
    def nearest(result):
        """Per contig: distance to the nearest contig of its genome and of another genome."""
        kept = result.data["z_kept"]  # the embedding that the Filter passes on
        z = np.asarray(kept.z.array("mu"), dtype=float)
        genome = np.array([genome_of[str(name)] for name in kept.names])

        distance = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=-1)
        np.fill_diagonal(distance, np.inf)  # a contig is not its own neighbour
        same = genome[:, None] == genome[None, :]
        return pd.DataFrame(
            {
                "same genome": np.where(same, distance, np.inf).min(axis=1),
                "another genome": np.where(same, np.inf, distance).min(axis=1),
            },
            index=pd.Index([str(name) for name in kept.names], name="contig"),
        )

    def measure(name, cfg, result):
        """One row of the comparison: distances, the Binner's largest radius, the outcome."""
        distances = nearest(result)
        bins = bins_by_genome(result.data["bins"], genome_of)
        return {
            "experiment": name,
            "same genome, min": distances["same genome"].min(),
            "same genome, max": distances["same genome"].max(),
            "another genome, min": distances["another genome"].min(),
            "largest radius": max(cfg.binner.eps_values),
            "bins": len(bins),
            "correct": recovers_genomes(bins),
        }

    return measure, nearest


@app.cell
def _(measure, reference, reference_cfg, shelf, shelf_cfg):
    hinge_row = measure("hinge", reference_cfg, reference)
    shelf_row = measure("Mahalanobis BCE", shelf_cfg, shelf)

    pd.DataFrame([hinge_row, shelf_row]).round(2)
    return hinge_row, shelf_row


@app.cell(hide_code=True)
def _(hinge_row, reference_cfg, shelf_row):
    _fit = (
        "The table fits this reading: under the hinge loss the nearest contig of the same "
        f"genome is at most {hinge_row['same genome, max']:.2f} away, less than the margin, "
        "and under the Mahalanobis BCE loss it is at least "
        f"{shelf_row['same genome, min']:.2f} away."
        if hinge_row["same genome, max"] < reference_cfg.loss.margin < shelf_row["same genome, min"]
        else "On this computer the table does not show that difference."
    )
    mo.md(f"""
    With the hinge loss every contig has a contig of its own genome within a distance of
    {hinge_row["same genome, max"]:.2f}. That is below the largest radius, which is
    {hinge_row["largest radius"]}, and leaves
    {hinge_row["largest radius"] - hinge_row["same genome, max"]:.2f} to spare. The nearest
    contig of another genome is at least {hinge_row["another genome, min"]:.2f} away.

    With the Mahalanobis BCE loss the two closest contigs of the whole dataset are
    {min(shelf_row["same genome, min"], shelf_row["another genome, min"]):.2f} apart. No
    radius of the Binner reaches that far, so
    every contig stays alone. Every contig has {CONTIG_LENGTH:,} bases, far below the
    {reference_cfg.binner.minfasta:,} that a bin needs.

    So the answer to the open question is no. The declared condition covers what the parts
    send to each other. The scale of the embedding is outside it, and the dataset with a
    known answer showed the gap.

    *Why is the scale different?* The formulas suggest a reason. For a cannot-link pair at
    distance `d`, the hinge loss is `max(0, margin - d)²`. It is 0 once the two contigs are
    `margin` apart, which is 1 here, so the push stops there. With `include_std` off, the
    Mahalanobis BCE loss of the same pair is `-log(1 - exp(-d²/2))`. It is above 0 at every
    distance, so the push gets weaker with distance and never stops. Two contigs of one
    genome are a cannot-link pair too, so this loss also spreads the contigs of a genome.
    The contigs of one genome were made with similar features, and under both losses they
    stay closer to each other than to the other genomes, as the table shows.

    {_fit} This is a reading of the formulas. The notebook does not test it, apart from the
    margin, which the "Try it" at the end changes.

    ### Step 3 again: a Binner that fits the loss

    Two ways are open: change the loss, or change the radii of the Binner. The second costs
    one override. `resume_from` loads the encoder network that step 3 trained, so nothing is
    trained again. The table says where a radius has to lie: above
    {shelf_row["same genome, max"]:.2f}, so that every contig finds its genome, and below
    {shelf_row["another genome, min"]:.2f}, so that genomes stay apart.
    """)
    return


@app.cell
def _(experiment, genome_of, workdir):
    wide_cfg = experiment(
        "loss=mahalanobis_bce",
        f"resume_from={workdir / 'mahalanobis.pt'}",
        "binner.eps_values=[1.0,1.5,2.0,2.5,3.0,3.5]",
    )
    wide = run_pipeline(wide_cfg, run_dir=workdir / "mahalanobis-wider-radii")

    wide_bins = bins_by_genome(wide.data["bins"], genome_of)
    wide_bins
    return wide, wide_bins, wide_cfg


@app.cell(hide_code=True)
def _(shelf_row, wide_bins, wide_cfg):
    _outcome = (
        "The network that step 3 trained now gives the three genomes."
        if recovers_genomes(wide_bins)
        else "With these radii the bins still differ from the genomes on this platform."
    )
    _radii = list(wide_cfg.binner.eps_values)
    _inside = [
        str(_radius)
        for _radius in _radii
        if shelf_row["same genome, max"] < _radius < shelf_row["another genome, min"]
    ]
    _which = (
        f"Of the {len(_radii)} radii in this run, {' and '.join(_inside)} lie in it."
        if _inside
        else f"On this computer none of the {len(_radii)} radii in this run lies in it."
    )
    mo.md(f"""
    {_outcome} The Binner tries every radius of its list and keeps the groups that score
    best on the marker genes, so it is enough that some radii lie in the range named above.
    {_which}

    The new experiment is `semibin2_longread` with two changes that belong together: the
    loss and the radii. These radii were read off a table that uses the known genomes. A
    real metagenome has no such table, so there the radii are an open choice.

    ### Step 4: write a loss of our own

    A loss is a class with one declaration and one method. `needs` says what it reads, by
    port and content label. On the port `batch`, from the pair sampler, that is `views=2`,
    the two members of a pair, and `label`, the pair label. On the port `z`, from the
    encoder network, it is `mu`, the embedding. `needs` is a declaration, and `forward`
    does the work. During training the trainer hands each batch to the encoder network,
    which calls `forward` once, with the embeddings of the two members of every pair, `z_i`
    and `z_j`, and the pair labels. `forward` returns one number. The encoder network hands over each embedding as a `Z`
    object, which holds the array under its content label `mu`. `as_z`, from `megobin.z`,
    lets the loss accept a bare tensor as well.

    The loss below is the hinge loss with one change. The pair sampler draws 1000
    cannot-link pairs for every must-link pair (`pair_sampler.ratio`). It draws them at
    random and anew in every epoch, so with 36 contigs the same pair comes up many times.
    The hinge loss takes the mean over all pairs of a batch. Here each kind of pair is
    averaged on its own, so both kinds have the same weight. The margin stays at 1, as in
    the reference loss.
    """)
    return


@app.class_definition
class BalancedHingeLoss(nn.Module):
    """Hinge loss in which must-link and cannot-link pairs have the same weight."""

    needs = {"batch": frozenset({"views=2", "label"}), "z": frozenset({"mu"})}

    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, z_i, z_j, label):
        distance = torch.norm(as_z(z_i).array("mu") - as_z(z_j).array("mu"), dim=-1)
        pull = label * distance.square()  # must-link pairs: closer is better
        push = (1 - label) * torch.relu(self.margin - distance).square()  # cannot-link pairs
        n_must = label.sum().clamp(min=1)  # a batch can have no must-link pair
        n_cannot = (1 - label).sum().clamp(min=1)
        return pull.sum() / n_must + push.sum() / n_cannot


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    *Can you see that the step is correct?* `ContrastiveLoss` is the `Protocol` that
    describes a loss. The check below is `True` when the class has everything a loss needs.
    """)
    return


@app.cell
def _():
    isinstance(BalancedHingeLoss(), ContrastiveLoss)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    In the repository, the import path in `_target_` follows from the file the class is
    saved in, for example `megobin.losses.balanced_hinge.BalancedHingeLoss`. A class written
    in a notebook has no such path, so `as_target` gives it one.
    """)
    return


@app.function
def as_target(cls):
    """Give a class from this notebook an import path that a config can name."""
    module = sys.modules.setdefault("notebook_parts", types.ModuleType("notebook_parts"))
    setattr(module, cls.__name__, cls)
    return f"notebook_parts.{cls.__name__}"


@app.cell
def _(experiment):
    own_cfg = experiment()
    own_cfg.loss = {"_target_": as_target(BalancedHingeLoss), "margin": 1.0}

    check(own_cfg)
    return (own_cfg,)


@app.cell
def _(genome_of, own_cfg, workdir):
    own = run_pipeline(own_cfg, run_dir=workdir / "balanced-hinge")

    own_bins = bins_by_genome(own.data["bins"], genome_of)
    own_bins
    return own, own_bins


@app.cell(hide_code=True)
def _(own_bins):
    _verdict = (
        "the bins are the three genomes"
        if recovers_genomes(own_bins)
        else "the bins differ from the genomes"
    )
    mo.md(f"""
    *Can you see that the step is correct?* The contract check says that the new loss fits,
    and the run gives the table above: {_verdict}. This is the second new experiment of the
    notebook, `semibin2_longread` with a loss written here and no other change.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Look back

    *Can you check the result?* The table has one row for each of the four experiments of
    this notebook. The second and the third row use the same trained network and differ only
    in the radii of the Binner. The first and the last row are the hinge loss and the
    balanced hinge loss.
    """)
    return


@app.cell
def _(
    measure,
    own,
    own_cfg,
    reference,
    reference_cfg,
    shelf,
    shelf_cfg,
    wide,
    wide_cfg,
):
    runs = [
        ("hinge", reference_cfg, reference),
        ("Mahalanobis BCE", shelf_cfg, shelf),
        ("Mahalanobis BCE, wider radii", wide_cfg, wide),
        ("balanced hinge", own_cfg, own),
    ]
    measured = pd.DataFrame([measure(*run) for run in runs])
    measured.round(2)
    return measured, runs


@app.cell(hide_code=True)
def _(measured, nearest, runs):
    _blue, _grey, _ink = "#0b7bc2", "#b3b3b3", "#111111"
    _bars = [nearest(_result) for _, _, _result in runs]
    _far = max(_bar["another genome"].max() for _bar in _bars)
    _last = len(runs) - 1

    with plt.rc_context(
        {
            "font.size": 9,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "in",
            "ytick.left": False,
        }
    ):
        _fig, _ax = plt.subplots(figsize=(6.4, 2.9), constrained_layout=True)
        for _i, _bar in enumerate(_bars):
            _y = _last - _i  # the first experiment goes at the top
            _row = measured.iloc[_i]
            for _column, _colour in (("same genome", _blue), ("another genome", _grey)):
                _ax.plot(
                    [_bar[_column].min(), _bar[_column].max()],
                    [_y, _y],
                    color=_colour,
                    linewidth=6,
                    solid_capstyle="butt",
                )
            _ax.plot(
                _row["largest radius"],
                _y,
                marker="|",
                markersize=17,
                markeredgewidth=1.6,
                color=_ink,
                linestyle="none",
            )
            if _row["correct"]:
                _outcome = "the genomes"
            elif _row["bins"] == 0:
                _outcome = "no bins"
            else:
                _outcome = "other bins"
            _ax.annotate(
                _outcome,
                xy=(_far, _y),
                xytext=(10, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                color=_ink,
            )

        _ax.set_yticks(range(len(runs)))
        _ax.set_yticklabels([_name.replace(", ", ",\n") for _name, _, _ in runs[::-1]])
        _ax.set_ylim(-0.6, _last + 0.6)
        _ax.set_xlim(0, _far * 1.25)
        _ax.set_xticks(range(0, int(np.ceil(_far)) + 1))
        _ax.set_xlabel("Distance to the nearest contig in the embedding")
        _ax.legend(
            handles=[
                Line2D([], [], color=_blue, linewidth=6, solid_capstyle="butt"),
                Line2D([], [], color=_grey, linewidth=6, solid_capstyle="butt"),
                Line2D(
                    [],
                    [],
                    color=_ink,
                    marker="|",
                    markersize=11,
                    markeredgewidth=1.6,
                    linestyle="none",
                ),
            ],
            labels=["of the same genome", "of another genome", "largest radius of the Binner"],
            loc="lower left",
            bbox_to_anchor=(0.0, 1.0),
            ncol=3,
            frameon=False,
            handlelength=1.2,
            columnspacing=1.4,
            borderaxespad=0.2,
        )
    _fig
    return


@app.cell(hide_code=True)
def _(measured, reference_cfg):
    _reach = measured["largest radius"] > measured["same genome, max"]
    _takeaway = (
        "In these four experiments the genomes come out as bins when the largest radius "
        "of the Binner lies to the right of the blue range, and only then."
        if (_reach == measured["correct"]).all()
        else "In these four experiments the place of the largest radius does not tell "
        "whether the genomes come out as bins."
    )
    _into_grey = int((measured["largest radius"] >= measured["another genome, min"]).sum())
    _beyond = (
        "In none of them does it reach the grey range, so the figure cannot show what "
        "happens when it does."
        if _into_grey == 0
        else f"In {_into_grey} of them it also reaches the grey range."
    )
    _spare = measured["largest radius"] - measured["same genome, max"]
    _narrow = [
        (_name, _gap)
        for _name, _gap in zip(measured["experiment"], _spare, strict=True)
        if 0 < _gap < 0.1
    ]
    _caution = (
        f"For {' and '.join(_name for _name, _ in _narrow)} the largest radius clears the "
        f"blue range by only {' and '.join(f'{_gap:.2f}' for _, _gap in _narrow)}, so "
        "another seed or another dataset could change the outcome there."
        if _narrow
        else ""
    )

    _rows = measured.set_index("experiment")
    _hinge, _balanced, _shelf = (
        _rows.loc[_name] for _name in ("hinge", "balanced hinge", "Mahalanobis BCE")
    )
    _same_outcome = (
        "Both give the three genomes."
        if _hinge["correct"] and _balanced["correct"]
        else "On this computer they do not both give the three genomes."
    )
    _closest = min(_shelf["same genome, min"], _shelf["another genome, min"])
    _alone = (
        "so the Binner could not join any two contigs"
        if _closest > _shelf["largest radius"]
        else "so on this computer the Binner could join some contigs"
    )
    mo.md(f"""
    **{_takeaway}** The largest radius lies to the right of the blue range in
    {int(_reach.sum())} of the {len(measured)} experiments. {_beyond} Each bar runs from the
    smallest to the largest of 36 distances, one per contig: to the nearest contig of the
    same genome (blue) and of another genome (grey). The black mark is the largest radius
    that the Binner tries. The text at the right is the outcome. One training run per loss
    with seed {reference_cfg.seed}, on 36 made-up contigs. {_caution}

    *What did the balanced loss change?* Compare the first and the last row of the table.
    The largest distance from a contig to the nearest contig of its genome goes from
    {_hinge["same genome, max"]:.2f} to {_balanced["same genome, max"]:.2f}, and the
    smallest distance to a contig of another genome goes from
    {_hinge["another genome, min"]:.2f} to {_balanced["another genome, min"]:.2f}.
    {_same_outcome} One run per loss does not show whether the difference comes from the
    loss or from chance.

    *What did the contract check cover?* It covered what the parts send to each other: the
    loss got the pair labels and the embedding it asked for. It did not cover the scale of
    the embedding, and nothing in MegoBin declares that scale. A short run on a dataset with
    a known answer showed the mismatch here, and such a run is cheap before a long run with
    a new combination of parts. A pass on made-up data does not show that the scale will fit
    on real data.

    One comparison needs no known answer: the distance from each contig to its nearest
    contig, set against the largest radius of the Binner. In step 3 the smallest of these
    distances was {_closest:.2f} and the largest radius was {_shelf["largest radius"]:g},
    {_alone}. The same comparison works on a real metagenome, where it can show that the
    radii are too small but not which radii are right.

    *Can you get it another way?* The same swaps work from the command line, in a clone of
    MegoBin and on a dataset folder of your own (`data/mydata` below). There the Binner
    finds the marker genes with `hmmsearch`, so no table is handed over. With pixi, put
    `pixi run` in front of the commands. A loss that MegoBin already has is one word, and
    the radii are one more override:

    ```bash
    python megobin/pipeline.py --config-name experiment/semibin2_longread \\
      dataset.path=data/mydata loss=mahalanobis_bce \\
      'binner.eps_values=[1.0,1.5,2.0,2.5,3.0,3.5]'
    ```

    The radii in this command fit the made-up dataset. They are not a recommendation for
    real data. For a loss of your own, save the class as `megobin/losses/balanced_hinge.py`
    and add the file `configs/loss/balanced_hinge.yaml`:

    ```yaml
    _target_: megobin.losses.balanced_hinge.BalancedHingeLoss
    margin: 1.0
    ```

    Then `loss=balanced_hinge` selects it:

    ```bash
    python megobin/pipeline.py --config-name experiment/semibin2_longread \\
      dataset.path=data/mydata loss=balanced_hinge
    ```

    A part that stays in the repository also gets a test.
    `docs/07-testing/testing-new-components.md` says where it goes.

    *Where else can you use this?* The other parts inside the Encoder slot are swapped the
    same way: the pair sampler, the encoder network and the trainer. Each is a class, a YAML
    file in the config group of that name (`pair_sampler`, `encoder`, `trainer`), and one
    override.

    Try it: in the cell of step 1, change `experiment()` to `experiment("loss.margin=3")`
    and look at the first row of the table above the figure. What happens to the distances,
    and to the bins?

    ### To keep

    - The problem: a new experiment that differs from `semibin2_longread` in one part inside
      the Encoder slot, the loss.
    - The idea that unlocked it: a loss is a class with `needs` and `forward`, and one
      override selects it. The contract check covers what the parts send to each other. The
      scale of the embedding is outside it, so a new loss gets a first run on a dataset with
      a known answer.
    - Where to use it again: for any part inside a slot, and before every long run of a new
      combination of parts.
    """)
    return


if __name__ == "__main__":
    app.run()
