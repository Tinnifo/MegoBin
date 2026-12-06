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
#     pixi run notebook-binner
# or open it in the browser, without installing anything:
#     https://molab.marimo.io/github/Tinnifo/MegoBin/blob/main/notebooks/swap_the_binner.py

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Swap a large part: the binner")

with app.setup(hide_code=True):
    import sys
    import tempfile
    import time
    import types
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    import megobin
    from megobin.binners.base import Binner
    from megobin.manifest import Manifest
    from megobin.pipeline import build_stages, make_plan, run_pipeline
    from megobin.ports import Bins
    from megobin.testrun import (
        N_GENOMES,
        bins_by_genome,
        make_dataset,
        recovers_genomes,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Swap a large part: the binner

    Binning groups contigs, the assembled pieces of DNA of a metagenome, into bins, ideally
    one bin per genome. MegoBin runs a binning method as a chain of slots: Features,
    Encoder, Filter, Binner. Features reads the feature tables of the contigs, the Encoder
    turns them into an embedding, the Filter can drop contigs, and the Binner groups the
    rest into bins. A slot takes one part, and the part can be swapped. Here you make a new
    experiment out of an existing one by replacing the part in one slot, the Binner. The existing experiment is
    `semibin2_longread`. The new binner is K-medoid, the procedure that the DNABERT-S paper
    uses to evaluate its embeddings.

    The steps come in the order of George Pólya's *How to Solve It*: understand the problem,
    plan, carry out the plan, look back.

    This is a marimo notebook. Opened with marimo, all its cells run at the start, and when
    you change a cell, marimo runs the cells that depend on it again. A name that starts
    with an underscore, such as `_start`, belongs to one cell only. Running all cells takes
    up to a minute on a laptop CPU, and most of that is step 1, where the reference
    experiment trains a small network. The data are made up, so the result says nothing
    about binning quality on real metagenomes.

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

    *What is the unknown?* A new experiment: `semibin2_longread` with a different binner. A
    binner turns the embedding of the contigs into bins, which means one bin number per
    contig.

    *What is given?*

    - A dataset with a known answer: 36 made-up contigs drawn from 3 genomes, 12 contigs
      each. It is the dataset of MegoBin's test run, and a cell below builds it.
    - The reference experiment, `semibin2_longread`. Its Binner slot holds the DBSCAN
      ensemble binner of SemiBin2.
    - Another way to cluster an embedding: K-medoid, as written in the DNABERT-S evaluation
      code.

    *What is the condition?* The new part has to fit the slot. Every part of MegoBin declares
    what it needs and what it provides, by port and content label. A port is a named piece of
    data that one slot hands to the next, and its content labels say what is in it. A binner
    needs the port `z_kept`, the embedding that the Filter passes on, with the content label
    `mu`: one vector per contig, the point where the encoder places it. A binner provides the
    port `bins` with the content label `one_label_per_contig`, which is one bin number per
    contig. MegoBin compares these declarations along the whole chain before it computes
    anything. That comparison is the contract check.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.Html(
        """
        <div style="max-width: 860px; margin: 0 auto">
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 540" width="100%" role="img"
             aria-label="The semibin2_longread experiment as a chain of four slots: Features, Encoder, Filter and Binner. Contigs go in, bins come out. The Binner slot gets a new part, K-medoid, in place of the DBSCAN ensemble. The other three slots stay as they are. The binner reads the embedding of every contig and gives one bin number per contig."
             font-family="Helvetica, Arial, sans-serif" fill="#111111">
          <defs><marker id="head-binner" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="#111111"/></marker></defs>
          <rect width="960" height="540" fill="#ffffff"/>
          <text x="60" y="72" font-size="40" font-weight="bold" fill="#0b7bc2">Swap the Binner</text>

          <rect x="160" y="210" width="636" height="124" rx="22" fill="#d9d9d9" stroke="#111111" stroke-width="1.5"/>
          <text x="184" y="320" font-size="14" fill="#4d4d4d">experiment: semibin2_longread</text>

          <g stroke="#111111" stroke-width="1.5">
            <rect x="182" y="240" width="118" height="40" rx="7" fill="#ffffff"/>
            <rect x="340" y="240" width="118" height="40" rx="7" fill="#ffffff"/>
            <rect x="498" y="240" width="118" height="40" rx="7" fill="#ffffff"/>
            <rect x="656" y="240" width="118" height="40" rx="7" fill="#4d4d4d"/>
          </g>
          <g font-size="15" text-anchor="middle">
            <text x="241" y="265">Features</text>
            <text x="399" y="265">Encoder</text>
            <text x="557" y="265">Filter</text>
            <text x="715" y="265" fill="#ffffff">Binner</text>
          </g>
          <text x="84" y="265" font-size="15" text-anchor="middle" font-family="'Courier New', monospace">contigs</text>
          <text x="890" y="265" font-size="15" text-anchor="middle" font-family="'Courier New', monospace">bins</text>

          <g stroke="#111111" stroke-width="1.5" marker-end="url(#head-binner)">
            <line x1="122" y1="260" x2="180" y2="260"/>
            <line x1="300" y1="260" x2="338" y2="260"/>
            <line x1="458" y1="260" x2="496" y2="260"/>
            <line x1="616" y1="260" x2="654" y2="260"/>
            <line x1="774" y1="260" x2="862" y2="260"/>
          </g>

          <g stroke="#111111" stroke-width="3" stroke-dasharray="3 6" fill="none">
            <line x1="399" y1="166" x2="399" y2="238"/>
            <line x1="715" y1="166" x2="715" y2="238"/>
            <line x1="84" y1="276" x2="84" y2="386"/>
            <line x1="635" y1="268" x2="635" y2="386"/>
            <line x1="826" y1="268" x2="826" y2="446"/>
          </g>
          <text x="399" y="154" font-size="17" font-weight="bold" text-anchor="middle">These three slots stay as they are</text>
          <text x="715" y="132" font-size="17" font-weight="bold" text-anchor="middle">This slot gets a new part:</text>
          <text x="715" y="154" font-size="17" font-weight="bold" text-anchor="middle"><tspan fill="#0b7bc2">K-medoid</tspan> for the DBSCAN ensemble</text>

          <text x="60" y="410" font-size="17" font-weight="bold"><tspan fill="#0b7bc2">36</tspan> made-up contigs</text>
          <text x="60" y="432" font-size="17" font-weight="bold">from <tspan fill="#0b7bc2">3</tspan> genomes</text>

          <text x="650" y="410" font-size="17" font-weight="bold" text-anchor="end">Reads the embedding of every contig</text>
          <text x="650" y="432" font-size="14" text-anchor="end" font-family="'Courier New', monospace">port z_kept, content label mu</text>

          <text x="900" y="470" font-size="17" font-weight="bold" text-anchor="end">Gives one bin number per contig</text>
          <text x="900" y="492" font-size="14" text-anchor="end" font-family="'Courier New', monospace">port bins</text>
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
    per contig: the frequencies of the 136 k-mers of length 4 (a k-mer and its reverse
    complement count as one), then the mean and the variance of the read depth.
    `data_split.csv` has the k-mer frequencies of the two halves of every contig, which make
    the pairs that the encoder is trained on, and `contigs.fasta` has the sequences.
    `genome_of` is the known answer: it maps every contig to its genome. The table shows one
    contig of each genome.
    """)
    return


@app.cell
def _():
    workdir = Path(tempfile.mkdtemp(prefix="megobin-notebook-"))
    genome_of, markers = make_dataset(workdir / "dataset")

    features = pd.read_csv(workdir / "dataset" / "data.csv", index_col=0)
    features.index.name = "contig"
    features.columns = [f"k-mer {i + 1}" for i in range(136)] + ["depth mean", "depth variance"]
    features.iloc[[0, 12, 24], [0, 1, 2, 136, 137]].round(4)
    return genome_of, markers, workdir


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Plan

    *Have you seen this before?* The binner that the experiment already uses has the shape we
    need: a class with four declarations (`needs`, `provides`, `embedding`, `bindings`) and one
    method, `cluster`. A new binner keeps the shape and changes the method.

    *Which slots have to run again when only the Binner changes?* Think about it, then open
    the answer.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Answer": mo.md(
                r"""
                Only the Binner has new work to do. Features, Encoder and Filter come before
                it and do not depend on it. MegoBin still runs all four in the second run,
                and three of them cost little there. The features are read from the files
                of the dataset. The encoder is loaded from a file and only computes the
                embedding. The Filter of this experiment keeps every contig. The costly
                part is training the network. The first run saves the trained encoder, and
                the second run loads it with `resume_from`, so the network is trained once.
                """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The plan:

    1. Run the reference experiment once and keep the trained encoder.
    2. Write the new binner as a class.
    3. Ask MegoBin whether the new chain fits, without running it.
    4. Run the new experiment with the saved encoder.
    5. Compare both results with the known genomes.

    ## Carry out the plan

    ### Step 1: run the reference experiment

    An experiment is a YAML file in `configs/experiment/`. MegoBin reads its configs with
    Hydra, a library for configs. Hydra's `compose` reads the experiment, and each override
    changes one value, the same way an argument on the command line does. The function below
    composes every run of this notebook.

    Besides the path of the dataset, its fixed overrides switch the logger off, keep the run
    on the CPU and say where the trained encoder is saved. A run from the command line keeps
    the experiment's own settings: a TensorBoard logger, a CUDA GPU when there is one, and
    `encoder.pt` saved in the output folder of the run.
    """)
    return


@app.cell
def _(workdir):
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
        return cfg

    return (experiment,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The reference run trains the encoder and saves it as `encoder.pt`. The DBSCAN ensemble
    binner clusters the embedding at several radii. It then uses marker genes, which a
    complete genome carries once each, to choose among the candidate bins. Normally it finds
    the marker genes with the program `hmmsearch`. Here the marker genes of the made-up
    contigs come as a table, so the notebook needs no outside program. The cell also measures
    how long the run takes.
    """)
    return


@app.cell
def _(experiment, genome_of, markers, workdir):
    encoder_file = workdir / "encoder.pt"

    reference_cfg = experiment(save_encoder_to=encoder_file)
    reference_cfg.binner.contig_to_marker = markers
    _start = time.perf_counter()
    reference = run_pipeline(reference_cfg, run_dir=workdir / "reference")
    reference_seconds = time.perf_counter() - _start

    reference_bins = bins_by_genome(reference.data["bins"], genome_of)
    reference_bins
    return encoder_file, reference, reference_bins, reference_seconds


@app.cell(hide_code=True)
def _():
    mo.md(f"""
    *Can you see that the step is correct?* The table lists every bin with the genomes its
    contigs come from. A correct result has {N_GENOMES} rows of 12 contigs, each from one
    genome.

    The next cell shows what the run recorded about itself: its status, the stages in the
    order they ran, and a summary. A stage is a slot as the pipeline runs it, and the stage
    `embedder` is the Encoder slot. In the summary, `n_dropped_by_filter` counts the contigs
    that the Filter removed. The Filter of this experiment, `no_op`, keeps every contig.
    """)
    return


@app.cell
def _(reference):
    {key: reference.status[key] for key in ("status", "order", "summary")}
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Step 2: write the new binner

    K-medoid, as written in the DNABERT-S evaluation code, compares embeddings by their dot
    product. The class below first scales every embedding to length 1, so the dot product
    of two embeddings is their cosine similarity. Two contigs count as similar when it is at
    least `min_similarity`. For every contig the binner adds up its similarities to the
    similar contigs that have no bin yet, and it takes the contig with the largest sum as a
    seed. The seed is the first centre. The binner collects the contigs without a bin whose
    dot product with the centre is at least `min_similarity`, moves the centre to their mean
    and collects again, three times in all (`refine_steps`). The contigs of the third round
    become a bin. The binner repeats this with the contigs that are left. Bins with fewer
    than `min_bin_size` contigs are dissolved at the end, and their contigs get the bin
    number -1, which means no bin.

    The mean is not scaled back to length 1. So from the second round on, the test against
    `min_similarity` is a little stricter than a test on the cosine similarity. The
    DNABERT-S code does the same.

    The name comes from the DNABERT-S code. The procedure takes no number of bins K, and
    from the second round on its centre is a mean, which need not be one of the contigs.

    The class is a new implementation of that procedure. The original is the function
    `KMedoid` in
    [`evaluate/utils.py`](https://github.com/MAGICS-LAB/DNABERT_S/blob/main/evaluate/utils.py)
    of DNABERT-S ([Zhou et al., arXiv:2402.08777](https://arxiv.org/abs/2402.08777)).

    The four declarations at the top of the class are its contract. `needs` and `provides`
    name ports and content labels. A binner can need more than one port, so `embedding` says
    which one `cluster` receives as its array: the content label `mu` of the port `z_kept`.
    `bindings` lists further values that the binner
    wants handed over when it is built. It is empty here, because this binner needs nothing
    besides the embedding. The DBSCAN binner, for comparison, also asks for the contig FASTA
    file.
    """)
    return


@app.class_definition
class KMedoidBinner:
    """K-medoid binning on the cosine similarity of the embedding."""

    needs = {"z_kept": frozenset({"mu"})}
    provides = {"bins": frozenset({"one_label_per_contig"})}
    embedding = ("z_kept", "mu")  # the array that cluster() receives
    bindings: dict[str, str] = {}

    def __init__(self, min_similarity=0.9, min_bin_size=10, refine_steps=3):
        self.min_similarity = min_similarity
        self.min_bin_size = min_bin_size
        self.refine_steps = refine_steps

    def cluster(self, embeddings):
        x = np.asarray(embeddings, dtype=np.float64)
        x = x / np.linalg.norm(x, axis=1, keepdims=True)  # now x @ x.T is the cosine similarity
        similarity = x @ x.T
        close = np.where(similarity >= self.min_similarity, similarity, 0.0)

        labels = np.full(len(x), -1)
        untried = np.ones(len(x), dtype=bool)  # contigs that can still become a seed
        n_found = 0
        while untried.any():
            free = labels == -1
            crowd = close[:, free].sum(axis=1)  # similarity to the free contigs nearby
            seed = int(np.argmax(np.where(untried, crowd, -np.inf)))
            untried[seed] = False

            centre = x[seed]
            members = np.zeros(len(x), dtype=bool)
            for _ in range(self.refine_steps):
                members = free & (x @ centre >= self.min_similarity)
                if not members.any():
                    break
                centre = x[members].mean(axis=0)
            if members.any():
                labels[members] = n_found
                untried[members] = False
                n_found += 1

        # Dissolve the bins that are too small and number the others 0, 1, 2, ...
        # The extra last entry of new_label is what the label -1 looks up.
        sizes = np.bincount(labels[labels >= 0], minlength=n_found)
        kept = np.flatnonzero(sizes >= self.min_bin_size)
        new_label = np.full(n_found + 1, -1)
        new_label[kept] = np.arange(len(kept))
        return new_label[labels]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    *Can you see that the step is correct?* `Binner` is the `Protocol` that describes the
    slot. The check below is `True` when the class has everything the slot asks for.
    """)
    return


@app.cell
def _():
    isinstance(KMedoidBinner(), Binner)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Step 3: ask MegoBin whether the new chain fits

    A config names a part by its import path, in the key `_target_`. In the repository that
    path follows from the file the class is saved in: a class in `megobin/binners/kmedoid.py`
    is `megobin.binners.kmedoid.KMedoidBinner`. A class written in a notebook has no such
    path, so `as_target` gives it one.
    """)
    return


@app.function
def as_target(cls):
    """Give a class from this notebook an import path that a config can name."""
    module = sys.modules.setdefault("notebook_parts", types.ModuleType("notebook_parts"))
    setattr(module, cls.__name__, cls)
    return f"notebook_parts.{cls.__name__}"


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The new experiment is the reference experiment with two changes: the Binner slot holds
    the new class, and `resume_from` points at the saved encoder. `make_plan` runs the
    contract check without computing anything: it resolves the order of the stages and
    compares what each one needs with what the others provide. It takes four things: the
    stages that `build_stages` makes from the config, the target (the port that the run has
    to deliver, here `bins`), the manifest (what the dataset folder offers, such as the
    feature tables and the contig FASTA file) and the list of interventions.

    An intervention is a note in the config (`pipeline.interventions`) on one change to the
    reference method, and `run_pipeline` copies the notes into the record of the run.
    MegoBin does not find such changes by itself: the list holds what the author of a config
    wrote down. `make_plan` checks only the form of a note, which needs a name and a level
    from L0 to L3. A study would note the swapped binner there. This notebook leaves the
    list empty to stay short.
    """)
    return


@app.cell
def _(encoder_file, experiment):
    new_cfg = experiment(f"resume_from={encoder_file}")
    new_cfg.binner = {
        "_target_": as_target(KMedoidBinner),
        "min_similarity": 0.9,
        "min_bin_size": 10,
    }

    plan = make_plan(build_stages(new_cfg), new_cfg.pipeline.target, Manifest.from_cfg(new_cfg), [])
    {"fits": plan.ok, "stage order": plan.order, "problems": [str(p) for p in plan.problems]}
    return (new_cfg,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    What does a part that does not fit look like? Suppose the binner also asked for a second
    content label on `z_kept`: `var`, the variance that some encoders give with the
    embedding. The Filter passes on `mu` only.
    """)
    return


@app.cell
def _(encoder_file, experiment):
    class NeedsVariance(KMedoidBinner):
        needs = {"z_kept": frozenset({"mu", "var"})}

    misfit_cfg = experiment(f"resume_from={encoder_file}")
    misfit_cfg.binner = {"_target_": as_target(NeedsVariance)}

    misfit = make_plan(
        build_stages(misfit_cfg), misfit_cfg.pipeline.target, Manifest.from_cfg(misfit_cfg), []
    )
    {"fits": misfit.ok, "problems": [str(p) for p in misfit.problems]}
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The message names the stage that asks, the port, the missing content label, and what is
    offered and by which stage. It says `filter` because the Filter stage is the one that
    provides the port `z_kept`. `run_pipeline` makes the same check before it starts the
    first stage, and stops there with a `ContractError`.

    ### Step 4: run the new experiment

    All four stages run again. The features are read from the files, the encoder is loaded
    from the file of step 1 and computes the embedding, and nothing is trained. The cell
    measures the time again.
    """)
    return


@app.cell
def _(genome_of, new_cfg, workdir):
    _start = time.perf_counter()
    new = run_pipeline(new_cfg, run_dir=workdir / "kmedoid")
    new_seconds = time.perf_counter() - _start

    new_bins = bins_by_genome(new.data["bins"], genome_of)
    new_bins
    return new, new_bins, new_seconds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The record of this run lists the same four stages as in step 1. The cell after it runs
    the reference experiment once more, now with the saved encoder, to measure how much of
    the first run was training.
    """)
    return


@app.cell
def _(new):
    {key: new.status[key] for key in ("status", "order", "summary")}
    return


@app.cell
def _(encoder_file, experiment, markers, workdir):
    _cfg = experiment(f"resume_from={encoder_file}")
    _cfg.binner.contig_to_marker = markers
    _start = time.perf_counter()
    run_pipeline(_cfg, run_dir=workdir / "reference-again")
    again_seconds = time.perf_counter() - _start
    return (again_seconds,)


@app.cell(hide_code=True)
def _(again_seconds, new_bins, new_seconds, reference_bins, reference_seconds):
    def _verdict(table):
        return "the bins are the three genomes" if recovers_genomes(table) else "the bins differ from the genomes"

    _share = (
        "so most of the first run was training"
        if again_seconds < reference_seconds / 2
        else "so on this computer training was not most of the first run"
    )
    mo.md(f"""
    ## Look back

    *Can you check the result?* The dataset has a known answer, so both tables can be
    compared with it. DBSCAN ensemble: {_verdict(reference_bins)}. K-medoid:
    {_verdict(new_bins)}. Both runs used the same trained encoder, so any difference comes
    from the Binner alone.

    The reference run, which trains the network, took {reference_seconds:.1f} s on the
    computer that ran this notebook. The same experiment with the saved encoder took
    {again_seconds:.1f} s, {_share}. The K-medoid run, which also loads the saved encoder,
    took {new_seconds:.2f} s.

    *What happens at the limits?* The K-medoid binner has a number that the DBSCAN ensemble
    does not have: `min_similarity`. The run used 0.9, which was a guess. In the DNABERT-S
    evaluation the threshold is computed from a labelled dataset. A real metagenome has no
    labels, so this number is the open question of the new experiment. `min_bin_size` is a
    second number of this kind. It is 10 here because every made-up genome has 12 contigs.

    Try it: move the slider `min_similarity` below down to 0.8 and up to 0.99, and watch
    the table of bins under it. The slider is made in a folded cell, and the code reads its
    value as `threshold.value`.
    """)
    return


@app.cell(hide_code=True)
def _():
    threshold = mo.ui.slider(
        0.6, 1.0, step=0.01, value=0.9, label="min_similarity", show_value=True
    )
    return (threshold,)


@app.cell
def _(genome_of, new, threshold):
    embedding = new.data["z_kept"].z.array("mu")
    contig_names = new.data["z_kept"].names

    tried = KMedoidBinner(min_similarity=threshold.value).cluster(embedding)
    mo.vstack([threshold, bins_by_genome(Bins(labels=tried, names=contig_names), genome_of)])
    return contig_names, embedding


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The next cell tries every threshold between 0.60 and 1.00 and records how many bins come
    out, how many of them hold contigs of more than one genome, how many contigs are left
    without a bin, and whether the bins are the genomes.
    """)
    return


@app.cell
def _(contig_names, embedding, genome_of):
    _rows = []
    for _t in np.round(np.arange(0.60, 1.0001, 0.005), 3):
        _labels = KMedoidBinner(min_similarity=_t).cluster(embedding)
        _table = bins_by_genome(Bins(labels=_labels, names=contig_names), genome_of)
        _rows.append(
            {
                "threshold": _t,
                "bins": len(_table),
                "bins with more than one genome": int((_table["n_genomes"] > 1).sum()),
                "contigs without a bin": int((_labels < 0).sum()),
                "bins are the genomes": recovers_genomes(_table),
            }
        )
    sweep = pd.DataFrame(_rows)
    return (sweep,)


@app.cell(hide_code=True)
def _(embedding, sweep):
    _blue, _tint, _grey = "#0b7bc2", "#a9cfea", "#8a8a8a"
    _half_step = 0.0025

    with plt.rc_context(
        {
            "font.size": 9,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    ):
        _fig, (_top, _bottom) = plt.subplots(
            2, 1, figsize=(5.4, 3.7), sharex=True, constrained_layout=True
        )
        _right = sweep[sweep["bins are the genomes"]]["threshold"]
        for _ax in (_top, _bottom):
            for _t in _right:
                _ax.axvspan(_t - _half_step, _t + _half_step, color=_tint, linewidth=0)

        _top.hlines(N_GENOMES, 0.6, 1.0, color=_grey, linewidth=0.8, linestyle="--")
        _top.annotate(
            f"{N_GENOMES} genomes",
            xy=(1.0, N_GENOMES),
            xytext=(6, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            color=_grey,
        )
        _top.step(sweep["threshold"], sweep["bins"], where="mid", color=_blue, linewidth=1.5)
        _top.set_ylabel("Bins found")
        _top.set_ylim(-0.4, max(sweep["bins"].max(), N_GENOMES) + 1.2)
        _top.set_yticks(range(0, int(max(sweep["bins"].max(), N_GENOMES)) + 1))
        if len(_right):
            _top.annotate(
                "bins are the genomes",
                xy=(_right.mean(), 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=_blue,
            )

        _bottom.step(
            sweep["threshold"], sweep["contigs without a bin"], where="mid", color=_blue, linewidth=1.5
        )
        _bottom.set_ylabel("Contigs without a bin")
        _bottom.set_ylim(-2, len(embedding) + 2)
        _bottom.set_yticks(range(0, len(embedding) + 1, 12))
        _bottom.set_xlabel("Similarity threshold (min_similarity)")
        _bottom.set_xlim(0.59, 1.075)
        _bottom.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    _fig
    return


@app.cell(hide_code=True)
def _(embedding, sweep):
    _right = sweep[sweep["bins are the genomes"]]["threshold"]
    # One range in the middle: the thresholds with the right bins follow each other
    # in the table without a gap, and the range ends before both ends of the table.
    _middle = (
        len(_right) > 0
        and _right.index.max() - _right.index.min() + 1 == len(_right)
        and sweep["threshold"].min() < _right.min()
        and _right.max() < sweep["threshold"].max()
    )
    if _middle:
        # What happens on each side of the range is counted, because it depends on
        # the embedding, and the embedding differs a little from computer to computer.
        _below = sweep[sweep["threshold"] < _right.min()]
        _above = sweep[sweep["threshold"] > _right.max()]
        _shared = int((_below["bins with more than one genome"] > 0).sum())
        _loose = int((_below["contigs without a bin"] > 0).sum())
        _lost = int((_above["contigs without a bin"] > 0).sum())
        if _shared == len(_below):
            _also = (
                f", and at {_loose} of those thresholds some contigs are left without a bin as well"
                if _loose
                else ""
            )
            _low = f"Below that range contigs of different genomes share a bin{_also}."
        else:
            _low = (
                f"Of the {len(_below)} thresholds below that range, {_shared} give a bin that "
                f"holds contigs of different genomes and {_loose} leave contigs without a bin."
            )
        if _lost == len(_above) and sweep["bins"].iloc[-1] == 0:
            _high = "Above it contigs lose their bin, until no bin is left."
        else:
            _high = f"Of the {len(_above)} thresholds above it, {_lost} leave contigs without a bin."
        _result = (
            "**K-medoid finds the three genomes only in a middle range of the threshold.** "
            f"On this embedding the bins are the genomes from {_right.min():.3f} to "
            f"{_right.max():.3f}. {_low} {_high}"
        )
    else:
        _result = (
            "**On this embedding K-medoid does not find the three genomes in one middle "
            "range of the threshold.**"
        )
    mo.md(f"""
    {_result} Top: bins found. Bottom: contigs without a bin. The blue band marks the
    thresholds where the bins are the genomes. One embedding of {len(embedding)} made-up
    contigs, {len(sweep)} thresholds from 0.60 to 1.00.

    *Can you get it another way?* The same swap works from the command line, in a clone of
    MegoBin and on a dataset folder of your own (`data/mydata` below). Save the class as
    `megobin/binners/kmedoid.py` and add the file `configs/binner/kmedoid.yaml`:

    ```yaml
    _target_: megobin.binners.kmedoid.KMedoidBinner
    min_similarity: 0.9
    min_bin_size: 10
    ```

    The two numbers are the ones of this notebook. On your data they are yours to choose.
    Then the swap is one word. Without `resume_from` the run trains an encoder first. With
    it, the run loads an encoder that an earlier run trained: a run from the command line
    saves its trained encoder as `encoder.pt` in its output folder,
    `outputs/<date>/<time>/`. With pixi, put `pixi run` in front of the command.

    ```bash
    python megobin/pipeline.py --config-name experiment/semibin2_longread \\
      dataset.path=data/mydata binner=kmedoid resume_from=outputs/<date>/<time>/encoder.pt
    ```

    A part that stays in the repository also gets a test. `docs/07-testing/testing-new-components.md`
    says where it goes.

    *Where else can you use this?* Every slot follows the same pattern: a class with
    declarations, a YAML file that names it, and a check before any compute. The notebook
    `swap_the_loss.py` uses it for a small part inside the Encoder slot.

    ### To keep

    - The problem: a new experiment that differs from `semibin2_longread` in one slot, the
      Binner.
    - The idea that unlocked it: a part is a class that declares what it needs and what it
      provides. MegoBin can check the fit before it runs anything, and the encoder that was
      trained for the reference run is used again.
    - Where to use it again: in any slot, and whenever you want to try several binners on
      one trained encoder.
    """)
    return


if __name__ == "__main__":
    app.run()
