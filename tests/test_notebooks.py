"""The marimo notebooks in ``notebooks/`` run from start to finish and reach their result.

marimo and matplotlib live in the pixi ``notebooks`` environment, so these
tests are skipped elsewhere::

    pixi run -e notebooks pytest tests/test_notebooks.py

Each notebook trains a small network on the made-up dataset of the test run,
so one test takes one to two minutes on a laptop CPU.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

from megobin.testrun import recovers_genomes

pytest.importorskip("marimo")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")  # draw the figures without a window

NOTEBOOKS = Path(__file__).parent.parent / "notebooks"


def run_notebook(name: str) -> dict:
    """Run every cell of ``notebooks/<name>.py`` and return the names the cells defined."""
    spec = importlib.util.spec_from_file_location(f"notebook_{name}", NOTEBOOKS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # marimo reads the source of a class defined in a notebook with `inspect`,
    # and `inspect` finds the file through sys.modules.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        _outputs, defs = module.app.run()
    finally:
        del sys.modules[spec.name]
        # The module that `as_target` creates for the classes of a notebook.
        sys.modules.pop("notebook_parts", None)
    return dict(defs)


def test_every_notebook_has_a_test():
    names = {path.stem for path in NOTEBOOKS.glob("*.py")}
    assert names == {"swap_the_binner", "swap_the_loss"}


def test_stored_previews_belong_to_the_current_notebooks():
    """``notebooks/__marimo__/session/`` holds the outputs of the last run.

    molab shows them before a reader has run anything. After a change to a
    notebook they are out of date: ``pixi run notebook-previews`` writes them again.
    """
    # marimo's own comparison, the one `marimo export session` uses to decide
    # whether a stored preview has to be written again. It is not part of
    # marimo's documented interface: if this import fails after an upgrade of
    # marimo, look up where the comparison moved to.
    from marimo._export._session_cache import is_session_snapshot_stale
    from marimo._utils.marimo_path import MarimoPath

    for path in sorted(NOTEBOOKS.glob("*.py")):
        stored = NOTEBOOKS / "__marimo__" / "session" / f"{path.name}.json"
        assert stored.is_file(), f"no stored preview for {path.name}"
        assert not is_session_snapshot_stale(stored, MarimoPath(str(path))), (
            f"the stored preview of {path.name} is out of date: "
            "run `pixi run notebook-previews`"
        )


def test_swap_the_binner_finds_the_genomes_with_both_binners():
    defs = run_notebook("swap_the_binner")

    assert recovers_genomes(defs["reference_bins"])  # the DBSCAN ensemble of the experiment
    assert recovers_genomes(defs["new_bins"])  # the K-medoid binner written in the notebook

    # The look-back figure says that K-medoid finds the genomes only in a middle
    # range of the threshold: there is such a range, and it ends before both
    # ends of the thresholds tried.
    sweep = defs["sweep"]
    right = sweep.loc[sweep["bins are the genomes"], "threshold"]
    assert len(right) > 0
    assert sweep["threshold"].min() < right.min()
    assert right.max() < sweep["threshold"].max()
    assert right.index.max() - right.index.min() + 1 == len(right)  # one unbroken range

    # The caption also says what happens on each side of that range.
    below = sweep[sweep["threshold"] < right.min()]
    above = sweep[sweep["threshold"] > right.max()]
    # Below it, contigs of different genomes share a bin. The sweep counts such
    # bins itself. The number of bins cannot stand in for that count: just under
    # the range a threshold can give three bins, one of them with a contig of
    # another genome. Whether a threshold of the sweep lands there depends on
    # the processor and on the number of threads that trained the encoder.
    assert (below["bins with more than one genome"] > 0).all()
    # Above it, contigs lose their bin, until no bin is left.
    assert (above["contigs without a bin"] > 0).all()
    assert sweep["bins"].iloc[-1] == 0


def test_swap_the_loss_reaches_the_result_of_each_step():
    defs = run_notebook("swap_the_loss")
    measured = defs["measured"].set_index("experiment")

    # Step 1: the reference experiment.
    assert measured.loc["hinge", "correct"]

    # Steps 2 and 3: the loss that MegoBin already has passes the contract
    # check, and the run still gives no bins, because no two contigs are
    # within the largest radius of the Binner.
    shelf = measured.loc["Mahalanobis BCE"]
    assert shelf["bins"] == 0
    closest = min(shelf["same genome, min"], shelf["another genome, min"])
    assert closest > shelf["largest radius"]

    # Step 3 again: the same encoder with wider radii.
    assert measured.loc["Mahalanobis BCE, wider radii", "correct"]

    # Step 4: the loss written in the notebook.
    assert measured.loc["balanced hinge", "correct"]

    # The caption of the look-back figure: the genomes come out as bins when the
    # largest radius lies above every contig's distance to the nearest contig of
    # its genome (to the right of the blue range), and only then.
    reach = measured["largest radius"] > measured["same genome, max"]
    assert (reach == measured["correct"]).all()

    # Numbers that the text and the diagram of the notebook state as facts.
    cfg = defs["reference_cfg"]
    assert len(defs["genome_of"]) == 36
    # Each bar of the figure covers one distance per contig: the Filter keeps all 36.
    assert all(len(defs["nearest"](result)) == 36 for _name, _cfg, result in defs["runs"])
    assert cfg.trainer.epochs == 15
    assert cfg.pair_sampler.ratio == 1000
    assert cfg.loss.margin == 1.0
    assert max(cfg.binner.eps_values) == 0.55
