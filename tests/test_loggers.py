"""The experiment trackers: TensorBoard (always there), MLflow and W&B (optional).

Each tracker is given the same calls the pipeline makes and then read back
with its own library, so the test fails if nothing was really stored. MLflow
writes to a SQLite file in a temporary folder; W&B runs in offline mode, which
needs no account and no network. The MLflow and W&B tests are skipped where
the package is not installed (it is in the pixi ``tracking`` environment).
"""

import builtins
import json
from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from megobin.pipeline import run_pipeline
from megobin.utils.logger import Logger
from megobin.utils.no_op_logger import NoOpLogger
from megobin.utils.tensorboard_logger import TensorBoardLogger
from tests.conftest import CONFIG_DIR, compose_experiment

CONFIG = {"seed": 42, "trainer": {"epochs": 2, "lr": 0.001}, "binner": {"eps": [0.1, 0.2]}}


def use(logger: Logger, checkpoint: Path) -> None:
    """The calls a pipeline run makes, in the order it makes them."""
    logger.log_config(CONFIG)
    # Two counters, as in the trainers: batches for the loss, epochs for its mean.
    for step in range(6):
        logger.log_scalars({"train/loss": 1.0 / (step + 1), "train/lr": 0.001}, step=step)
        if step % 3 == 2:
            logger.log_scalars({"train/epoch_loss": 1.0 / (step + 1)}, step=step // 3 + 1)
    logger.log_text("notes", "a short note")
    logger.log_dataframe("bins", pd.DataFrame({"bin": [0, 1], "contigs": [12, 9]}))
    logger.log_checkpoint(checkpoint, name="final")


@pytest.fixture
def checkpoint(tmp_path) -> Path:
    path = tmp_path / "model.pt"
    path.write_bytes(b"weights")
    return path


@pytest.fixture
def mlflow_store(tmp_path, monkeypatch):
    """MLflow with a store of its own in a temporary folder: ``(mlflow, uri)``."""
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)  # a local store keeps its artifacts in ./mlruns
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    yield mlflow, f"sqlite:///{tmp_path / 'mlflow.db'}"
    while mlflow.active_run() is not None:  # never leave a run open for the next test
        mlflow.end_run()


def logger_config(name: str, **values):
    """configs/logger/<name>.yaml with *values* filled in."""
    cfg = OmegaConf.load(Path(CONFIG_DIR) / "logger" / f"{name}.yaml")
    cfg.update(values)
    return cfg


# ------------------------------------------------------------ always available


def test_every_tracker_has_a_config_file():
    names = sorted(p.stem for p in (Path(CONFIG_DIR) / "logger").glob("*.yaml"))
    assert names == ["mlflow", "none", "tensorboard", "wandb"]


def test_no_op_logger_accepts_every_call(checkpoint):
    logger = NoOpLogger()
    assert isinstance(logger, Logger)
    use(logger, checkpoint)
    logger.finish()


def test_tensorboard_logger_writes_events_and_run_meta(tmp_path, checkpoint):
    logger = instantiate(logger_config("tensorboard", logdir=str(tmp_path / "tb")))
    assert isinstance(logger, TensorBoardLogger) and isinstance(logger, Logger)
    use(logger, checkpoint)
    logger.finish()

    assert list((tmp_path / "tb").glob("events.out.tfevents.*"))
    meta = json.loads((tmp_path / "tb" / "run_meta.json").read_text())
    assert meta["config"] == CONFIG
    assert {"git_sha", "env_hash"} <= set(meta)
    assert (tmp_path / "tb" / "checkpoints" / "final.pt").read_bytes() == b"weights"


@pytest.mark.parametrize("name, module", [("mlflow", "mlflow"), ("wandb", "wandb")])
def test_a_tracker_that_is_not_installed_says_how_to_install_it(name, module, monkeypatch):
    real_import = builtins.__import__

    def without_the_package(wanted, *args, **kwargs):
        if wanted == module or wanted.startswith(module + "."):
            raise ImportError(f"No module named '{module}'")
        return real_import(wanted, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_the_package)
    monkeypatch.delitem(__import__("sys").modules, module, raising=False)
    values = {"dir": None} if name == "wandb" else {"tracking_uri": None}
    with pytest.raises(Exception) as err:
        instantiate(logger_config(name, **values))
    message = str(err.value.__cause__ or err.value)
    assert f"logger={name} needs the Python package `{module}`" in message
    assert "pixi run -e tracking" in message
    assert f'pip install -e ".[{name}]"' in message


def test_choosing_a_tracker_is_one_word_on_the_command_line():
    for name, target in [
        ("tensorboard", "megobin.utils.tensorboard_logger.TensorBoardLogger"),
        ("mlflow", "megobin.utils.mlflow_logger.MLflowLogger"),
        ("wandb", "megobin.utils.wandb_logger.WandbLogger"),
        ("none", "megobin.utils.no_op_logger.NoOpLogger"),
    ]:
        with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
            cfg = compose(
                config_name="experiment/semibin2_longread", overrides=[f"logger={name}"]
            )
        assert cfg.logger._target_ == target


# ------------------------------------------------------------ MLflow


def test_mlflow_logger_stores_what_it_is_given(mlflow_store, tmp_path, checkpoint):
    mlflow, uri = mlflow_store
    logger = instantiate(
        logger_config("mlflow", tracking_uri=uri, experiment="unit-test", tags={"hypothesis": "H1"})
    )
    assert isinstance(logger, Logger)
    use(logger, checkpoint)
    logger.finish()

    client = mlflow.MlflowClient(tracking_uri=uri)
    run = client.get_run(logger.run_id)
    assert run.info.status == "FINISHED"
    assert client.get_experiment(run.info.experiment_id).name == "unit-test"

    # Parameters are the flattened config, as text.
    assert run.data.params["seed"] == "42"
    assert run.data.params["trainer.epochs"] == "2"
    assert run.data.params["binner.eps"] == "[0.1, 0.2]"
    assert run.data.tags["hypothesis"] == "H1"
    assert {"megobin.git_sha", "megobin.env_hash"} <= set(run.data.tags)

    # Both counters are kept, each with its own steps.
    loss = client.get_metric_history(logger.run_id, "train/loss")
    assert [m.step for m in loss] == [0, 1, 2, 3, 4, 5]
    assert loss[0].value == 1.0
    epoch_loss = client.get_metric_history(logger.run_id, "train/epoch_loss")
    assert [m.step for m in epoch_loss] == [1, 2]

    def files(folder=None):
        return {f.path for f in client.list_artifacts(logger.run_id, folder)}

    assert {"config.yaml", "notes.txt", "bins.json", "checkpoints"} <= files()
    assert files("checkpoints/final") == {"checkpoints/final/model.pt"}
    local = client.download_artifacts(
        logger.run_id, "checkpoints/final/model.pt", str(tmp_path / "download")
    )
    assert Path(local).read_bytes() == b"weights"


def test_mlflow_parameters_beyond_its_limits_are_still_stored(mlflow_store):
    mlflow, uri = mlflow_store
    logger = instantiate(logger_config("mlflow", tracking_uri=uri))
    # More than 100 parameters in one go, and one very long value: both are
    # things MLflow refuses.
    logger.log_config({"long": "x" * 5000, **{f"p{i}": i for i in range(150)}})
    logger.finish()
    params = mlflow.MlflowClient(tracking_uri=uri).get_run(logger.run_id).data.params
    assert len(params) == 151
    assert len(params["long"]) == 500 and params["long"].endswith("...")


def test_the_mlflow_run_is_closed_when_the_logger_finishes(mlflow_store):
    mlflow, uri = mlflow_store
    first = instantiate(logger_config("mlflow", tracking_uri=uri))
    assert mlflow.active_run().info.run_id == first.run_id
    first.finish()
    assert mlflow.active_run() is None
    # So a second run in the same process (a Hydra sweep, a notebook) can start.
    second = instantiate(logger_config("mlflow", tracking_uri=uri))
    assert second.run_id != first.run_id
    second.finish()


def test_pipeline_run_is_tracked_with_mlflow(mlflow_store, dataset, tmp_path):
    mlflow, uri = mlflow_store
    cfg = compose_experiment("semibin2_longread", dataset, "trainer.epochs=2")
    cfg.logger = logger_config("mlflow", tracking_uri=uri, experiment="pipeline-test")
    result = run_pipeline(cfg, run_dir=tmp_path / "run")
    assert result.status["status"] == "OK"

    client = mlflow.MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("pipeline-test")
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.info.status == "FINISHED"
    assert run.data.params["trainer.epochs"] == "2"
    assert run.data.params["dataset.path"] == str(dataset)
    epoch_loss = client.get_metric_history(run.info.run_id, "train/epoch_loss")
    assert [m.step for m in epoch_loss] == [1, 2]


def test_a_failed_pipeline_run_still_closes_its_mlflow_run(mlflow_store, dataset, tmp_path, monkeypatch):
    mlflow, uri = mlflow_store

    def broken(*args, **kwargs):
        raise RuntimeError("training broke")

    monkeypatch.setattr("megobin.trainers.single_phase.SinglePhaseTrainer.fit", broken)
    cfg = compose_experiment("semibin2_longread", dataset)
    cfg.logger = logger_config("mlflow", tracking_uri=uri)
    with pytest.raises(RuntimeError, match="training broke"):
        run_pipeline(cfg, run_dir=tmp_path / "run")
    assert mlflow.active_run() is None


# ------------------------------------------------------------ Weights & Biases


@pytest.fixture
def wandb_offline(tmp_path, monkeypatch):
    """W&B in offline mode, writing below a temporary folder. Returns the folder."""
    pytest.importorskip("wandb")
    for name in ("WANDB_MODE", "WANDB_API_KEY", "WANDB_PROJECT", "WANDB_ENTITY", "WANDB_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WANDB_SILENT", "true")
    return tmp_path / "wandb-home"


def test_wandb_logger_stores_what_it_is_given_offline(wandb_offline, checkpoint):
    logger = instantiate(
        logger_config(
            "wandb", mode="offline", dir=str(wandb_offline), project="unit-test", tags=["t"]
        )
    )
    assert isinstance(logger, Logger)
    run = logger.run
    try:
        use(logger, checkpoint)
        # Read back while the run is open; afterwards W&B no longer answers.
        config = dict(run.config)
        summary = dict(run.summary)
        assert run.offline
    finally:
        logger.finish()

    # Offline mode: everything is in a local run folder, nothing was uploaded.
    (run_dir,) = (wandb_offline / "wandb").glob("offline-run-*")
    assert [p for p in run_dir.glob("*.wandb") if p.stat().st_size > 0]

    assert config["seed"] == 42
    assert config["trainer"]["epochs"] == 2
    assert {"git_sha", "env_hash"} <= set(config["megobin"])

    # The last value of each scalar, and the counter it was logged with.
    assert summary["train/loss"] == pytest.approx(1 / 6)
    assert summary["train/lr"] == 0.001
    assert summary["train/epoch_loss"] == pytest.approx(1 / 6)
    assert summary["trainer_step"] == 2  # the epoch counter was logged last


def test_wandb_keeps_scalars_whose_counter_goes_backwards(wandb_offline):
    """W&B drops rows logged with a lower step than before. MegoBin logs the
    epoch mean (step = epoch) after the batch losses (step = batch count), so
    the step travels as a value instead; see WandbLogger."""
    logger = instantiate(logger_config("wandb", mode="offline", dir=str(wandb_offline)))
    run = logger.run
    try:
        logger.log_scalars({"train/loss": 0.5}, step=100)
        logger.log_scalars({"train/epoch_loss": 0.4}, step=1)  # lower than 100
        assert run.step == 2  # W&B's own counter moved on for both rows
        summary = dict(run.summary)
    finally:
        logger.finish()
    assert summary["train/loss"] == 0.5
    assert summary["train/epoch_loss"] == 0.4
    assert summary["trainer_step"] == 1


def test_pipeline_run_is_tracked_with_wandb_offline(wandb_offline, dataset, tmp_path):
    cfg = compose_experiment("semibin2_longread", dataset, "trainer.epochs=2")
    cfg.logger = logger_config("wandb", mode="offline", dir=str(wandb_offline))
    result = run_pipeline(cfg, run_dir=tmp_path / "run")
    assert result.status["status"] == "OK"
    (run_dir,) = (wandb_offline / "wandb").glob("offline-run-*")
    assert [p for p in run_dir.glob("*.wandb") if p.stat().st_size > 0]
