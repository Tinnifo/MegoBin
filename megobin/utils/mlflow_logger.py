import logging
from pathlib import Path
from typing import Any

import pandas as pd

from megobin.utils.provenance import env_hash, flatten, git_sha, require_package

log = logging.getLogger(__name__)

_MAX_PARAM_CHARS = 500  # MLflow rejects longer parameter values
_PARAMS_PER_CALL = 100  # and more than 100 parameters in one request


class MLflowLogger:
    """MLflow-backed experiment tracker (optional: ``logger=mlflow``).

    One MLflow run per pipeline run, inside the experiment ``experiment``.
    Where runs are stored is MLflow's ``tracking_uri``: a local SQLite file by
    default, or the address of a tracking server.

    How the six ``Logger`` calls map to MLflow:

    * ``log_scalars``    -> metrics, with the trainer's step
    * ``log_config``     -> flattened parameters (for the comparison table), the
      full config as ``config.yaml``, and tags for the git commit and the
      environment (``megobin.git_sha``, ``megobin.env_hash``)
    * ``log_text``       -> a text artifact ``<key>.txt``
    * ``log_dataframe``  -> a table artifact ``<key>.json``
    * ``log_checkpoint`` -> the file, under ``checkpoints/<name>/``
    * ``finish``         -> ends the run

    The package ``mlflow`` is imported here, not at the top of the module, so
    MegoBin works without it as long as this logger is not chosen.
    """

    def __init__(
        self,
        tracking_uri: str | None = None,
        experiment: str = "megobin",
        run_name: str | None = None,
        tags: dict[str, Any] | None = None,
    ):
        self._mlflow = require_package("mlflow", "mlflow")
        if tracking_uri is not None:
            self._mlflow.set_tracking_uri(str(tracking_uri))
        self._mlflow.set_experiment(experiment)
        run = self._mlflow.start_run(
            run_name=run_name, tags={str(k): str(v) for k, v in (tags or {}).items()}
        )
        self.run_id: str = run.info.run_id
        log.info(
            "MLflow run %s in experiment '%s' at %s",
            self.run_id,
            experiment,
            self._mlflow.get_tracking_uri(),
        )

    def log_scalars(self, values: dict[str, float], step: int) -> None:
        self._mlflow.log_metrics({k: float(v) for k, v in values.items()}, step=int(step))

    def log_config(self, config: dict[str, Any]) -> None:
        params = {
            k: (v if len(str(v)) <= _MAX_PARAM_CHARS else str(v)[: _MAX_PARAM_CHARS - 3] + "...")
            for k, v in flatten(config).items()
        }
        items = list(params.items())
        for start in range(0, len(items), _PARAMS_PER_CALL):
            self._mlflow.log_params(dict(items[start : start + _PARAMS_PER_CALL]))
        self._mlflow.log_dict(config, "config.yaml")
        self._mlflow.set_tags({"megobin.git_sha": git_sha(), "megobin.env_hash": env_hash()})

    def log_text(self, key: str, text: str) -> None:
        self._mlflow.log_text(text, f"{key}.txt")

    def log_dataframe(self, key: str, df: pd.DataFrame) -> None:
        self._mlflow.log_table(df, f"{key}.json")

    def log_checkpoint(self, path: Path, name: str = "checkpoint") -> None:
        self._mlflow.log_artifact(str(path), artifact_path=f"checkpoints/{name}")
        log.info("checkpoint '%s' → MLflow run %s", name, self.run_id)

    def finish(self) -> None:
        self._mlflow.end_run()
