import logging
from pathlib import Path
from typing import Any

import pandas as pd

from megobin.utils.provenance import env_hash, git_sha, require_package

log = logging.getLogger(__name__)

# Name of the x-axis all scalars are plotted against (see log_scalars).
STEP_KEY = "trainer_step"


class WandbLogger:
    """Weights & Biases-backed experiment tracker (optional: ``logger=wandb``).

    One W&B run per pipeline run, in ``project``. ``mode="offline"`` writes to
    disk only and needs no account; such a run can be uploaded later with
    ``wandb sync``. The default mode uploads, which needs ``wandb login`` once
    (or the variable ``WANDB_API_KEY``).

    How the six ``Logger`` calls map to W&B:

    * ``log_scalars``    -> ``run.log``; see the note on steps below
    * ``log_config``     -> the run's config, plus ``megobin.git_sha`` and
      ``megobin.env_hash``
    * ``log_text``       -> a one-cell table (W&B has no plain text panel)
    * ``log_dataframe``  -> a ``wandb.Table``
    * ``log_checkpoint`` -> a model artifact named ``<run id>-<name>``
    * ``finish``         -> ends the run and flushes what is left

    Steps. W&B has one step counter per run and drops anything logged with a
    lower step than before. MegoBin's trainers use two counters, batches for
    ``train/loss`` and epochs for ``train/epoch_loss``, so the step is not
    handed to W&B as *its* step. It is logged as a value, ``trainer_step``,
    and every chart uses that value as its x-axis. Each chart then shows the
    counter its scalar was logged with.

    The package ``wandb`` is imported here, not at the top of the module, so
    MegoBin works without it as long as this logger is not chosen.
    """

    def __init__(
        self,
        project: str = "megobin",
        entity: str | None = None,
        name: str | None = None,
        group: str | None = None,
        tags: list[str] | None = None,
        mode: str | None = None,
        dir: str | Path | None = None,
    ):
        self._wandb = require_package("wandb", "wandb")
        if dir is not None:
            Path(dir).mkdir(parents=True, exist_ok=True)
        self.run = self._wandb.init(
            project=project,
            entity=entity,
            name=name,
            group=group,
            tags=list(tags) if tags else None,
            mode=mode,
            dir=None if dir is None else str(dir),
        )
        self.run.define_metric(STEP_KEY, hidden=True)
        self.run.define_metric("*", step_metric=STEP_KEY)
        log.info("W&B run %s in project '%s'", self.run.id, project)

    def log_scalars(self, values: dict[str, float], step: int) -> None:
        self.run.log({**{k: float(v) for k, v in values.items()}, STEP_KEY: int(step)})

    def log_config(self, config: dict[str, Any]) -> None:
        self.run.config.update(
            {**config, "megobin": {"git_sha": git_sha(), "env_hash": env_hash()}},
            allow_val_change=True,
        )

    def log_text(self, key: str, text: str) -> None:
        self.run.log({key: self._wandb.Table(columns=["text"], data=[[text]])})

    def log_dataframe(self, key: str, df: pd.DataFrame) -> None:
        self.run.log({key: self._wandb.Table(dataframe=df)})

    def log_checkpoint(self, path: Path, name: str = "checkpoint") -> None:
        artifact = self._wandb.Artifact(name=f"{self.run.id}-{name}", type="model")
        artifact.add_file(str(path))
        self.run.log_artifact(artifact)
        log.info("checkpoint '%s' → W&B artifact %s", name, artifact.name)

    def finish(self) -> None:
        self.run.finish()
