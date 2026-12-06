# Choosing an experiment tracker

A tracker records what a run did: its config, the loss over time, the checkpoint. MegoBin has three, and you pick one, or none, with one word on the command line.

| `logger=` | Where the record goes | Account needed | Installed with | Look at it with |
|---|---|---|---|---|
| `tensorboard` (default) | event files in the run folder, `<run>/tb/` | no | the default environment | `tensorboard --logdir outputs/` |
| `mlflow` | an MLflow store: by default a file `mlflow.db` and a folder `mlruns/` where you start MegoBin; or a tracking server | no for local storage | the `tracking` environment | `mlflow ui` |
| `wandb` | your project on [wandb.ai](https://wandb.ai); or disk only, in offline mode | yes for uploading, no for offline mode | the `tracking` environment | the run's page on wandb.ai |
| `none` | nowhere | no | the default environment | |

TensorBoard is the default, so there is nothing to add:

```bash
pixi run python megobin/pipeline.py --config-name experiment/semibin2_longread dataset.path=data/mydata
```

MLflow and Weights & Biases take the `tracking` environment and one more word:

```bash
pixi run -e tracking python megobin/pipeline.py --config-name experiment/semibin2_longread dataset.path=data/mydata logger=mlflow
pixi run -e tracking python megobin/pipeline.py --config-name experiment/semibin2_longread dataset.path=data/mydata logger=wandb
```

No tracker:

```bash
pixi run python megobin/pipeline.py --config-name experiment/semibin2_longread dataset.path=data/mydata logger=none
```

Use TensorBoard if you work alone on one machine and want nothing to set up. Use MLflow for a table of runs that you can sort and filter, kept on your own disk or server. Use Weights & Biases to have the runs online, where you can share them with a link. The run itself is the same with every tracker: `status.json`, the bins and the checkpoint are always written to the run folder.

## Installing MLflow and Weights & Biases

They are optional, so the default environment stays small. With pixi they are in the `tracking` environment, which is the default environment plus these two packages, with the same versions of everything else:

```bash
pixi run -e tracking python megobin/pipeline.py ... logger=mlflow
```

Without pixi: `pip install -e ".[mlflow]"` or `pip install -e ".[wandb]"`.

If you choose `logger=mlflow` where MLflow is not installed, the run stops at once and says which package is missing and how to install it.

## TensorBoard

See [tensorboard.md](tensorboard.md).

## MLflow

```bash
pixi run -e tracking python megobin/pipeline.py --config-name experiment/semibin2_longread \
    dataset.path=data/mydata logger=mlflow logger.experiment=my-question logger.run_name=baseline
pixi run -e tracking mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The second command starts the MLflow UI. Open <http://127.0.0.1:5000> in a browser to see it.

| Setting | Default | Meaning |
|---|---|---|
| `logger.tracking_uri` | `sqlite:///mlflow.db`, or the variable `MLFLOW_TRACKING_URI` if it is set | where runs are stored: a local file, or the address of a tracking server such as `http://my-server:5000` |
| `logger.experiment` | `megobin` | the group the run is listed under in the MLflow UI |
| `logger.run_name` | `null` | MLflow invents a name |
| `logger.tags` | `null` | labels for the run, for example `'logger.tags={hypothesis: H1}'` |

With the default store, the list of runs is in the file `mlflow.db` and the files of each run (config, checkpoints) are in the folder `mlruns/`, both in the folder you start MegoBin from. Start the UI from that same folder. Both are in `.gitignore`.

What a run looks like in MLflow: the config as flattened *parameters* (`trainer.epochs`, `binner.minfasta`, ...) so runs can be compared in a table, the full config as the file `config.yaml`, the losses as *metrics*, checkpoints as files under `checkpoints/`, and two *tags*, `megobin.git_sha` and `megobin.env_hash`, that say which code and which environment produced the run.

## Weights & Biases

Log in once. The command asks for the key from wandb.ai/authorize:

```bash
pixi run -e tracking wandb login
```

Then start a run:

```bash
pixi run -e tracking python megobin/pipeline.py --config-name experiment/semibin2_longread \
    dataset.path=data/mydata logger=wandb logger.project=my-question logger.name=baseline
```

| Setting | Default | Meaning |
|---|---|---|
| `logger.project` | `megobin` | the project on wandb.ai |
| `logger.entity` | `null` | your user or team; `null` means your default |
| `logger.name` | `null` | W&B invents a name |
| `logger.group`, `logger.tags` | `null` | to group and label runs in the UI |
| `logger.mode` | `null` | `null` uploads; `offline` writes to disk only |
| `logger.dir` | the run folder | W&B keeps its local files in `<run>/wandb/` |

Uploading sends the run's config, including file paths such as `dataset.path`, and its losses to wandb.ai. To try it without an account, or on a cluster node without internet, use offline mode and upload later if you want to:

```bash
pixi run -e tracking python megobin/pipeline.py ... logger=wandb logger.mode=offline
pixi run -e tracking wandb sync outputs/<date>/<time>/wandb/offline-run-*
```

W&B has a single step counter per run, and MegoBin's trainers count in two ways: batches for `train/loss`, epochs for `train/epoch_loss`. So MegoBin stores the step as a value called `trainer_step`, and the charts use it as their x-axis. The loss per batch is then drawn against the batch count and the mean loss per epoch against the epoch number.

## What each tracker receives

All trackers get the same six calls from the pipeline and the trainer (the `Logger` Protocol, `megobin/utils/logger.py`):

| Call | TensorBoard | MLflow | Weights & Biases |
|---|---|---|---|
| `log_config` | text, and the HParams tab | parameters, `config.yaml`, tags | the run's config |
| `log_scalars` | scalars | metrics | charts |
| `log_text` | text | a `.txt` file | a one-cell table |
| `log_dataframe` | a markdown table | a table file | a table |
| `log_checkpoint` | a copy in `<run>/tb/checkpoints/` | a file under `checkpoints/` | a model artifact |
| `finish` | closes the event file | ends the run | ends the run |

## Another tracker

Write a class with those six methods, add `configs/logger/<name>.yaml` with its `_target_`, and add a test to `tests/test_loggers.py` that makes the six calls and reads the result back. `megobin/utils/no_op_logger.py` is the shortest example, `megobin/utils/mlflow_logger.py` a complete one. Import the tracker's package inside `__init__` (see `require_package` in `megobin/utils/provenance.py`), so MegoBin keeps working where that package is not installed.
