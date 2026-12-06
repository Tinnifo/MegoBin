# How to run experiments from CLI

A [Hydra](https://hydra.cc/docs/intro/) command-line cheat sheet for MegoBin's slots, grouped by what you are trying to do.

The commands are written for a clone of the repository. With pixi, put `pixi run` in front of each one, or open `pixi shell` first. A command without `--config-name` uses `experiment/uncertain_gen_dbscan`.

## The mental model

Every CLI argument is one of four things:

1. A group override: `binner=dbscan_ensemble_semibin` means "for the `binner` slot, load `configs/binner/dbscan_ensemble_semibin.yaml`". See [config groups](https://hydra.cc/docs/tutorials/basic/your_first_app/config_groups/).
2. A value override: `encoder.hidden_dim=256` sets one field. Use dots to walk into nested keys. See [override grammar](https://hydra.cc/docs/advanced/override_grammar/basic/).
3. A new key: `+binner.minfasta=200000`. The leading `+` means "this key is not in the config yet, create it". `configs/binner/dbscan_ensemble.yaml` has no `minfasta` line, so the plain form fails with `Could not override 'binner.minfasta'`. A key you add is passed to the component's class as an argument, so it must be one the class accepts.
4. Add or replace: `++binner.minfasta=200000` works whether the key is already there or not.

When an override fails, first check which of the four you need.

## Single runs

Run the default experiment as it is:

```bash
python megobin/pipeline.py --config-name experiment/uncertain_gen_dbscan
```

The same, with one slot swapped:

```bash
python megobin/pipeline.py --config-name experiment/uncertain_gen_dbscan \
  filter=uncertainty
```

Several slots swapped at once:

```bash
python megobin/pipeline.py --config-name experiment/uncertain_gen_dbscan \
  filter=uncertainty binner=dbscan_ensemble_semibin
```

Other hyperparameters for the selected encoder and optimizer:

```bash
python megobin/pipeline.py --config-name experiment/semibin2_longread \
  encoder.hidden_dim=256 encoder.dropout=0.1 trainer.optimizer.lr=3e-4
```

A slot swap together with a value override:

```bash
python megobin/pipeline.py --config-name experiment/uncertain_gen_dbscan \
  filter=uncertainty filter.ratio=0.2
```

The learning rate belongs to the optimizer, and the optimizer sits inside the trainer. With the single-phase trainer the key is `trainer.optimizer.lr`. With the two-phase trainer each phase has its own optimizer, for example `trainer.phases.0.optimizer.lr` for the first phase. To swap the optimizer of the single-phase trainer, write `optimizer@trainer.optimizer=adamw`.

## Lists, dicts, and special values

A list:

```bash
python megobin/pipeline.py 'binner.eps_values=[0.1,0.3,0.5]'
```

A list of dicts, here one entry in the interventions ledger:

```bash
python megobin/pipeline.py 'pipeline.interventions=[{name: eps_grid, level: L1}]'
```

`null` (Python's `None`), here the single-phase trainer without a scheduler:

```bash
python megobin/pipeline.py --config-name experiment/semibin2_longread \
  trainer.scheduler=null
```

A string with spaces:

```bash
python megobin/pipeline.py "logger.name='hinge baseline, seed 1'"
```

A slot removed entirely:

```bash
python megobin/pipeline.py '~filter'
```

`~key` is the *delete* prefix. It is useful when an experiment config sets a filter but you want to run without one. Without a filter config MegoBin keeps every contig, the same as `filter=no_op`.

## Multirun: sweeps via `-m` / `--multirun`

Comma-separated values are combined in every possible way (a Cartesian product). See [multi-run](https://hydra.cc/docs/tutorials/basic/running_your_app/multi-run/).

A sweep over one value, 3 seeds:

```bash
python megobin/pipeline.py -m --config-name experiment/uncertain_gen_dbscan \
  seed=1,2,3
```

An ablation over two slots, 2 losses × 2 binners = 4 runs:

```bash
python megobin/pipeline.py -m --config-name experiment/semibin2_longread \
  loss=hinge,mahalanobis_bce binner=dbscan_ensemble,dbscan_ensemble_semibin
```

A slot swap mixed with a hyperparameter sweep, 2 binners × 3 margins = 6 runs:

```bash
python megobin/pipeline.py -m --config-name experiment/semibin2_longread \
  binner=dbscan_ensemble,dbscan_ensemble_semibin loss.margin=0.5,1.0,2.0
```

Sweep the loss on an experiment with the single-phase trainer, such as `semibin2_longread`. In `uncertain_gen_dbscan` each training phase names its own loss (`configs/trainer/two_phase.yaml`), so `loss=...` changes nothing there.

Hydra has built-in [sweep helpers](https://hydra.cc/docs/advanced/override_grammar/extended/) for the common shapes.

`range(start, stop[, step])` stops before `stop`, so this is 10, 20, 30:

```bash
python megobin/pipeline.py -m --config-name experiment/semibin2_longread \
  'trainer.epochs=range(10, 40, 10)'
```

`choice` is the same as a comma list, written out:

```bash
python megobin/pipeline.py -m 'encoder.hidden_dim=choice(128, 256, 512)'
```

`glob` matches the config files of a group by a pattern. The first command takes all binners whose name starts with `dbscan`, the second takes every loss:

```bash
python megobin/pipeline.py -m 'binner=glob(dbscan*)'
python megobin/pipeline.py -m --config-name experiment/semibin2_longread \
  'loss=glob(*)'
```

For hyperparameter optimization beyond a grid, install a sweeper plugin: [`hydra-optuna-sweeper`](https://hydra.cc/docs/plugins/optuna_sweeper/) for Bayesian optimization, [`hydra-ax-sweeper`](https://hydra.cc/docs/plugins/ax_sweeper/) for Ax. You add `hydra/sweeper=optuna` to the CLI and Hydra calls Optuna for you. A sweeper optimizes the value that the run returns. MegoBin's `main` returns nothing, because scoring is a separate command, so a sweeper needs a small wrapper that runs the pipeline and returns a score. It is worth the setup once the learning rate and the layer sizes start to matter.

## Common research patterns

### Baseline against a proposed method, n seeds each

This run answers whether your method is better than the baseline.

```bash
python megobin/pipeline.py -m --config-name experiment/semibin2_longread \
  loss=hinge,mahalanobis_bce seed=1,2,3,4,5
```

That's 10 runs. After they finish, point TensorBoard at `multirun/` to see the ten training curves side by side. The curves do not say which method bins better. For that, score each run's `bins/` with `python -m megobin.evaluate bins_dir=<run>/bins`.

### Ablation table

Drop one component at a time. The easiest way is an "off" variant in the config group, such as `configs/filter/no_op.yaml`, then:

```bash
python megobin/pipeline.py -m --config-name experiment/uncertain_gen_dbscan \
  filter=uncertainty,no_op binner=dbscan_ensemble,dbscan_ensemble_semibin
```

### Hyperparameter scan around a setting that works

This one is 3 × 2 × 3 = 18 runs.

```bash
python megobin/pipeline.py -m --config-name experiment/semibin2_longread \
  'trainer.optimizer.lr=choice(1e-4, 3e-4, 1e-3)' \
  'encoder.hidden_dim=choice(256, 512)' \
  seed=1,2,3
```

### One-off "what if I do X" probes

Leave the experiment file alone: override on the CLI, let Hydra write the composed config into the run folder (`.hydra/config.yaml`), and look it up later if it worked.

## Naming runs and controlling output dirs

By default Hydra writes to `outputs/<date>/<time>/`. For sweeps, it switches to `multirun/<date>/<time>/<job_num>/`. You override either pattern with the [`hydra.*` namespace](https://hydra.cc/docs/configure_hydra/workdir/).

An output folder of your choice for a single run:

```bash
python megobin/pipeline.py \
  hydra.run.dir=outputs/h1_baseline_seed1
```

A root folder of your choice for a multirun, with one subfolder per job:

```bash
python megobin/pipeline.py -m --config-name experiment/semibin2_longread \
  hydra.sweep.dir=outputs/h1_ablation \
  'hydra.sweep.subdir=${hydra:runtime.choices.loss}_seed${seed}' \
  loss=hinge,mahalanobis_bce seed=1,2,3
```

`${hydra:runtime.choices.loss}` is the name of the option chosen for the `loss` group, here `hinge` or `mahalanobis_bce`. A plain `${loss}` would paste the whole loss config into the folder name.

The second pattern is the recommended run-naming convention (`{hypothesis-id}-{seed}-{config-name}`). Pin it once in each experiment config:

```yaml
# configs/experiment/h1_uncertainty.yaml
hydra:
  sweep:
    dir: outputs/${hypothesis_id}
    subdir: ${hypothesis_id}-seed${seed}-${hydra:runtime.choices.loss}
hypothesis_id: H1
seed: 1
```

Then `-m seed=1,2,3 loss=hinge,mahalanobis_bce` gives you named directories such as `outputs/H1/H1-seed1-hinge` without typing `hydra.sweep.subdir` every time.

## Inspecting and debugging configs

Two flags are worth memorizing: `--cfg job` and `--cfg hydra`. See [Hydra command-line flags](https://hydra.cc/docs/advanced/hydra-command-line-flags/).

Print the composed config without running anything:

```bash
python megobin/pipeline.py --config-name experiment/uncertain_gen_dbscan --cfg job
```

Print the config together with Hydra's own settings:

```bash
python megobin/pipeline.py --config-name experiment/uncertain_gen_dbscan --cfg hydra
```

List all config groups and their options:

```bash
python megobin/pipeline.py --help
```

Check one combination of a planned sweep, with the interpolations filled in:

```bash
python megobin/pipeline.py --config-name experiment/semibin2_longread \
  loss=mahalanobis_bce seed=1 --cfg job --resolve
```

`--cfg` does not combine with `-m`, so check a sweep one combination at a time. Paths inside the run folder print as `None` here, because no run folder exists yet. When a sweep starts the wrong runs, `--cfg job --resolve` is the quickest way to see why.

## Launching on the cluster

Hydra has [launcher plugins](https://hydra.cc/docs/plugins/submitit_launcher/). The one you want for AAU AI Lab is the Submitit launcher, which knows SLURM. The first command adds the plugin to `pixi.toml` and `pixi.lock`:

```bash
pixi add --pypi hydra-submitit-launcher
```

Then one command starts the sweep:

```bash
python megobin/pipeline.py -m --config-name experiment/semibin2_longread \
  hydra/launcher=submitit_slurm \
  hydra.launcher.partition=gpu \
  hydra.launcher.timeout_min=720 \
  hydra.launcher.gpus_per_node=1 \
  loss=hinge,mahalanobis_bce seed=1,2,3,4,5
```

That submits 10 individual SLURM jobs from one command. Each gets its own GPU and its own output dir. Pin the launcher settings into a YAML at `configs/hydra/launcher/aau_gpu.yaml` so you just write `hydra/launcher=aau_gpu` in CLI / experiment files. MegoBin's own checks do not cover cluster launches.

## Gotchas

The shell changes some characters before Hydra sees them. Put single quotes around anything with `()`, `[]`, `{}`, `*`, `$`, `~` or spaces. If a sweep value looks like an expression, quote the whole `'key=expr(...)'` argument.

`+key=value` vs. `key=value`. If the key doesn't exist in your config yet, plain `key=value` errors out. Use `+`. If it does exist and you want to be defensive in scripts, use `++`.

MegoBin does not change the working directory. Hydra can move into the run folder when a run starts, and MegoBin leaves that off (`hydra.job.chdir`). A relative path such as `dataset.path=data/mydata` is therefore read from the folder where you start the command. The configs take paths inside the run folder from `${hydra:runtime.output_dir}`.

A multirun does not run in parallel by itself. Without a launcher the runs go one after the other (the basic launcher), and the sweep stops at the first run that fails. To run four at a time on one machine, install the [joblib launcher](https://hydra.cc/docs/plugins/joblib_launcher/) plugin and add `hydra/launcher=joblib hydra.launcher.n_jobs=4`.

## Further reading

- [Hydra intro](https://hydra.cc/docs/intro/)
- [Override grammar reference](https://hydra.cc/docs/advanced/override_grammar/basic/)
- [Extended override grammar (range, choice, glob)](https://hydra.cc/docs/advanced/override_grammar/extended/)
- [Multi-run sweeps](https://hydra.cc/docs/tutorials/basic/running_your_app/multi-run/)
- [Configuring `hydra.run.dir` / `hydra.sweep.dir`](https://hydra.cc/docs/configure_hydra/workdir/)
- [Object instantiation (`_target_`)](https://hydra.cc/docs/advanced/instantiate_objects/overview/)
- [Submitit / SLURM launcher](https://hydra.cc/docs/plugins/submitit_launcher/)
- [Optuna sweeper plugin](https://hydra.cc/docs/plugins/optuna_sweeper/)
