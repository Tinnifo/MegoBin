# Checkpoints

A run leaves three artifacts that matter for reproducing it: `encoder.pt`, `.hydra/config.yaml` and `run_meta.json`. Datasets and run folders are not committed to Git (`.gitignore` excludes `data/` and `outputs/`).

## What's saved

```
outputs/2026-04-23/14-35-02/
├── .hydra/
│   ├── config.yaml          the config that ran
│   ├── hydra.yaml
│   └── overrides.yaml       CLI overrides
├── pipeline.log
├── status.json              stage order, contract result, config hash, interventions
├── encoder.pt               trained weights
├── bins/                    output FASTAs
└── tb/
    ├── events.out.tfevents.*
    ├── run_meta.json        provenance
    └── checkpoints/final.pt        (logger's copy)
```

`encoder.pt` at the run root is the one to rely on. The copy in `tb/checkpoints/` travels with the event file.

## Trainer config

```yaml
# single_phase
checkpoint_path: ${hydra:runtime.output_dir}/encoder.pt
checkpoint_every: null     # or int (epoch stride)

# two_phase
checkpoint_path: ${hydra:runtime.output_dir}/encoder.pt
checkpoint_per_phase: false  # true: also encoder_phase1.pt after phase 1 (every phase but the last)
```

Set `checkpoint_path: null` to turn saving off. Both trainers use `save_checkpoint(encoder, path)`, which saves only the `state_dict`.

## Resume / "train once, bin many"

```bash
python megobin/pipeline.py \
  --config-name experiment/uncertain_gen_dbscan \
  resume_from=outputs/2026-04-23/14-35-02/encoder.pt \
  binner=dbscan_ensemble_semibin
```

`resume_from` skips training and loads the weights into the encoder that the config of the new run builds. If `encoder.input_dim` or `embedding_dim` changes between save and load, loading fails with a shape-mismatch error, so use the same pinned config for both runs. The notebook [Swap a large part: the binner](../04-tutorials/notebooks.md) does exactly this: it trains once and bins twice.

## `run_meta.json`

Written by `TensorBoardLogger.log_config`:

```json
{
  "name": "2026-04-23_14-35-02",
  "logdir": "outputs/.../tb",
  "checkpoints": [{"name": "final", "path": "...", "source": "..."}],
  "config": { ... },
  "git_sha": "a1b2c3...",
  "env_hash": "sha256 of pixi.lock"
}
```

- `git_sha`: `git rev-parse HEAD` at run time. It misleads when there are uncommitted changes, so commit before long runs. `unknown` outside a git checkout.
- `env_hash`: sha256 of `pixi.lock`, the file that pins every package of the environment. A different hash means the environments may differ. `missing` when the file is absent.
- `checkpoints`: a list, with more than one entry for `checkpoint_per_phase: true`.

## What to keep

| Artifact | Where |
|----------|-------|
| Configs, hypothesis notes | Commit to Git |
| Exploratory `outputs/<date>/<time>/` | Leave local |
| Datasets, checkpoints behind published results | Keep outside Git, with a note of where (path or archive DOI) |

## Reproducing a run

Check out the commit of the run and build its environment:

```bash
git checkout $(jq -r '.git_sha' run_meta.json)
pixi install
```

Put the dataset that the run used back under `data/<your_dataset>`, then start the run again:

```bash
pixi run python megobin/pipeline.py --config-name experiment/uncertain_gen_dbscan seed=1
```

On a GPU two runs rarely give bit-for-bit identical results, so expect small differences in the scores.
