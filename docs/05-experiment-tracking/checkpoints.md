# Checkpoints

Three artifacts per run: `encoder.pt`, `.hydra/config.yaml`, `run_meta.json`. Datasets and run folders are not committed to Git (`.gitignore` excludes `data/` and `outputs/`).

## What's saved

```
outputs/2026-04-23/14-35-02/
├── .hydra/
│   ├── config.yaml          resolved config
│   ├── hydra.yaml
│   └── overrides.yaml       CLI overrides
├── pipeline.log
├── status.json              stage order, contract result, config hash, interventions
├── encoder.pt               trained weights
├── bins/                    output FASTAs
└── tb/
    ├── events.out.tfevents.*
    ├── run_meta.json        provenance
    └── checkpoints/checkpoint.pt   (logger's copy)
```

`encoder.pt` at run root is authoritative; the `tb/checkpoints/` copy travels with the event file.

## Trainer config

```yaml
# single_phase
checkpoint_path: ${hydra:runtime.output_dir}/encoder.pt
checkpoint_every: null     # or int (epoch stride)

# two_phase
checkpoint_path: ${hydra:runtime.output_dir}/encoder.pt
checkpoint_per_phase: false  # true → encoder_phase_1.pt, encoder_phase_2.pt, ...
```

Set `checkpoint_path: null` to disable. Both trainers use `save_checkpoint(encoder, path)` — saves only the `state_dict`.

## Resume / "train once, bin many"

```bash
python megobin/pipeline.py \
  --config-name experiment/uncertain_gen_dbscan \
  resume_from=outputs/2026-04-23/14-35-02/encoder.pt \
  binner=dbscan_ensemble
```

`resume_from` skips training and loads weights into the encoder built from the **current** config. Changing `encoder.input_dim` or `embedding_dim` between save and load = shape-mismatch error. Use a pinned config for both runs.

## `run_meta.json`

Written by `TensorBoardLogger.log_config`:

```json
{
  "name": "2026-04-23_14-35-02",
  "logdir": "outputs/.../tb",
  "checkpoints": [{"name": "checkpoint", "path": "...", "source": "..."}],
  "config": { ... },
  "git_sha": "a1b2c3...",
  "env_hash": "sha256 of pixi.lock"
}
```

- `git_sha` — `git rev-parse HEAD` at run time. Misleading if uncommitted changes; commit before long runs. `unknown` outside a git checkout.
- `env_hash` — sha256 of `pixi.lock`, the file that pins every package of the environment. Different hash → environments may not reproduce. `missing` when the file is absent.
- `checkpoints` — list (multi-entry for `checkpoint_per_phase: true`).

## What to keep

| Artifact | Where |
|----------|-------|
| Configs, hypothesis notes | Commit to Git |
| Exploratory `outputs/<date>/<time>/` | Leave local |
| Datasets, checkpoints behind published results | Keep outside Git, with a note of where (path or archive DOI) |

## Reproducing a run

```bash
git checkout $(jq -r '.git_sha' run_meta.json)
pixi install
# put the dataset the run used back under data/<your_dataset>
pixi run python megobin/pipeline.py --config-name experiment/uncertain_gen_dbscan seed=1
```

Bit-for-bit identical is rare on GPUs. Eval metrics should land within tolerance.
