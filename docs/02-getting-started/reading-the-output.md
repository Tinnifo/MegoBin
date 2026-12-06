# Reading the output

Every run writes to `outputs/<date>/<time>/`, Hydra's [default output directory](https://hydra.cc/docs/tutorials/basic/running_your_app/working_directory/). Override it with `hydra.run.dir=...`.

## Layout

```
outputs/2026-04-23/14-27-51/
├── .hydra/
│   ├── config.yaml         the config that ran
│   ├── hydra.yaml          Hydra's own config
│   └── overrides.yaml      the overrides from the command line
├── status.json             resolved stage order, contract result, config hash, interventions ledger
├── pipeline.log            the log messages of the run
├── encoder.pt              the trained encoder
├── bins/                   bin_XXXX.fasta files
├── markers/                hmmsearch output cache (markers.hmmout + .json sidecar)
└── tb/                     TensorBoard events (with the default logger)
```

With `logger=mlflow` or `logger=wandb` there is no `tb/`; see [choosing a tracker](../05-experiment-tracking/choosing-a-tracker.md) for where those keep a run.

## `.hydra/config.yaml`

The exact config that ran, and the most useful file in the directory. Hydra writes it (see [output directory layout](https://hydra.cc/docs/tutorials/basic/running_your_app/working_directory/#hydraworking-directory)).

Run an old experiment again:

```bash
python megobin/pipeline.py --config-dir outputs/2026-04-23/14-27-51/.hydra --config-name config
```

`--config-dir` adds the stored folder to the places where Hydra looks for configs, and `--config-name config` picks the stored file. The new run writes to an output directory of its own.

## `status.json`

The record of the run: `status` (`OK`, `CONTRACT_FAIL`, `ERROR`), the resolved stage `order`, the `contract` result with every problem, `config_sha256` (composed config, interpolations unresolved, so equal configs hash equal), `seed`, the `interventions` ledger (levels L0 to L3) and a small `summary` (contigs, bins, contigs without a bin, contigs dropped by the filter). A run that fails its contract check writes this file and stops before any compute. The same holds when an outside program such as `hmmsearch` is missing: `status` is `ERROR`, `error` names the program, and nothing was trained.

## `pipeline.log`

The log messages of the run, in the same form as on the terminal. Three searches that are often useful: the warnings and errors, the loss of every epoch, and the line of the contract check.

```bash
grep -E "WARNING|ERROR" pipeline.log
grep -E "epoch [0-9]+/[0-9]+" pipeline.log
grep "Contract OK" pipeline.log
```

## `encoder.pt`

The trained encoder, as a PyTorch state dict. Use it again without training:

```bash
python megobin/pipeline.py \
  --config-name experiment/uncertain_gen_dbscan \
  resume_from=outputs/2026-04-23/14-27-51/encoder.pt
```

The trainer saves it when training ends. `trainer.checkpoint_path=null` switches saving off. For snapshots during training, set `trainer.checkpoint_every=N` (single-phase trainer) or `trainer.checkpoint_per_phase=true` (two-phase trainer). See [checkpoints](../05-experiment-tracking/checkpoints.md).

## `bins/`

One FASTA file per bin, with zero-padded numbers (`bin_0000.fasta`). Score the bins with `python -m megobin.evaluate bins_dir=<run>/bins`.

## `markers/`

The cache of the marker-aware DBSCAN binner. `markers.hmmout` is the domain table that hmmsearch writes. `markers.hmmout.json` is a fingerprint of what the table was computed from: the path, size and modification time of the FASTA file, the minimum contig length and the ORF finder. A run that writes into the same directory again (the same `hydra.run.dir`) reuses the table when the fingerprint matches, and skips the ORF search and hmmsearch.

Delete `markers/` to force a new computation. The folder is absent when the binner gets its marker genes as a table (`contig_to_marker`), as in the test run.

## `tb/`

The TensorBoard event file of the run. Point TensorBoard at `outputs/` to see several runs in one chart:

```bash
tensorboard --logdir outputs/
```

| Logged                     | Where                        | When                      |
|----------------------------|------------------------------|---------------------------|
| Resolved config            | Text (`config`)              | Start                     |
| Per-step loss              | Scalars (`train/loss`)       | Every `log_every` steps   |
| Per-epoch loss             | Scalars (`train/epoch_loss`) | Each epoch                |
| Learning rate              | Scalars (`train/lr`)         | Every `log_every` steps   |
| Phase-scoped variants      | Scalars (`phase{n}/...`)     | Two-phase trainer only    |
