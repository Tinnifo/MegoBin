# Contracts and stages

A run is a small DAG of stages. Every stage says what it `needs` and what it `provides`, by *port* and by *content label*. The order is resolved backwards from the requested target, and every contract is checked before any compute.

```
features ──► embedder ──► filter ──► binner ──► [refiner]
 (features)    (z)        (z_kept)    (bins)    (bins_refined)
```

| Stage | Class | Needs | Provides |
|---|---|---|---|
| `features` | `megobin.stages.features.PrecomputedFeatures` | `feature_files.data`, `signals.<required_signals>` | `features: {kmer, depth?, split?}` |
| `embedder` | `megobin.stages.embedder.TrainedEmbedder` | `features: <encoder.needs> (+ split if it trains)` | `z: <encoder.provides>` |
| `embedder` (no model) | `megobin.stages.embedder.PassThroughEmbedder` | `features: {kmer}` | `z: {raw_features}` |
| `filter` | `megobin.stages.filter.FilterStage` | `z: <filter.needs>` | `z_kept: {mu}` |
| `binner` | `megobin.stages.binner.BinnerStage` | `<binner.needs>` (`z_kept`, `contigs`, `graph`, ...) | `bins: {one_label_per_contig}` |
| `refiner` | `megobin.stages.refiner.RefinerStage` | `<refiner.needs>` | `bins_refined` |

The refiner is optional: it only enters the run when `pipeline.target` is `bins_refined`. A refiner stage that is configured while the target is `bins` is never resolved and never run. The pipeline configs in `configs/pipeline/` have no refiner stage yet; `tests/test_pipeline_contracts.py` shows how one is added.

## Ports and labels

A *port* is a named piece of data. Its *labels* say what is in it. Checking the labels catches a pairing that type-checks but cannot work, such as a loss that reads a variance from an encoder that sends none.

| Port | Labels | Set by |
|---|---|---|
| `signals` | `kmers`, `abundance`, ... | the dataset config (`signals: [...]`) |
| `feature_files` | `data`, `split` | `data.csv` / `data_split.csv` exist |
| `contigs` | `fasta` | `contigs.fasta` exists |
| `graph` | `assembly_graph` | `assembly_graph.gfa` exists |
| `features` | `kmer`, `depth`, `split` | features stage (from the `data.csv` header and the files) |
| `z` | `mu`, `var`, `raw_features` | embedder |
| `z_kept` | `mu` | filter |
| `bins`, `bins_refined` | `one_label_per_contig` | binner, refiner |

The first four are the *manifest* of the dataset (`megobin/manifest.py`): the ports the prepared data offers. A binner class declares `needs` (ports) and `bindings` (constructor kwarg -> named runtime value), and the binner stage hands those values over.

The check that a dataset has the signals its features ask for (`features.required_signals` ⊆ `dataset.signals`) is one case of this: the features stage *needs* `signals.<required_signals>`, and the dataset offers `signals.<signals>`. If either side is absent, nothing is checked. `_check_signal_compatibility` in `megobin/pipeline.py` runs this one case alone.

## Inner contracts: the embedder

`TrainedEmbedder` hides a training loop (sampler, encoder, loss, trainer). Its `check_inner()` checks:

- every `loss.needs["batch"]` label is offered by the sampler (`provides`, e.g. `views=2`, `label`);
- every `loss.needs["z"]` label can be sent by the encoder (`provides`), for every phase of the trainer (`trainer.phase_losses(default)`);
- the sampler's feature needs (`split`) join the stage's needs when it trains.

### Labelled `z`

`megobin.z.Z(mu, var=None, extra={})` is the embedding with labelled content. The labels of a `Z` are the fields that are set.

- The encoder owns *what it can send*: `Encoder.provides` (`{"mu"}` for `SemiBin2Encoder`, `{"mu", "var"}` for `UncertainGenEncoder`).
- The loss owns *what it needs*: `loss.needs["z"]`. `HingeContrastiveLoss` needs `{"mu"}`; `MahalanobisBCELoss(include_std=...)` needs `{"mu"}` (unit covariance) or `{"mu", "var"}`.
- Hinge behind a variance-sending encoder is fine: the extra field is ignored. Mahalanobis with `include_std=true` behind an encoder that sends no variance is an error at pipeline start:

```
embedder/MahalanobisBCELoss: needs z.['var']; offered z.['mu'] by encoder SemiBin2Encoder
```

During training the encoder computes exactly the fields in `loss.needs["z"]` (`UncertainGenEncoder.z(x, want)`); at inference it returns everything it has (`encode_z`). Heads nobody asked for are not run during training: running them would draw dropout random numbers and update BatchNorm statistics, which changes the numbers.

Two-phase training: each phase declares its loss (`phases[i].loss`), so phase 1 trains the mean with a loss that needs only `mu`, and phase 2 trains the covariance with a loss that needs `var`. The older phase keys `encoder_attrs` and `loss_attrs` are rejected with a message that points to `phases[i].loss`.

### Feature views

The preprocessing that is specific to an encoder lives in `megobin/features/views.py`, and the encoder chooses its view (`Encoder.feature_view()`):

| View | Encoder | Does |
|---|---|---|
| `FullMatrixView` | `SemiBin2Encoder` (single-sample) | passes k-mer + depth on; the encoder reads depth itself |
| `CombinedNormView` | `SemiBin2Encoder(is_combined=True)` | column-sum + L1 normalisation when `norm_abundance` passes; same sums reused for `data_split.csv` |
| `KmerGateView` | `UncertainGenEncoder` | `norm_abundance` gate: drops abundance when too few BAMs |

## Resolution and checking

```python
from megobin.contracts import resolve, check

order = resolve(stages, "bins", manifest.available)   # backward from the target
problems = check(stages, order, manifest.available)   # labels, incl. check_inner()
```

`megobin.pipeline.run_pipeline(cfg)` works in this order: seed, build the stages, bind them to the manifest, validate the interventions ledger, resolve, check, look up the outside programs, run the stages in order, write `bins/` and `status.json`. A contract failure writes `status.json` with `CONTRACT_FAIL`, names every problem, and stops before any stage runs. The command line exits with code 2.

Every message names the component, the port and the missing labels:

```
binner: needs port 'contigs' with labels ['fasta'], but no stage provides it and the input data does not offer it
refiner: needs port 'graph' with labels ['assembly_graph'], but no stage provides it and the input data does not offer it
filter: needs z.['var']; offered z.['mu'] by embedder
```

## Outside programs are looked up before any compute

Some stages start a program that is not Python: the DBSCAN binner calls `hmmsearch` for marker genes. A stage lists such programs in `Stage.programs()`; the binner stage asks its binner class (`programs_for(config)`), so a binner that is handed a ready `contig_to_marker` table lists none. Right after the contract check, `run_pipeline` looks every listed program up on `PATH` (`megobin/utils/external.py`).

If one is missing, nothing is trained: `status.json` records `ERROR` with a message that names the program, what it is needed for and how to install it, and the command line exits with code 3. A program that starts and then fails raises the same `ExternalToolError`, with the program's own last lines.

| Exit code | Meaning |
|---|---|
| 0 | the run finished, `status.json` says `OK` |
| 2 | contract failure, nothing was computed |
| 3 | an outside program is missing or failed |
| 1 | any other error |

## Config layout

```
configs/pipeline/embed_and_bin.yaml      features -> embedder -> filter -> binner (target: bins)
configs/pipeline/bin_raw_features.yaml   features -> pass-through embedder -> binner (no model)
configs/experiment/<name>.yaml           picks /pipeline: <shape>, components from the usual groups,
                                         and sets pipeline.name / pipeline.interventions
```

The component groups (`encoder`, `loss`, `pair_sampler`, `trainer`, `filter`, `binner`, `features`) hold the parts. The pipeline shape wires them into stages by interpolation, so any component can be swapped on the command line (`loss=hinge`, `filter=uncertainty`).

## `status.json`

MegoBin writes it next to `.hydra/` after the contract check and rewrites it at the end:

```json
{
 "pipeline": "semibin2_longread",
 "target": "bins",
 "status": "OK",                       // STARTED | CONTRACT_FAIL | ERROR | OK
 "order": ["features", "embedder", "filter", "binner"],
 "contract": {"status": "OK", "problems": []},
 "config_sha256": "…",                 // composed config, interpolations unresolved
 "seed": 42,
 "interventions": [],                  // [{name, level: L0..L3, note}]
 "dataset": {"name": "…", "path": "…"},
 "summary": {"n_contigs": 40, "n_bins": 0, "n_unbinned": 40, "n_dropped_by_filter": 0}
}
```

`interventions` is the ledger of how far a run bends the reference method; entries need a `name` and a `level` in `L0`..`L3`, and a malformed entry is a contract failure.

## The judge is not a stage

Scoring is a separate entry point so every method's bins are judged identically. The evaluator is CheckM2 by default:

```bash
python -m megobin.evaluate bins_dir=outputs/<run>/bins
python -m megobin.evaluate bins_dir=... evaluator.threads=8
```

It writes `quality.tsv` and `evaluation.json` into its own Hydra output directory.

## Adding a component under contracts

| Component | Declare |
|---|---|
| Encoder | `needs = {"features": {...}}`, `provides = {...}`, `feature_view()`, `encode_z()` |
| Loss | `needs = {"batch": {...}, "z": {...}}` (instance property if it depends on a constructor argument) |
| Pair sampler | `provides` (batch labels), `needs = {"features": {"split"}}`, `bindings = {kwarg: name}` |
| Filter | `needs = {"z": {...}}` |
| Binner | `needs`, `provides`, `embedding = (port, label)`, `bindings` |
| Refiner | `needs`, `provides = {"bins_refined": ...}`, `bindings`, `refine(bins, **inputs)` |
| New stage | subclass `megobin.contracts.Stage`; set `needs` / `provides`; implement `run(data, ctx)` |

## The `hpc/Snakefile`

`hpc/Snakefile` is out of date. It refers to paths that do not exist (`src/pipeline.py`, `src.features.kmer_profiles`), and it was written before the contracts. Anyone who still drives it has to change three more things:

- the method run no longer writes `checkm2/` or scores bins; the `evaluate` rule's job is `python -m megobin.evaluate bins_dir=<bins>`;
- `bins/` is written inside the Hydra run directory (`<run>/bins`), not the current working directory;
- `dataset=<name>` on the command line selects a dataset config as before.
