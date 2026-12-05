# Design philosophy

MegoBin is built on five rules.

## 1. Slots before code

Every swappable piece is a Python `Protocol` (`@runtime_checkable`). There is no base class to inherit from, no registry and no decorator.

- `Encoder`: `megobin/encoders/base.py`
- `Binner`, `Evaluator`, `ContrastiveLoss`, `PairSampler`, `Trainer`, `Logger`: same pattern.

Adding an encoder takes about 100 lines of Python and about 5 lines of YAML, plus the encoder's contract (`needs`, `provides`).

## 2. Features are shared

Feature computation lives in [megobin/features/](../../megobin/features/) and runs once per dataset. Encoders read shared `data.csv` (whole-contig kmer + abundance) and `data_split.csv` (half-contig kmer for pair sampling).

Why: every encoder sees the same input, which removes a confound and makes ablations cheap. The features stage *needs* `signals.<features.required_signals>` and the dataset *offers* `signals.<dataset.signals>`; the contract check aborts before any compute if one is missing.

## 3. Hydra for composition

Experiment configs declare their slots via [`defaults:`](https://hydra.cc/docs/advanced/defaults_list/):

```yaml
defaults:
  - /dataset: example
  - /pipeline: embed_and_bin
  - /features: canonical_kmer_abundance
  - /encoder: uncertain_gen
  - /loss: mahalanobis_bce
  - /pair_sampler: uncertain_gen
  - /trainer: two_phase
  - /filter: no_op
  - /binner: dbscan_ensemble
  - /logger: tensorboard
  - _self_
```

`_self_` comes last in the `defaults:` list. The shared slot configs, such as the encoder or the trainer, are loaded first, and the values written in the experiment config are applied after them. A per-experiment `encoder:` or `trainer:` block therefore overrides the slot defaults.

All experiment configs are in `configs/experiment/*.yaml`. An experiment takes its building blocks through `defaults:` and redefines only the settings that change.

Optimizers and schedulers are declared with `_partial_: true`. The config then gives the trainer a factory, and the trainer builds a fresh optimizer or scheduler for each training phase. See the [Hydra object instantiation docs](https://hydra.cc/docs/advanced/instantiate_objects/overview/).

## 4. Contracts, checked before compute

Every stage and every inner component (sampler, encoder, loss) declares what it needs and what it provides, by port and by content label (`z: {mu, var}`, `batch: {views=2, label}`, `graph: {assembly_graph}`). The stage order is resolved backwards from the requested output, so stages nobody needs are not run (the optional refiner, for instance). All contracts are checked at pipeline start; a failure names the component, the port and the missing labels. One fact has one owner: the encoder owns *what it sends*, the loss owns *what it needs*.

## 5. The judge is outside the method

Scoring is a separate entry point (`python -m megobin.evaluate`), so no swappable part can change how a method is judged. The method run writes `bins/` and `status.json` (resolved order, contract result, config hash, interventions ledger), and the evaluator scores `bins/`.
