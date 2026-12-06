# v2-contracts: what changed relative to 655b52e

Scope: the method and training layers. A run is now a DAG of contracted stages; stages declare what they need and provide by port and content label; the order is resolved backwards from the target; every contract is checked before any compute. The structure changes, the numbers do not (see "Numbers" below). The benchmark layer (Snakemake / cluster workflow) is not part of this branch.

Design write-up: [docs/03-architecture/contracts-and-stages.md](docs/03-architecture/contracts-and-stages.md).

## Merged with main (2026-12-05)

This branch forked at 655b52e. `main` then gained two SemiBin2 fidelity fixes (9e4201e9: cannot-link pairs are drawn from whole contigs; 7ae7e334: `drop_last` in `SinglePhaseTrainer` and the hinge loss evaluated in float64 with `torch.norm`). The merge keeps both fixes inside the contract structure:

- `SemiBin2PairSampler` keeps the contract attributes and binds one more value, `features_whole`; the embedder stage hands it the matrix the encoder is fed (after the feature view).
- `HingeContrastiveLoss` reads `mu` from the labelled `Z` and then evaluates as on `main`.

So the SemiBin2 numbers now follow `main`, not 655b52e. Checked on the synthetic 24-contig test dataset (`semibin2_longread`, seed 42, 3 epochs, CPU): the trained encoder weights of `main` and of the merged tree are bit-identical. In the "Observations about the SemiBin2 path" section below, the first three points (half-contig cannot-links, float32 loss, last partial batch) describe 655b52e and are fixed by those two commits; the "Numbers" section compares against 655b52e and predates the merge.

## After the merge: install, tests, trackers (2026-12-05)

These changes are not part of the contract refactor. They were made on top of it once v2 was on `main`.

- Install: `pixi.toml` and `pixi.lock` replace `environment.yml`. One command (`pixi install`) builds the same environment on a Mac (Apple Silicon) and on Linux, CPU by default, with separate `gpu`, `checkm2` and `tracking` environments. Python is 3.11 or newer. DVC is gone. See [installation.md](docs/02-getting-started/installation.md).
- Test run: `python -m megobin.testrun` (`pixi run testrun`) bins a made-up dataset with a known answer, lists the outside programs it finds, and tries `hmmsearch` once.
- Outside programs: `megobin/utils/external.py` is the one place that knows which programs MegoBin starts. A missing program is named, with its purpose and how to install it. The pipeline looks the programs up right after the contract check, so a missing `hmmsearch` stops a run before training (exit code 3) instead of after it. `hmmsearch`, `prodigal`, `bedtools` and CheckM2 failures raise `ExternalToolError` instead of calling `sys.exit` or leaving a half-written file.
- Tests: the suite gained a small stored sample in real formats (`tests/data/semibin_single_sample/`, from SemiBin, MIT) with expected results for the feature step and for marker calling, tests with fake outside programs that fail on purpose, and tests for the trackers. Coverage is measured (71%, floor 65%) and ruff lints the code. All of it runs on a Mac and on Linux for every pull request. See [how MegoBin is tested](docs/07-testing/how-megobin-is-tested.md).
- Trackers: `logger=mlflow` and `logger=wandb` are new beside the default `logger=tensorboard`. Both are optional packages. See [choosing a tracker](docs/05-experiment-tracking/choosing-a-tracker.md).
- CheckM2 evaluator: it now tells CheckM2 the extension of the bin files (`-x .fasta`; CheckM2 only reads `.fna` otherwise, so it used to find no bins), and can start CheckM2 through a launcher (`evaluator.command`), which is how `pixi run evaluate` reaches the `checkm2` environment.
- Notebooks: two marimo notebooks in `notebooks/` make a new experiment from start to finish on the dataset of the test run: `swap_the_binner.py` (a K-medoid binner written in the notebook, after the evaluation code of DNABERT-S, in place of the DBSCAN ensemble) and `swap_the_loss.py` (another loss inside the Encoder slot). They live in the pixi `notebooks` environment (`pixi run notebook-binner`, `pixi run notebook-loss`) and are run by `tests/test_notebooks.py` on a Mac and on Linux. See [the notebooks](docs/04-tutorials/notebooks.md).
- Package: a built package now carries the config files (`megobin/configs` is a link to `configs/`, and `megobin.CONFIG_DIR` points at them), so MegoBin also works when it is installed without a clone. The checks build the package and start the test run from it.
- `resume_from`: both experiment configs now declare `resume_from: null`, so `resume_from=<encoder.pt>` works as an override as the docs describe. Before, Hydra refused it ("Key 'resume_from' is not in struct").
- `binner.num_process: 0`: the default of the DBSCAN ensemble binner now means all CPUs, as in SemiBin. Before, the 0 reached the ORF finder as a pool of 0 processes, so `uncertain_gen_dbscan` stopped after training with `ValueError: Number of processes must be at least 1` unless `binner.num_process=1` was given.
- Small things: the scikit-learn `EfficiencyWarning` about unsorted sparse input is silenced around the DBSCAN sweep (taken from the closed pull request 6; the results are unchanged). The pair sampler link and the dataset link in the README slot table pointed at folders that do not exist and are fixed.

## Getting ready for PyPI (2026-12-05)

Nothing in how MegoBin runs changes here. These changes prepare the first release on PyPI, version 0.1.0. It was released on 2026-12-06, and since then the README and the installation page describe `pip install megobin`.

- License: MegoBin is under the MIT license (`LICENSE`). `THIRD_PARTY_NOTICES.md` carries the licenses of the code taken from SemiBin and from python-atomicwrites. Both files go into every built package.
- Release workflow: `.github/workflows/publish.yml` builds the source archive and the wheel, checks them, and uploads them to PyPI when a release is published on GitHub. It uses PyPI's trusted publishing, so no token is stored. On a pull request it builds and checks only. See [publishing a release](docs/08-releasing/publishing-a-release.md).
- Page on pypi.org: `setup.py` gives the package the README as its description, with the relative links turned into full addresses on GitHub at the tag of the release. The picture there is `msc/pipeline_1680.png`, a smaller copy that `pixi run small-picture` makes from `msc/pipeline.png`.
- `megobin/utils/UG.utils.py` moved to `msc/reference/UG.utils.py`. It is reference code adapted from the UncertainGen authors' repository, where no license file was found, so it is kept out of the package. MegoBin never imported it.
- The source archive leaves out `msc/` and `markers/` (`MANIFEST.in`). It is 3.7 MB, where it was 10 MB.
- Package metadata: keywords, classifiers and links to the repository. The build needs setuptools 77 or newer, which `pip` fetches by itself.

## Release 0.1.1 (2026-12-06)

The code of the package is the same as in 0.1.0. This release brings the corrected README to the page on pypi.org, where each release keeps the README it was published with.

- Notebook `swap_the_binner.py`: the sweep over `min_similarity` now also counts the bins that hold contigs of more than one genome, and the caption of the figure computes from that count what it says about the thresholds on each side of the range. Before, the test of the notebook judged this by the number of bins. That failed on a computer where the threshold just under the range gave three bins, one of them with a contig of another genome. The trained encoder differs a little between processors and numbers of threads, so a sentence about a run has to be computed from that run. See [the notebooks](docs/04-tutorials/notebooks.md#how-the-notebooks-are-checked).
- Installation page: the section [From PyPI](docs/02-getting-started/installation.md#from-pypi) gives two ways to install a release, with conda for the outside programs or with `pip` alone, and says how each command of the README is typed with the package. It also gives the commands that install Miniforge where conda is missing, and it says what was tried by hand and what was not. The conda route for the clone now names its environment `megobin-dev`, so that it can exist next to the `megobin` of a release. Both conda commands also ask for `pip` and `prodigal`, and both end with the strict test run.
- Commands in the docs: the shell blocks of the README and of the pages in `docs/` no longer carry `#` comments, and `tests/test_docs.py` keeps it that way. zsh, the shell of a Mac, hands such a comment to the command when the line is pasted. Copied whole, the line that installs pixi and `pixi install` both failed there. The notes now stand in the text beside the blocks. The scoring command of the README and of the installation page names an example run folder where it had `<date>/<time>`: a shell takes `<date>` for a file to read from, so that line could not be pasted either.

## What moved where

| Before (655b52e) | After (v2-contracts) |
|---|---|
| `pipeline.py` ran a fixed sequence and read hidden flags with `getattr` / `hasattr` | `megobin/pipeline.py` composes stages from `cfg.pipeline`, calls `resolve()` and `check()` (`megobin/contracts.py`), then runs them in order |
| `_check_signal_compatibility(cfg)` (features `required_signals` vs dataset `signals`) | one case of the contract check: features stage *needs* `signals.<required_signals>`; the function remains as a thin wrapper over the same check |
| `consumes_depth` (class attr), `is_combined` read by `pipeline.py`; `norm_abundance` gate and combined-mode normalisation inline in `pipeline.py` | `Encoder.feature_view()` returns a view from `megobin/features/views.py` (`FullMatrixView`, `CombinedNormView`, `KmerGateView`); the embedder stage applies it |
| `encoder.include_std` + `loss.include_std`, flipped by `setattr` from `encoder_attrs` / `loss_attrs` in `configs/trainer/two_phase.yaml` | labelled `Z(mu, var=None, extra)` (`megobin/z.py`): encoder `provides`, loss `needs["z"]`; each phase of the two-phase trainer declares its own loss |
| `encode_with_uncertainty` found by `hasattr`; filter fed `side_outputs` | `Encoder.encode_z()` returns a labelled `Z`; `UncertaintyFilter.needs` asks for `var` |
| `_instantiate_sampler` / `_instantiate_binner` filtered kwargs by reading `__init__` signatures | `bindings` (constructor kwarg -> named value) declared on the component class; values come from the dataset manifest (`megobin/manifest.py`) and the stage |
| `CheckM2Evaluator` instantiated and called inside `main()` | not part of the run; separate entry point `python -m megobin.evaluate` (`megobin/evaluate.py`, `configs/evaluate.yaml`) |
| `.hydra/` only | plus `status.json` (`megobin/status.py`): resolved order, contract result, config sha256, seed, interventions ledger L0-L3, summary |
| no refiner slot, encoder always required | optional `refiner` stage (`megobin/refiners/`), resolved only for `pipeline.target: bins_refined`; `PassThroughEmbedder` for tools with no model |
| flat experiment configs | experiments pick `/pipeline: embed_and_bin` (`configs/pipeline/`) and set `pipeline.name` / `pipeline.interventions` |

New modules: `megobin/contracts.py`, `z.py`, `ports.py`, `manifest.py`, `status.py`, `evaluate.py`, `stages/{features,embedder,filter,binner,refiner}.py`, `refiners/{base,no_op}.py`, `features/views.py`. New configs: `configs/pipeline/{embed_and_bin,bin_raw_features}.yaml`, `configs/evaluate.yaml`. Unchanged: `megobin/features/*` (other than the new `views.py`), `megobin/utils/*`, `megobin/evaluators/*`, loggers, `hpc/Snakefile`.

## Signatures that changed

Import paths and class names of existing components are unchanged. Changes:

| Component | Change |
|---|---|
| `megobin.pipeline` | removed private helpers `_load_data_csv`, `_load_data_split_csv`, `_load_sampler_inputs`, `_instantiate_sampler`, `_instantiate_binner` (loading moved to `Features` in `ports.py` / `stages/features.py`; introspection replaced by `bindings`). `_check_signal_compatibility(cfg)` kept; now raises `ContractError` (a `ValueError` subclass). `seed_everything`, `main` kept. New: `run_pipeline`, `build_stages`, `make_plan`, `RunContext`, `Plan`, `RunResult` |
| `Encoder` protocol | + `needs`, `provides`, `feature_view()`, `encode_z()` |
| `SemiBin2Encoder` | constructor unchanged. Removed class attribute `consumes_depth`. `training_step` now passes `Z` objects to the loss. + `needs = {features: {kmer, depth}}`, `provides = {mu}`, `feature_view()`, `encode_z()` |
| `UncertainGenEncoder` | constructor parameter `include_std` still accepted but **ignored with a `DeprecationWarning`** (default `False` -> `None`); instance attribute `include_std` removed. `training_step` computes only the heads in `loss_fn.needs["z"]` and passes `Z`. + `needs`, `provides = {mu, var}`, `z(x, want)`, `feature_view()`, `encode_z()`. `encode()` and `encode_with_uncertainty()` unchanged |
| `ContrastiveLoss` protocol | + `needs`; `__call__(z_i, z_j, label)` takes `Z` objects |
| `HingeContrastiveLoss` | `forward` accepts `Z` or a bare tensor (read as `Z(mu=tensor)`); + `needs` |
| `MahalanobisBCELoss` | `forward` takes `Z`; a bare tensor is read as `Z(mu=...)`. The old `include_std=True` input of concatenated `[mu \| var]` tensors is **no longer accepted** (it raises a `ContractError` naming the missing `var`). Constructor unchanged; `include_std` is now the loss's own declaration of what it needs (`needs` property) |
| `PairSampler` protocol | + `provides`, `needs`, `bindings` (class attributes on `SemiBin2PairSampler`, `UncertainGenPairSampler`; constructors unchanged) |
| `Trainer` protocol | + `phase_losses(default)`. `TwoPhaseTrainer`: phase keys `encoder_attrs` / `loss_attrs` now raise `ValueError` pointing to `phase["loss"]`; `phase["loss"]` is new. `fit(encoder, sampler, loss_fn)` unchanged |
| `Filter` protocol | + `needs` (`NoOpFilter`: `z.mu`; `UncertaintyFilter`: `z.mu`, `z.var`); `fit_transform` unchanged |
| `Binner` protocol | + `needs`, `provides`, `embedding`, `bindings`. `DBSCANEnsembleBinner`: constructor and `cluster` unchanged, class attributes added |
| `configs/trainer/two_phase.yaml` | `encoder_attrs` / `loss_attrs` replaced by `phases[i].loss` (full `MahalanobisBCELoss` config per phase) |
| `configs/experiment/*.yaml` | `/evaluator` removed from `defaults`; `/pipeline: embed_and_bin` added; `pipeline:` block added |

Behaviour changes that are not numerical:

- `data.csv` missing: the old run logged a warning and exited 0; now a `ContractError` (exit code 2).
- `SemiBin2Encoder` needs the `depth` label: a k-mer-only dataset now fails at start instead of a warning at encode time.
- The binner needs the `contigs.fasta` port: a dataset without it fails at start (it used to fail later, inside the binner).
- `bins/` and `markers/` are written under the Hydra run directory, not the current working directory (the old `markers/` path was the repository's tracked `markers/` directory when run from the repo root).
- The run no longer scores bins: no CheckM2 DataFrame / `eval/*` scalars in the experiment logger.
- A contract failure writes `status.json` (`CONTRACT_FAIL`), logs every problem and exits with code 2.

## How to run

1. Features (unchanged): `data.csv`, `data_split.csv` and `contigs.fasta` in one directory.

   ```bash
   python -m megobin.features.run_features --contigs contigs.fasta --bams reads.sorted.bam --out data/mydata
   ```

2. The SemiBin2 single-sample long-read path.

   ```bash
   python megobin/pipeline.py --config-name experiment/semibin2_longread dataset.path=data/mydata
   ```

3. UncertainGen.

   ```bash
   python megobin/pipeline.py --config-name experiment/uncertain_gen_dbscan dataset.path=data/mydata
   ```

4. The standalone judge on the bins of a run. It needs CheckM2 on PATH.

   ```bash
   python -m megobin.evaluate bins_dir=outputs/<date>/<time>/bins
   ```

Each run directory holds `.hydra/`, `status.json`, `bins/`, `markers/`, `encoder.pt`, `pipeline.log`.

## Numbers

Same-seed comparison of this tree against 655b52e, run outside the repository (script and tables are delivered separately, not part of the branch). Data: SemiBin v2.6.0 `test/single_sample_data` (`input.fasta`, 40 contigs x 20,000 bp = 800,000 bp, plus `input.sorted.bam`), CPU, one torch thread, each tree's own `run_features`. 116 old-vs-new rows in the summary table (166 in the detail table, which adds one row per epoch for the cannot-link pairs) covering feature matrices and file bytes, sampler input, must-link pairs, cannot-link pairs per epoch, per-batch and per-epoch loss, encoder initial and final weights, encoder inputs/outputs, final embeddings, contig -> bin labels, RNG state after the run, for `semibin2_longread` (seeds 42 and 7, plus a `binner.minfasta=50000` variant so that bins exist), `uncertain_gen_dbscan` (seeds 42 and 7, `binner.num_process=1`) and all branches of the feature views on synthetic matrices: **all bit-identical** (max abs diff 0). A control (655b52e against itself) is also bit-identical, 132 comparisons. CheckM2 was not run.

Why it holds: random-number consumption order is unchanged (encoder built right after seeding; samplers keep their own generators; the DataLoader shuffle and dropout use the global torch generator in the same sequence). One consequence of that requirement: during training the encoder computes only the heads the loss asks for (see open decisions).

## Open and provisional decisions

1. The encoder provides what it can, and training computes what the loss asks for. The brief was "each phase's loss declares what it needs, the encoder always provides what it has". Computing the covariance head in phase 1 would run its dropout (extra RNG draws) and update its BatchNorm statistics, changing the numbers. So `provides` is the capability, `loss.needs["z"]` selects what is computed in training, and inference (`encode_z`) returns everything. Provisional.
2. The per-phase loss lives in the trainer config as a full loss config (`phases[i].loss`). `clamp_threshold` is therefore repeated there, and `loss=<other>` on the command line does not change the two-phase losses. Alternative: phases carry only a delta applied to the `loss` group by the embedder stage. Provisional.
3. The pass-through embedder declares `z: {raw_features}` by default; a binner has to ask for exactly that. Declaring `mu` instead (`labels: [mu]`) lets raw features stand in for an embedding and should be recorded as an intervention.
4. The filter is always a stage in `embed_and_bin` (default no-op) and forwards only `mu` as `z_kept`; `var` is not forwarded.
5. `SemiBin2Encoder` strictly needs `depth` (it used to warn). `UncertainGenEncoder` needs only `kmer`; whether the abundance columns survive is still decided by `norm_abundance` at run time (`KmerGateView`), so the contract cannot yet say whether `encoder.input_dim` matches.
6. The features stage reads the precomputed CSVs only; computing them stays in `megobin.features.run_features`. Label `depth` is derived from the `data.csv` header, `split` from the existence of `data_split.csv`.
7. `Bins` holds one integer label per contig. Multi-label output of a refiner (a contig in two bins) is not writable to `bins/` yet.
8. `check_inner` does not yet check that a trainer's `params` group exists in `encoder.parameter_groups()`.
9. `hpc/Snakefile` is untouched. It already pointed at paths absent at 655b52e (`src/pipeline.py`, `src.features.kmer_profiles`); see the last section of `docs/03-architecture/contracts-and-stages.md` for what else no longer applies.
10. The commits are ordered for review (contracts, labelled z, stages, pipeline and judge, configs, tests, docs). The test suite passes on every commit tree against the tests present at that commit (31, 33, 33, 33, 33, 56, 56 passed). Between the second and fourth commit the old `pipeline.py` is still in place next to the new components and is not exercised by any test, so only the later commits should be run end to end.

## Observations about the SemiBin2 path (not changed here)

Read from the code of this repository and SemiBin 2.6.0 (file:line pairs are in the audit table delivered with this work). Numerical behaviour was deliberately left as it is.

- SemiBin draws cannot-link pairs from the N **whole-contig** feature rows and offsets the second index within N contigs (`self_supervised_model.py:135-138`); `SemiBin2PairSampler` draws from the 2N **half-contig** rows (`semibin2_sampler.py:44-49`), so a cannot-link pair can be the two halves of one contig, and the features differ.
- SemiBin computes the hinge loss in float64 with `d = ||z1 - z2||` (`self_supervised_model.py:18,164`); `HingeContrastiveLoss` uses float32 and `sqrt(sum + 1e-8)`.
- SemiBin's `DataLoader` uses `drop_last=True` (`:154`); `SinglePhaseTrainer` keeps the last partial batch.
- SemiBin's model also builds a decoder (`semi_supervised_model.py:102`), whose initialisation draws from the torch RNG; `SemiBin2Encoder` has none. Same seed therefore does not give the same draws as SemiBin, and the cannot-link generator differs (global numpy RNG vs `default_rng([seed, epoch])`).
- On the SemiBin test data (800 kb in total) `semibin2_longread` at the default `minfasta` (200,000 bp) outputs 0 bins in both trees; with `binner.minfasta=50000` it outputs 8 bins (29 of 40 contigs). This is a property of the tiny test set, not evidence about real data.
- `uncertain_gen_dbscan`: the default `binner.num_process: 0` raised `ValueError: Number of processes must be at least 1` when no marker cache existed (observed on 655b52e from an empty working directory; fixed after the merge, see above). In phase 2 the loss is constant at 0.4614 from the first epoch on this data: `log_q` is clamped at -1 for every pair (`mahalanobis_bce.py` clamp), which gives exactly that value for 40 positives and 8000 negatives, and the clamp passes no gradient, so the covariance head does not learn here (provisional: 40 contigs).
- `norm_abundance` hard-codes 136 as the k-mer width in both code bases.
