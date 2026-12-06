# Testing new components

Each kind of component has a test file where its tests belong. For the whole picture (what kinds of test exist, the stored sample, coverage, lint) read [how MegoBin is tested](how-megobin-is-tested.md) first.

```
tests/
├── conftest.py                   shared helpers: a tiny dataset, require_program
├── test_interfaces.py            Protocol compliance of every component
├── test_contracts.py             resolve() and check() on toy stages
├── test_pipeline_contracts.py    the real pipeline: contract failures before compute
├── test_dataset_compatibility.py dataset and feature configs, the signal check
├── test_semibin2_sampler.py      the SemiBin2 pair sampler
├── test_semibin2_training.py     the SemiBin2 training loop
├── test_end_to_end.py            a saved encoder gives the same embedding after loading
├── test_testrun.py               the installation check itself
├── test_real_sample.py           real FASTA and BAM files, bedtools, hmmsearch
├── test_external_tools.py        missing and broken outside programs
├── test_loggers.py               TensorBoard, MLflow, Weights & Biases
├── test_packaging.py             the config files travel with the built package
├── test_notebooks.py             the two notebooks, start to finish (notebooks environment)
├── test_docs.py                  the commands in the docs can be pasted as they are
├── toy_components.py             stub components with a particular contract
├── update_expected.py            rewrites the expected results (not a test)
└── data/semibin_single_sample/   the stored sample and its expected results
```

## `test_interfaces.py`: Protocol conformance

Most component tests go here. The pattern, shortened from the real file:

```python
class TestUncertainGenTrainingContract:
    def setup_method(self):
        self.model = UncertainGenEncoder(
            input_dim=32, hidden_dim=16, embedding_dim=8
        )

    def test_parameter_groups_has_mean_and_cov(self):
        groups = self.model.parameter_groups()
        assert set(groups) == {"mean", "cov", "all"}

    def test_encode_shape(self):
        z = self.model.encode(np.random.randn(20, 32).astype("float32"))
        assert z.shape == (20, 8)

    def test_training_step_phase1(self):
        x_i, x_j = torch.randn(8, 32), torch.randn(8, 32)
        label = torch.rand(8)
        loss = self.model.training_step(
            (x_i, x_j, label), MahalanobisBCELoss(include_std=False)
        )
        assert loss.shape == ()
        loss.backward()
```

What to check for each Protocol:

| Protocol | Check |
|----------|-------|
| Encoder | `encode`, `embedding_dim`, `training_step`, `parameter_groups`, plus the contract: `needs`, `provides`, `feature_view`, `encode_z` |
| ContrastiveLoss | `__call__` takes two `Z` objects and the pair labels and returns a scalar; `loss.backward()` populates `.grad`; `needs` is declared |
| Binner | `cluster(X)` returns a 1-D integer array of length N, one bin number per contig. A negative number means the contig has no bin. A binner that gives every contig a bin, such as `DBSCANEnsembleBinner` with `minfasta: 0`, returns only numbers ≥ 0 |
| Evaluator | `score(bins_dir)` returns a DataFrame with the columns `completeness` and `contamination` |

Evaluator tests replace CheckM2 with a function that writes the report CheckM2 would write:

```python
def fake_run(cmd, **kwargs):
    out_dir = Path(cmd[cmd.index("-o") + 1])
    (out_dir / "quality_report.tsv").write_text(tsv_content)

with patch("subprocess.run", side_effect=fake_run):
    df = evaluator.score(Path("/fake/bins"))
```

A test for an encoder with training phases asserts the names of its parameter groups, as `test_parameter_groups_has_mean_and_cov` does above. It also has one `training_step` test per phase: first with a loss that has `include_std=False`, then with one that has `include_std=True`. The encoder computes the fields the loss needs.

## `test_dataset_compatibility.py`: the signal check

A dataset config lists the signals it has (`signals`), and a feature config lists the signals it needs (`required_signals`). MegoBin compares the two at the start of a run. This file checks that:

- the `example` dataset config parses and has the keys `name`, `path` and `signals`;
- every feature config declares its `required_signals`;
- every experiment config in `configs/experiment/` passes the signal check;
- a dataset that lacks signals the features need raises an error that names each missing signal;
- the check passes when `required_signals`, `dataset.signals` or the dataset itself is absent, because then there is nothing to compare.

The test finds the experiment configs by itself. A new dataset or feature config goes into the parametrized lists:

```python
@pytest.mark.parametrize(
    "name,expected_signals",
    [
        ("canonical_kmer", ["kmers"]),
        ("canonical_kmer_abundance", ["kmers", "abundance"]),
    ],
)
def test_feature_has_required_signals(self, name, expected_signals):
    ...
```

## `test_end_to_end.py`: saving and loading an encoder

`TestCheckpointResume` trains an encoder for two epochs, saves it, loads the file into a fresh encoder and asserts that both give the same embedding (`np.allclose(z_a, z_b, atol=1e-6)`).

For a new encoder that should have an integration test, add a `TestXxxEndToEnd` here that trains briefly, encodes synthetic features, and asserts that your binner of choice recovers the clusters. `_make_genome_cluster_features` in the same file builds features with known genome labels. Keep the wall time under 60 s.

## `test_contracts.py` and `test_pipeline_contracts.py`: the contract check

`test_contracts.py` covers `resolve()` and `check()` on toy stages. The order is resolved backward from the target, and a stage nobody needs is not run. A missing port, an ambiguous provider and a cycle are each reported, and a label mismatch is reported with the component, the port and the labels.

`test_pipeline_contracts.py` runs the real pipeline on a tiny synthetic dataset (`tests/conftest.py`). It checks that:

- a Mahalanobis loss that needs `z.var` behind a mean-only encoder fails at start with a message naming the loss, the label and the encoder (also per phase of the two-phase trainer);
- a filter that needs `z.var` behind a mean-only encoder fails at start;
- a binner that needs a port nobody provides (`graph`, or `contigs.fasta` missing) fails at start;
- the refiner is resolved only when `pipeline.target` is `bins_refined`;
- the pass-through embedder runs;
- `resume_from=<encoder.pt>` is a plain override in every experiment, and a second run that loads the encoder skips training and gets the same embedding and the same bins;
- both experiments run from start to finish;
- `status.json` records the order, the contract, the config hash and the interventions, and the same config gives the same hash;
- every contract failure happens before compute (no `bins/`, no `encoder.pt`) and `status.json` records `CONTRACT_FAIL`.

`tests/toy_components.py` holds the stub components used there: two binners, a refiner and a logger that records what it is given. Copy one when you need a component with a particular contract.

## Where to add a test

| Component | File |
|-----------|------|
| Encoder | `test_interfaces.py`, and optionally a `TestXxxEndToEnd` in `test_end_to_end.py` |
| Loss | `test_interfaces.py` |
| Binner | `test_interfaces.py` |
| Pair sampler | `test_interfaces.py` (construct it and draw one batch). A sampler with rules of its own gets its own file, as in `test_semibin2_sampler.py` |
| Trainer | `test_interfaces.py` (construct it and call `fit()` once). `test_semibin2_training.py` is an example with its own file |
| Filter | `test_interfaces.py` for what it keeps, and `test_pipeline_contracts.py` for a run with the filter in its slot |
| Refiner | `test_pipeline_contracts.py` (`TestOptionalRefiner`) |
| Feature extractor | `test_dataset_compatibility.py` |
| Evaluator | `test_interfaces.py` (CheckM2 replaced as above). The `megobin.evaluate` entry point is tested in `test_pipeline_contracts.py` |
| Dataset | `test_dataset_compatibility.py` |
| Logger | `test_loggers.py` (make the six calls, then read the result back with the tracker's own library) |
| Notebook | `test_notebooks.py` (run it, then assert on what its cells define) |
| Anything that starts an outside program | `test_external_tools.py` (a fake program that fails) and `test_real_sample.py` (the real one) |

## Assert on what a component does

An assertion on how a component is built fails when the internals change, even if the component still works:

```python
assert model.hidden_dim == 512
assert len(model.layers) == 3
```

An assertion on what the component returns holds for as long as its behaviour holds:

```python
assert model.encode(np.random.randn(10, 32).astype("float32")).shape == (10, 8)
loss.backward()
```

The keys of `parameter_groups` are the exception. They are part of the contract, so assert on them.

## Running

| Command | What it runs, and when |
|---|---|
| `pixi run pytest tests/test_interfaces.py` | the interface tests, a few seconds, before a commit |
| `pixi run test` | everything, about a minute, before a pull request |
| `pixi run lint && pixi run typecheck` | what the automatic checks also run |

## Sources

- [tests/test_interfaces.py](../../tests/test_interfaces.py)
- [tests/test_dataset_compatibility.py](../../tests/test_dataset_compatibility.py)
- [tests/test_end_to_end.py](../../tests/test_end_to_end.py)
- [tests/test_contracts.py](../../tests/test_contracts.py)
- [tests/test_pipeline_contracts.py](../../tests/test_pipeline_contracts.py)
- [tests/toy_components.py](../../tests/toy_components.py)
