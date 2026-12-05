# Testing new components

Where to put the test for a component you add. For the whole picture (what kinds of test exist, the stored sample, coverage, lint) read [how MegoBin is tested](how-megobin-is-tested.md) first.

```
tests/
├── test_interfaces.py            Protocol compliance of every component
├── test_contracts.py             resolve() and check() on toy stages
├── test_pipeline_contracts.py    the real pipeline: contract failures before compute
├── test_dataset_compatibility.py Config / signal checks
├── test_semibin2_sampler.py      the SemiBin2 pair sampler
├── test_semibin2_training.py     the SemiBin2 training loop
├── test_end_to_end.py            Checkpoint resume guard
├── test_testrun.py               the installation check itself
├── test_real_sample.py           real FASTA and BAM files, bedtools, hmmsearch
├── test_external_tools.py        missing and broken outside programs
├── test_loggers.py               TensorBoard, MLflow, Weights & Biases
├── toy_components.py             stub components with a particular contract
├── update_expected.py            rewrites the expected results (not a test)
└── data/semibin_single_sample/   the stored sample and its expected results
```

## `test_interfaces.py` — Protocol conformance

The workhorse. Pattern (from real file):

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

Per-Protocol checks:

| Protocol | Check |
|----------|-------|
| Encoder | `encode`, `embedding_dim`, `training_step`, `parameter_groups`, plus the contract: `needs`, `provides`, `feature_view`, `encode_z` |
| ContrastiveLoss | `__call__` takes labelled `Z` objects and returns a scalar; `loss.backward()` populates `.grad`; `needs` is declared |
| Binner | `cluster(X)` returns 1-D int array, length N, all ≥ 0 |
| Evaluator | `score(bins_dir)` returns DataFrame with `completeness`, `contamination` |

**Mock CheckM2** in evaluator tests:

```python
def fake_run(cmd, **kwargs):
    out_dir = Path(cmd[cmd.index("-o") + 1])
    (out_dir / "quality_report.tsv").write_text(tsv_content)

with patch("subprocess.run", side_effect=fake_run):
    df = evaluator.score(Path("/fake/bins"))
```

**Phased encoders** assert specific group names:

```python
def test_parameter_groups_has_mean_and_cov(self):
    groups = self.model.parameter_groups()
    assert set(groups) == {"mean", "cov", "all"}
```

Plus a `training_step` test per phase (a loss with `include_std=False`, then `True`; the encoder computes the fields the loss needs).

## `test_dataset_compatibility.py` — fail-fast signal checks

Verifies:
- Every dataset config parses with expected keys.
- Every feature config declares `required_signals`.
- All experiment configs pass compatibility.
- Mismatched (dataset, features) raises with a clear error.
- Missing `required_signals` / `signals` is a no-op.

Add new datasets/features to the parametrized lists:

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

## `test_end_to_end.py` — checkpoint resume guard

| Class | What |
|-------|------|
| `TestCheckpointResume` | Train → save → load fresh → assert `np.allclose(z_a, z_b, atol=1e-6)` |

For a new encoder you want integration coverage on, add a `TestXxxEndToEnd` here that trains briefly, encodes synthetic features, and asserts cluster recovery via your binner of choice. Keep wall time <60s.

## Running

```bash
pixi run pytest tests/test_interfaces.py    # a few seconds, before a commit
pixi run test                               # everything, about a minute, before a pull request
pixi run lint && pixi run typecheck         # what the automatic checks also run
```

## Where to add a test

| Component | File |
|-----------|------|
| Encoder | `test_interfaces.py` (+ optional `TestXxxEndToEnd`) |
| Loss | `test_interfaces.py` |
| Binner | `test_interfaces.py` |
| Pair sampler | `test_interfaces.py` (construct + sample one batch) |
| Trainer | `test_interfaces.py` (construct + one `fit()`) |
| Feature extractor | `test_dataset_compatibility.py` |
| Evaluator | `test_interfaces.py` (mock subprocess); standalone entry in `test_pipeline_contracts.py` |
| Dataset | `test_dataset_compatibility.py` |
| Logger | `test_loggers.py` (make the six calls, then read the result back with the tracker's own library) |
| Anything that starts an outside program | `test_external_tools.py` (a fake program that fails) and `test_real_sample.py` (the real one) |

## Behavioural over structural

Bad:
```python
assert model.hidden_dim == 512
assert len(model.layers) == 3
```

Good:
```python
assert model.encode(np.random.randn(10, 32).astype("float32")).shape == (10, 8)
loss.backward()
```

Exception: `parameter_groups` keys are contract-level — assert on them.

## Sources

- [tests/test_interfaces.py](../../tests/test_interfaces.py)
- [tests/test_dataset_compatibility.py](../../tests/test_dataset_compatibility.py)
- [tests/test_end_to_end.py](../../tests/test_end_to_end.py)

## `test_contracts.py` and `test_pipeline_contracts.py`

`test_contracts.py` covers `resolve()` / `check()` on toy stages (backward resolution, unneeded stages not run, missing port, ambiguous provider, cycle, label mismatch naming component/port/labels).

`test_pipeline_contracts.py` runs the real pipeline on a tiny synthetic dataset (`tests/conftest.py`). It checks that:

- a Mahalanobis loss that needs `z.var` behind a mean-only encoder fails at start with a message naming the loss, the label and the encoder (also per phase of the two-phase trainer);
- a binner that needs a port nobody provides (`graph`, or `contigs.fasta` missing) fails at start;
- the refiner is resolved only when `pipeline.target` is `bins_refined`;
- the pass-through embedder runs;
- every failure happens before compute (no `bins/`, no `encoder.pt`) and `status.json` records `CONTRACT_FAIL`.

`tests/toy_components.py` holds the stub binners/refiners used there; copy it when you need a component with a particular contract.
