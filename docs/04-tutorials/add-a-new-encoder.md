# Tutorial: Add a new encoder

A new encoder takes three files and no changes to `pipeline.py`. The worked example is a DNABERT-S stub: it has the interface of an encoder and a small network in place of the real model. The encoder also declares its contract (what it reads, what it sends), so a bad pairing fails at pipeline start.

Two notebooks show the same kind of swap for a binner and for a loss, cell by cell: see [the notebooks](notebooks.md).

## Step 1: The Protocol

```python
class Encoder(Protocol):
    needs: Mapping[str, frozenset[str]]      # {"features": {"kmer"}}
    provides: frozenset[str]                 # {"mu"} or {"mu", "var"}
    def feature_view(self) -> FeatureView: ...
    def encode(self, features: np.ndarray) -> np.ndarray: ...
    def encode_z(self, features: np.ndarray) -> Z[np.ndarray]: ...
    @property
    def embedding_dim(self) -> int: ...
    def training_step(self, batch, loss_fn) -> torch.Tensor: ...
    def parameter_groups(self) -> dict[str, list[nn.Parameter]]: ...
```

Minimum `parameter_groups`: `{"all": list(self.parameters())}`.

## Step 2: Write `megobin/encoders/dnabert_s.py`

```python
import numpy as np
import torch
import torch.nn as nn

from megobin.features.views import KmerGateView
from megobin.z import Z


class DNABertS(nn.Module):
    needs = {"features": frozenset({"kmer"})}   # reads the k-mer block
    provides = frozenset({"mu"})                # sends a point estimate only

    def feature_view(self):
        return KmerGateView()

    def encode_z(self, features: np.ndarray) -> Z[np.ndarray]:
        return Z(mu=self.encode(features))

    def __init__(self, input_dim: int, embedding_dim: int = 768, dropout: float = 0.1):
        super().__init__()
        self._embedding_dim = embedding_dim
        self.projection = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, embedding_dim),
        )

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def _encode_raw(self, features: torch.Tensor) -> torch.Tensor:
        return self.projection(features)

    def encode(self, features: np.ndarray) -> np.ndarray:
        self.eval()
        device = next(self.parameters()).device
        x = torch.from_numpy(features).float().to(device)
        with torch.no_grad():
            z = self._encode_raw(x)
        return z.cpu().numpy()

    def training_step(self, batch, loss_fn):
        feat_i, feat_j, label = batch
        device = next(self.parameters()).device
        z_i = Z(mu=self._encode_raw(feat_i.to(device)))
        z_j = Z(mu=self._encode_raw(feat_j.to(device)))
        return loss_fn(z_i, z_j, label.to(device))

    def parameter_groups(self):
        return {"all": list(self.parameters())}
```

`encode` always runs under `torch.no_grad()` and returns NumPy. `training_step` calls `loss_fn(z_i, z_j, label)` with labelled `Z` objects, containing the fields in `loss_fn.needs["z"]`. `provides` is what the encoder *can* send; a loss that needs `var` behind this encoder fails at pipeline start (`embedder/<Loss>: needs z.['var']; offered z.['mu'] ...`).

## Step 3: Add `configs/encoder/dnabert_s.yaml`

```yaml
_target_: megobin.encoders.dnabert_s.DNABertS
input_dim: 136
embedding_dim: 768
dropout: 0.1
```

[`_target_`](https://hydra.cc/docs/advanced/instantiate_objects/overview/) is the import path Hydra calls with the remaining keys as kwargs.

## Step 4: Run

```bash
python megobin/pipeline.py \
  --config-name experiment/uncertain_gen_dbscan \
  encoder=dnabert_s \
  loss=hinge \
  trainer=single_phase \
  pair_sampler=uncertain_gen
```

An encoder with one output head goes with the single-phase trainer and the hinge loss. With the experiment's own two-phase trainer the contract check refuses the run: the loss of its second phase needs `z.var`, and this encoder sends `z.mu` only. Each `key=value` is a [Hydra config-group override](https://hydra.cc/docs/advanced/override_grammar/basic/).

## Step 5: Add a test

In `tests/test_interfaces.py`:

```python
def test_dnabert_s_satisfies_encoder():
    from megobin.encoders.base import Encoder
    from megobin.encoders.dnabert_s import DNABertS

    enc = DNABertS(input_dim=136, embedding_dim=768)
    assert isinstance(enc, Encoder)
```

Follow `TestUncertainGenTrainingContract` in the same file for the four standard tests.

```bash
pytest tests/test_interfaces.py -v -k dnabert_s
```

## Step 6: Pin a reproducible config (optional)

Copy `configs/experiment/uncertain_gen_dbscan.yaml` to `configs/experiment/dnabert_s_dbscan.yaml`, then set `/encoder`, `/loss`, `/trainer` and the dims as in step 4.

## Checklist

1. `megobin/encoders/{name}.py`
2. `configs/encoder/{name}.yaml`
3. `tests/test_interfaces.py` case
4. *(optional)* `tests/test_end_to_end.py` case
5. *(optional)* `configs/experiment/{name}_{binner}.yaml`
