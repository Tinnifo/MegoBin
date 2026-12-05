import torch
import torch.nn as nn

from megobin.z import Z, as_z


class HingeContrastiveLoss(nn.Module):
    """SemiBin's self-supervised contrastive loss.

    ``mean(label * d**2 + (1 - label) * relu(margin - d)**2)`` with
    ``d = ||z_i - z_j||_2``. Must-link pairs (label 1) are pulled together,
    cannot-link pairs (label 0) are pushed at least ``margin`` apart.

    SemiBin evaluates this loss in float64 (it casts the embeddings and labels
    with ``.double()``), so it is evaluated in float64 here as well. Devices
    without float64 support (MPS) fall back to the input precision.
    """

    #: Needs only ``z.mu``; any extra field an encoder sends (e.g. ``var``) is ignored.
    needs = {
        "batch": frozenset({"views=2", "label"}),
        "z": frozenset({"mu"}),
    }

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(
        self, z_i: "Z | torch.Tensor", z_j: "Z | torch.Tensor", label: torch.Tensor
    ) -> torch.Tensor:
        a, b = as_z(z_i).array("mu"), as_z(z_j).array("mu")
        if a.device.type != "mps":
            a, b, label = a.double(), b.double(), label.double()
        d = torch.norm(a - b, p=2, dim=-1)
        pos = label * torch.square(d)
        neg = (1 - label) * torch.square(torch.relu(self.margin - d))
        return (pos + neg).mean()
