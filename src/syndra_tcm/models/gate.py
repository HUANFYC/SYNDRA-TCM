import torch
from torch import nn
from torch.nn import functional as F
from ..contracts import BRANCHES


class AdaptiveGate(nn.Module):
    def __init__(self, dimensions, config):
        super().__init__()
        self.normalizers = nn.ModuleDict({
            name: nn.LayerNorm(dimensions[name], eps=config["layer_norm_eps"])
            for name in BRANCHES})
        self.projections = nn.ModuleDict({
            name: nn.Linear(dimensions[name], config["projection_dim"])
            for name in BRANCHES})
        self.approximate = config["gelu_approximate"]
        self.mlp = nn.Sequential(
            nn.Linear(len(BRANCHES)*config["projection_dim"], config["hidden_dim"]),
            nn.GELU(approximate=self.approximate), nn.Dropout(config["dropout"]),
            nn.Linear(config["hidden_dim"], len(BRANCHES)))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, features):
        projected = [F.gelu(self.projections[name](self.normalizers[name](features[name].detach())),
                            approximate=self.approximate) for name in BRANCHES]
        logits = self.mlp(torch.cat(projected, dim=1))
        weights = torch.softmax(logits, dim=1)
        return {"logits": logits, "weights": weights, "scales": len(BRANCHES)*weights}
