"""Chief-complaint and observation-graph paths with two training stages."""
import torch
from torch import nn
from .encoder import SharedEncoder
from .observation_graph import ObservationGraph
from .gate import AdaptiveGate
from ..contracts import BRANCHES, feature_layout


class SyndraModel(nn.Module):
    def __init__(self, backbone, num_classes, config):
        super().__init__()
        self.config = config
        self.encoder = SharedEncoder(backbone)
        self.graph = ObservationGraph(self.encoder.output_dim, config["graph"])
        self.dimensions = {"cc": self.encoder.output_dim, "graph": self.graph.output_dim}
        self.classifier = nn.Sequential(
            nn.Linear(sum(self.dimensions.values()), config["classifier"]["hidden_dim"]),
            nn.ReLU(), nn.Dropout(config["classifier"]["dropout"]),
            nn.Linear(config["classifier"]["hidden_dim"], num_classes))
        self.gate = None

    def features(self, batch):
        cc = self.encoder.complaint(batch["complaint"], batch["presence"])
        nodes = self.encoder.observations(batch["nodes"], batch["first_indices"], batch["inverse"])
        return {"cc": cc, "graph": self.graph(batch["graph"], nodes)}

    def feature_layout(self):
        return feature_layout(self.dimensions)

    def forward_features(self, features):
        if isinstance(features, torch.Tensor):
            if features.ndim != 2 or features.shape[1] != sum(self.dimensions.values()):
                raise ValueError("Cached features must have the cc+graph width")
            features = dict(zip(BRANCHES, features.split(tuple(self.dimensions[name] for name in BRANCHES), dim=1)))
        if set(features) != set(BRANCHES):
            raise ValueError("Expected only cc/graph features")
        routing = self.gate(features) if self.gate is not None else None
        blocks = [features[name] if routing is None else
                  features[name]*routing["scales"][:, index:index+1]
                  for index, name in enumerate(BRANCHES)]
        joined = torch.cat(blocks, dim=1)
        return {"logits": self.classifier(joined), "features": features,
                "joined": joined, "routing": routing}

    def forward(self, batch):
        if self.gate is not None:
            with torch.no_grad():
                features = self.features(batch)
        else:
            features = self.features(batch)
        return self.forward_features(features)

    def enable_stage2(self):
        if self.gate is not None:
            raise ValueError("Gate already enabled")
        self.gate = AdaptiveGate(self.dimensions, self.config["gate"]).to(next(self.parameters()).device)
        self.requires_grad_(False)
        self.gate.requires_grad_(True)
        self.classifier[-1].requires_grad_(True)
        self.train(False)
        return self

    def train(self, mode=True):
        super().train(mode)
        if self.gate is not None:
            self.encoder.eval()
            self.graph.eval()
            self.classifier.eval()
            self.gate.train(mode)
        return self
