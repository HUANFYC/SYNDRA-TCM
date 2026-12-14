"""Portable identities and branch layout; usable without model dependencies."""
from collections.abc import Mapping

MODEL_FORMAT = "syndra_tcm_ccgraph_v3"
CACHE_FORMAT = "syndra_tcm_ccgraph_features_v3"
BRANCHES = ("cc", "graph")


def feature_layout(dimensions):
    if not isinstance(dimensions, Mapping) or set(dimensions) != set(BRANCHES):
        raise ValueError("Expected exactly the cc/graph feature dimensions")
    if any(type(dimensions[name]) is not int or dimensions[name] <= 0 for name in BRANCHES):
        raise ValueError("Feature dimensions must be positive integers")
    return {"model_format": MODEL_FORMAT, "branch_order": list(BRANCHES),
            "feature_dims": {name: dimensions[name] for name in BRANCHES}}


def validate_layout(value, dimensions):
    expected = feature_layout(dimensions)
    if not isinstance(value, Mapping) or any(value.get(key) != item for key, item in expected.items()):
        raise ValueError("Expected cc/graph model format, branch order and dimensions")
    # Avoid bool/numeric equality accepting invalid dimension metadata.
    feature_layout(value["feature_dims"])


def require_model_format(value):
    if value != MODEL_FORMAT:
        raise ValueError("Unsupported checkpoint format; expected "+MODEL_FORMAT)
