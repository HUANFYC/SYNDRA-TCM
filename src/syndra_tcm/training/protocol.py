"""Small protocol helpers shared by the two training stages."""
from torch import nn


def cross_entropy(logits, labels):
    return nn.functional.cross_entropy(logits, labels, reduction="mean")


def stage2_scope(model):
    if model.gate is None:
        raise ValueError("stage2 requires a Gate")
    model.requires_grad_(False)
    model.gate.requires_grad_(True)
    model.classifier[-1].requires_grad_(True)
    names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if len(names) != len(list(model.gate.parameters())) + len(list(model.classifier[-1].parameters())):
        raise ValueError("stage2 trainable scope is not Gate plus final classifier layer")
    return names
