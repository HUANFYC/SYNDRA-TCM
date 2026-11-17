"""Checkpoint state validation and unsupported-format guards."""
from collections.abc import Mapping
import torch


def validate_shared_bert_aliases(state):
    """Return one BERT state after both shared-encoder aliases agree exactly."""
    if not isinstance(state, Mapping):
        raise ValueError("Checkpoint state must be a mapping")
    aliases = ("chief_complaint_branch.encoder.", "detection_encoder.node_text_encoder.backbone.")
    states = [{key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
              for prefix in aliases]
    first, second = states
    if not first or first.keys() != second.keys():
        raise ValueError("Missing shared-BERT aliases")
    for key, value in first.items():
        other = second[key]
        if (not isinstance(value, torch.Tensor) or not isinstance(other, torch.Tensor)
                or value.dtype != other.dtype or value.shape != other.shape or not torch.equal(value, other)):
            raise ValueError("Conflicting shared-BERT alias: "+key)
    return first


def restore_legacy_stage1(model, state):
    raise ValueError("Unsupported checkpoint structure; expected the current two-branch model")


def restore_legacy_stage2(model, payload, *, expected_identity):
    raise ValueError("Unsupported checkpoint structure; expected the current two-branch model")
