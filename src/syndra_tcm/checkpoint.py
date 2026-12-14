"""Two-branch inference bundles; keep tokenizer assets adjacent to the file."""
from collections.abc import Mapping
import os
from pathlib import Path
import uuid
import torch
from transformers import BertConfig, BertModel, AutoTokenizer
from .config import resolve_graph_output_dim, validate
from .contracts import MODEL_FORMAT, require_model_format, validate_layout
from .models import SyndraModel
from .models.encoder import validate_bert_tokenizer
from .training.engine import cpu_state

FORMAT = MODEL_FORMAT


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    try:
        with temporary.open("xb") as stream:
            torch.save(value, stream)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def validate_bundle(payload):
    """Validate the metadata of a current-format bundle."""
    if not isinstance(payload, Mapping):
        raise ValueError("Checkpoint must be a mapping")
    require_model_format(payload.get("format"))
    if any(key in payload for key in ("vectorizer", "tfidf", "vocabulary", "idf")):
        raise ValueError("Unexpected statistical-branch fields in a two-branch checkpoint")
    if type(payload.get("stage")) is not int or payload["stage"] not in (1, 2):
        raise ValueError("Checkpoint stage must be integer 1 or 2")
    checkpoint_id, parent = payload.get("checkpoint_id"), payload.get("parent_checkpoint_id")
    if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
        raise ValueError("Checkpoint requires a nonempty identity")
    if (payload["stage"] == 1 and parent is not None) or (payload["stage"] == 2 and (
            not isinstance(parent, str) or not parent.strip() or parent == checkpoint_id)):
        raise ValueError("Invalid parent checkpoint identity for this stage")
    labels = payload.get("labels")
    if (not isinstance(labels, list) or len(labels) < 2
            or any(not isinstance(x, str) or not x.strip() for x in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("Checkpoint labels must be unique nonempty class names")
    config, backbone = payload.get("config"), payload.get("backbone_config")
    if not isinstance(config, dict) or not isinstance(backbone, dict):
        raise ValueError("Checkpoint requires public and backbone configurations")
    validate(config)
    if (backbone.get("model_type") != "bert"
            or type(backbone.get("max_position_embeddings")) is not int
            or config["encoder"]["max_length"] > backbone["max_position_embeddings"]):
        raise ValueError("Checkpoint requires BERT with a compatible input length")
    hidden_size = backbone.get("hidden_size")
    dimensions = {"cc": hidden_size, "graph": resolve_graph_output_dim(config["graph"], hidden_size)}
    validate_layout(payload, dimensions)
    report = payload.get("training_report")
    signatures = report.get("input_signatures") if isinstance(report, Mapping) else None
    if not isinstance(signatures, Mapping) or any(
            not isinstance(signatures.get(split), str) or not signatures[split]
            for split in ("train", "dev")):
        raise ValueError("Checkpoint requires Train/Dev input signatures")
    if not isinstance(payload.get("model"), Mapping):
        raise ValueError("Checkpoint requires model state")


def save_bundle(model, tokenizer, label_names, config, path, *,
                checkpoint_id, stage, training_report, parent_checkpoint_id=None):
    if (stage == 2) != (model.gate is not None):
        raise ValueError("Checkpoint stage disagrees with model Gate state")
    path = Path(path)
    backbone_config = model.encoder.backbone.config.to_dict()
    backbone_config.pop("_name_or_path", None)
    payload = {"format": FORMAT, **model.feature_layout(),
               "checkpoint_id": checkpoint_id, "stage": stage,
               "parent_checkpoint_id": parent_checkpoint_id,
               "config": config, "backbone_config": backbone_config,
               "labels": label_names, "model": cpu_state(model), "training_report": training_report}
    validate_bundle(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(path.parent/"tokenizer")
    atomic_save(payload, path)


def load_bundle(path, device):
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    validate_bundle(payload)
    config = payload["config"]
    backbone = BertModel(BertConfig.from_dict(payload["backbone_config"]))
    model = SyndraModel(backbone, len(payload["labels"]), config)
    if payload["stage"] == 2:
        model.enable_stage2()
    target, state = model.state_dict(), payload["model"]
    if target.keys() != state.keys() or any(
            not isinstance(value, torch.Tensor) or target[key].shape != value.shape
            or target[key].dtype != value.dtype for key, value in state.items()):
        raise ValueError("Checkpoint model keys/shapes/dtypes do not match the two-branch layout")
    model.load_state_dict(state, strict=True)
    tokenizer = AutoTokenizer.from_pretrained(path.parent/"tokenizer", local_files_only=True,
                                               use_fast=config["encoder"]["use_fast"])
    validate_bert_tokenizer(backbone, tokenizer, config["encoder"])
    model.to(device).eval()
    return model, tokenizer, payload
