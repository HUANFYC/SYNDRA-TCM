"""Explicit offline training, evaluation and prediction commands."""
import json
from pathlib import Path
import uuid
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer
from .checkpoint import atomic_save, load_bundle, save_bundle
from .config import write_public
from .data import CaseDataset, CaseCollator, read_jsonl, to_device, case_signature
from .models import SyndraModel
from .models.encoder import validate_bert_tokenizer
from .training.engine import (seed_everything, fit_stage1, fit_stage2,
                              cache_features, classification_metrics, replay_cache)


def _labels(path):
    labels = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(labels, list) or len(labels) < 2 or any(not isinstance(x, str) for x in labels):
        raise ValueError("labels.json must be an ordered list of class names")
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate label names")
    return labels


def _check_rows(rows, labels):
    if any(not 0 <= row["label"] < len(labels) for row in rows):
        raise ValueError("A row label is outside labels.json")


def _loader(rows, tokenizer, config, *, shuffle):
    return DataLoader(CaseDataset(rows), batch_size=config["training"]["batch_size"],
                      shuffle=shuffle, num_workers=config["runtime"]["num_workers"],
                      pin_memory=config["runtime"]["pin_memory"],
                      generator=torch.Generator().manual_seed(config["seed"]),
                      collate_fn=CaseCollator(tokenizer, config["encoder"]))


def _callbacks(folder):
    def callback(row, best_state, improved):
        with (folder/"epochs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row)+"\n")
        if improved:
            atomic_save({"epoch": row["epoch"], "state": best_state}, folder/"training.best.pt")
    return callback


def train_stage1(config):
    seed_everything(config["seed"], config["runtime"]["deterministic"])
    folder = Path(config["runtime"]["output_dir"])/"stage1"
    labels = _labels(config["data"]["labels"])
    train = read_jsonl(config["data"]["train"])
    dev = read_jsonl(config["data"]["dev"])
    for rows in (train, dev):
        _check_rows(rows, labels)
    if {x["sample_id"] for x in train} & {x["sample_id"] for x in dev}:
        raise ValueError("Train and Dev sample IDs overlap")
    encoder = config["encoder"]
    tokenizer = AutoTokenizer.from_pretrained(encoder["pretrained_model"],
                    local_files_only=encoder["local_files_only"], use_fast=encoder["use_fast"])
    backbone = AutoModel.from_pretrained(encoder["pretrained_model"], local_files_only=encoder["local_files_only"])
    validate_bert_tokenizer(backbone, tokenizer, encoder)
    device = torch.device(config["runtime"]["device"])
    model = SyndraModel(backbone, len(labels), config).to(device)
    folder.mkdir(parents=True, exist_ok=False)
    report = fit_stage1(model, _loader(train, tokenizer, config, shuffle=True),
                        _loader(dev, tokenizer, config, shuffle=False), device,
                        config["training"], len(labels), checkpoint_callback=_callbacks(folder))
    report["input_signatures"] = {"train": case_signature(train), "dev": case_signature(dev)}
    save_bundle(model, tokenizer, labels, config, folder/"best.pt",
                checkpoint_id=uuid.uuid4().hex, stage=1, training_report=report)
    write_public(config, folder/"effective_config.json")
    return folder/"best.pt"


def train_stage2(stage1_path, *, device_override=None):
    device = torch.device(device_override) if device_override else torch.device("cpu")
    model, tokenizer, payload = load_bundle(stage1_path, device)
    if payload["stage"] != 1:
        raise ValueError("Stage two must restore a stage-one checkpoint")
    config = payload["config"]
    if device_override is None:
        device = torch.device(config["runtime"]["device"])
        model.to(device)
    seed_everything(config["seed"], config["runtime"]["deterministic"])
    folder = Path(config["runtime"]["output_dir"])/"stage2"
    folder.mkdir(parents=True, exist_ok=False)
    caches = {}
    for split in ("train", "dev"):
        rows = read_jsonl(config["data"][split])
        _check_rows(rows, payload["labels"])
        if case_signature(rows) != payload["training_report"]["input_signatures"][split]:
            raise ValueError("Stage-two input changed since the stage-one checkpoint")
        loader = _loader(rows, tokenizer, config, shuffle=False)
        cache = cache_features(model, loader, device, checkpoint_id=payload["checkpoint_id"])
        if cache["sample_ids"] != [row["sample_id"] for row in rows]:
            raise ValueError("Cache order differs from input order")
        atomic_save(cache, folder/f"{split}.features.pt")
        caches[split] = cache
    report = fit_stage2(model, caches["train"], caches["dev"], device, config["training"],
                        len(payload["labels"]), seed=config["seed"],
                        checkpoint_id=payload["checkpoint_id"], checkpoint_callback=_callbacks(folder))
    report["input_signatures"] = payload["training_report"]["input_signatures"]
    dev_rows = read_jsonl(config["data"]["dev"])
    if case_signature(dev_rows) != report["input_signatures"]["dev"]:
        raise ValueError("Stage-two input changed during training")
    report["dev_cache_online"] = _verify_online_cache(model, caches["dev"],
        _loader(dev_rows, tokenizer, config, shuffle=False), device, config)
    save_bundle(model, tokenizer, payload["labels"], config, folder/"best.pt",
                checkpoint_id=uuid.uuid4().hex, parent_checkpoint_id=payload["checkpoint_id"],
                stage=2, training_report=report)
    return folder/"best.pt"


@torch.no_grad()
def _verify_online_cache(model, cache, loader, device, config):
    model.eval()
    logits, labels, ids = [], [], []
    for raw_batch in loader:
        batch = to_device(raw_batch, device)
        logits.append(model(batch)["logits"].cpu())
        labels.append(batch["labels"].cpu())
        ids.extend(batch["sample_ids"])
    if ids != cache["sample_ids"] or not torch.equal(torch.cat(labels), cache["labels"]):
        raise ValueError("Online Dev rows do not match their cache")
    online = torch.cat(logits)
    cached = replay_cache(model, cache, device, config["training"]["batch_size"])
    tol = config["verification"]
    torch.testing.assert_close(online, cached, atol=tol["atol"], rtol=tol["rtol"])
    if not torch.equal(online.argmax(1), cached.argmax(1)):
        raise ValueError("Online and cached Dev predictions differ")
    return {"max_logit_error": float((online-cached).abs().max()), "predictions_equal": True,
            "rtol": tol["rtol"], "atol": tol["atol"]}


@torch.no_grad()
def predict(checkpoint, input_path, output_path, *, device, labeled, stage1_baseline=False):
    if stage1_baseline and not labeled:
        raise ValueError("Stage-1 baseline mode is available only for labeled evaluation")
    model, tokenizer, payload = load_bundle(checkpoint, torch.device(device))
    if stage1_baseline and payload["stage"] != 1:
        raise ValueError("--stage1-baseline requires a stage-1 checkpoint")
    if not stage1_baseline and payload["stage"] != 2:
        raise ValueError("SYNDRA requires a stage-2 checkpoint. For stage 1 use evaluate --stage1-baseline.")
    config = payload["config"]
    rows = read_jsonl(input_path, labeled=labeled)
    if labeled:
        _check_rows(rows, payload["labels"])
    loader = _loader(rows, tokenizer, config, shuffle=False)
    all_logits, all_labels, output_rows = [], [], []
    for raw_batch in loader:
        batch = to_device(raw_batch, device)
        output = model(batch)
        logits = output["logits"].cpu()
        all_logits.append(logits)
        all_labels.append(batch["labels"].cpu())
        for i, sample_id in enumerate(batch["sample_ids"]):
            prediction = int(logits[i].argmax())
            row = {"sample_id": sample_id, "prediction": prediction,
                   "syndrome": payload["labels"][prediction],
                   "probabilities": logits[i].softmax(0).tolist()}
            if output["routing"] is not None:
                row["gate_scales"] = output["routing"]["scales"][i].cpu().tolist()
            if labeled:
                row["label"] = int(batch["labels"][i])
            output_rows.append(row)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in output_rows:
            stream.write(json.dumps(row, ensure_ascii=False)+"\n")
    result = {"checkpoint_id": payload["checkpoint_id"], "stage": payload["stage"], "count": len(rows)}
    if labeled:
        result.update(classification_metrics(torch.cat(all_logits), torch.cat(all_labels), len(payload["labels"])))
    return result
