"""Two training stages with strict full-Dev Macro-F1 selection."""
import math
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from ..contracts import BRANCHES, CACHE_FORMAT, validate_layout
from ..data import to_device
from .protocol import cross_entropy, stage2_scope


def seed_everything(seed, deterministic):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def cpu_state(module):
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def classification_metrics(logits, labels, class_count):
    if not len(labels) or not bool(torch.isfinite(logits).all()):
        raise ValueError("Metrics require nonempty finite predictions")
    predictions = logits.argmax(dim=1)
    accuracy = float((predictions == labels).double().mean())
    values = []
    for label in range(class_count):
        true, pred = labels == label, predictions == label
        tp, fp, fn = int((true & pred).sum()), int((~true & pred).sum()), int((true & ~pred).sum())
        denom = 2*tp+fp+fn
        values.append(2*tp/denom if denom else 0.0)
    return {"accuracy": accuracy, "macro_f1": sum(values)/class_count}


@torch.no_grad()
def evaluate(model, loader, device, class_count, *, cached=False):
    model.eval()
    all_logits, all_labels = [], []
    for raw_batch in loader:
        if cached:
            features, labels = (value.to(device) for value in raw_batch)
            logits = model.forward_features(features)["logits"]
        else:
            batch = to_device(raw_batch, device)
            logits, labels = model(batch)["logits"], batch["labels"]
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())
    if not all_logits:
        raise ValueError("Evaluation split is empty")
    return classification_metrics(torch.cat(all_logits), torch.cat(all_labels), class_count)


def make_optimizer(groups, config):
    opt = config["optimizer"]
    return torch.optim.AdamW(groups, weight_decay=config["weight_decay"],
                             betas=tuple(opt["betas"]), eps=opt["eps"], amsgrad=opt["amsgrad"])


def _fit(model, train_loader, dev_loader, device, config, class_count, optimizer,
         *, cached, checkpoint_callback):
    best, best_epoch, stale, best_state, history = -math.inf, 0, 0, None, []
    for epoch in range(1, config["max_epochs"]+1):
        model.train()
        loss_sum, count = 0.0, 0
        for raw_batch in train_loader:
            if cached:
                features, labels = (value.to(device) for value in raw_batch)
                logits = model.forward_features(features)["logits"]
            else:
                batch = to_device(raw_batch, device)
                labels, logits = batch["labels"], model(batch)["logits"]
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(logits, labels)
            if not bool(torch.isfinite(loss)):
                raise ValueError("Training produced nonfinite loss")
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            if not gradients or any(not bool(torch.isfinite(g).all()) for g in gradients):
                raise ValueError("Training produced missing or nonfinite gradients")
            optimizer.step()
            loss_sum += float(loss.detach())*len(labels)
            count += len(labels)
        if not count:
            raise ValueError("Training split is empty")
        metrics = evaluate(model, dev_loader, device, class_count, cached=cached)
        score = metrics["macro_f1"]
        if not math.isfinite(score):
            raise ValueError("Dev Macro-F1 is not finite")
        improved = score > best
        if improved:
            best, best_epoch, stale = score, epoch, 0
            best_state = {"gate": cpu_state(model.gate), "lasthead": cpu_state(model.classifier[-1])} if cached else cpu_state(model)
        else:
            stale += 1
        row = {"epoch": epoch, "train_loss": loss_sum/count, "dev": metrics, "improved": improved}
        history.append(row)
        if checkpoint_callback is not None:
            checkpoint_callback(row, best_state, improved)
        print(row, flush=True)
        if stale >= config["patience"]:
            break
    if best_state is None:
        raise ValueError("No trained Dev checkpoint was selected")
    if cached:
        model.gate.load_state_dict(best_state["gate"], strict=True)
        model.classifier[-1].load_state_dict(best_state["lasthead"], strict=True)
    else:
        model.load_state_dict(best_state, strict=True)
    model.eval()
    return {"best_macro_f1": best, "best_epoch": best_epoch, "history": history}


def fit_stage1(model, train_loader, dev_loader, device, config, class_count, *, checkpoint_callback=None):
    if model.gate is not None:
        raise ValueError("Stage one requires an ungated model")
    model.requires_grad_(True)
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    groups = [{"params": [p for p in model.parameters() if id(p) in encoder_ids], "lr": config["stage1"]["bert_lr"]},
              {"params": [p for p in model.parameters() if id(p) not in encoder_ids], "lr": config["stage1"]["other_lr"]}]
    all_ids = [id(p) for group in groups for p in group["params"]]
    if len(set(all_ids)) != len(all_ids) or not all(group["params"] for group in groups):
        raise ValueError("Optimizer groups must be nonempty and disjoint")
    return _fit(model, train_loader, dev_loader, device, config, class_count,
                make_optimizer(groups, config), cached=False, checkpoint_callback=checkpoint_callback)


@torch.no_grad()
def cache_features(model, loader, device, *, checkpoint_id):
    if model.gate is not None:
        raise ValueError("Cache ungated stage-one features")
    model.eval()
    features, labels, ids, logits = [], [], [], []
    for raw_batch in loader:
        batch = to_device(raw_batch, device)
        output = model.features(batch)
        features.append(torch.cat([output[name] for name in BRANCHES], dim=1).cpu())
        logits.append(model.forward_features(output)["logits"].cpu())
        labels.append(batch["labels"].cpu())
        ids.extend(batch["sample_ids"])
    if not features or len(set(ids)) != len(ids):
        raise ValueError("Cache requires nonempty unique sample ids")
    result = {"format": CACHE_FORMAT, **model.feature_layout(),
              "features": torch.cat(features), "labels": torch.cat(labels), "sample_ids": ids,
              "checkpoint_id": checkpoint_id, "base_logits": torch.cat(logits)}
    validate_cache(model, result, model.classifier[-1].out_features, checkpoint_id=checkpoint_id)
    return result


def validate_cache(model, cache, class_count, *, checkpoint_id):
    if cache.get("format") != CACHE_FORMAT:
        raise ValueError("Unsupported feature cache format; expected "+CACHE_FORMAT)
    validate_layout(cache, model.dimensions)
    if not checkpoint_id or cache.get("checkpoint_id") != checkpoint_id:
        raise ValueError("Cache and stage-one checkpoint identities differ")
    ids, features, labels, logits = (cache.get(key) for key in ("sample_ids", "features", "labels", "base_logits"))
    if (not isinstance(ids, list) or not ids
            or any(not isinstance(x, str) or not x.strip() for x in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Cache requires nonempty unique sample IDs")
    n = len(ids)
    if (not isinstance(features, torch.Tensor) or features.shape != (n, sum(model.dimensions.values()))
            or not features.is_floating_point() or not bool(torch.isfinite(features).all())
            or features.requires_grad):
        raise ValueError("Invalid cache features or width")
    if (not isinstance(labels, torch.Tensor) or labels.shape != (n,) or labels.dtype != torch.long
            or bool(((labels < 0) | (labels >= class_count)).any())):
        raise ValueError("Invalid cache labels")
    if (not isinstance(logits, torch.Tensor) or logits.shape != (n, class_count)
            or not logits.is_floating_point() or not bool(torch.isfinite(logits).all())):
        raise ValueError("Invalid cache base logits")


@torch.no_grad()
def replay_cache(model, cache, device, batch_size):
    model.eval()
    return torch.cat([model.forward_features(part.to(device))["logits"].cpu()
                      for part in cache["features"].split(batch_size)])


def fit_stage2(model, train_cache, dev_cache, device, config, class_count, *, seed, checkpoint_id, checkpoint_callback=None):
    for cache in (train_cache, dev_cache):
        validate_cache(model, cache, class_count, checkpoint_id=checkpoint_id)
    if set(train_cache["sample_ids"]) & set(dev_cache["sample_ids"]):
        raise ValueError("Train and Dev cache sample IDs overlap")
    model.enable_stage2()
    initial_logits = replay_cache(model, dev_cache, device, config["batch_size"])
    tol = model.config["verification"]
    torch.testing.assert_close(initial_logits, dev_cache["base_logits"], atol=tol["atol"], rtol=tol["rtol"])
    if not torch.equal(initial_logits.argmax(1), dev_cache["base_logits"].argmax(1)):
        raise ValueError("Initial Gate changed stage-one Dev predictions")
    names = stage2_scope(model)
    initial_gate, initial_head = cpu_state(model.gate), cpu_state(model.classifier[-1])
    frozen = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()
              if not key.startswith("gate.") and not key.startswith("classifier.3.")}
    train_loader = DataLoader(TensorDataset(train_cache["features"], train_cache["labels"]),
                              batch_size=config["batch_size"], shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    dev_loader = DataLoader(TensorDataset(dev_cache["features"], dev_cache["labels"]),
                            batch_size=config["batch_size"], shuffle=False)
    groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": config["stage2"]["lr"]}]
    result = _fit(model, train_loader, dev_loader, device, config, class_count,
                  make_optimizer(groups, config), cached=True, checkpoint_callback=checkpoint_callback)
    actual = model.state_dict()
    if any(not torch.equal(value, actual[key].detach().cpu()) for key, value in frozen.items()):
        raise ValueError("A frozen stage-two parameter or buffer changed")
    result["trainable_parameters"] = names
    result["initial_dev_max_logit_error"] = float((initial_logits-dev_cache["base_logits"]).abs().max())
    result["gate_updated"] = any(not torch.equal(value, model.gate.state_dict()[key].cpu())
                                  for key, value in initial_gate.items())
    result["lasthead_updated"] = any(not torch.equal(value, model.classifier[-1].state_dict()[key].cpu())
                                      for key, value in initial_head.items())
    if not result["gate_updated"] or not result["lasthead_updated"]:
        raise ValueError("Both Gate and final classifier must update in the selected checkpoint")
    return result
