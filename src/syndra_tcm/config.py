"""Explicit public configuration and isolated, never-serialized connections."""
from copy import deepcopy
import json
import math
from pathlib import Path

def _validate_graph_output_dim(value):
    if value != "auto" and (type(value) is not int or value <= 0):
        raise ValueError('graph.output_dim must be "auto" or a positive integer')


def resolve_graph_output_dim(graph, hidden_size):
    if type(hidden_size) is not int or hidden_size <= 0:
        raise ValueError("BERT hidden size must be a positive integer")
    if hidden_size % graph["heads"]:
        raise ValueError("BERT hidden size must be divisible by graph.heads")
    output_dim = graph["output_dim"]
    _validate_graph_output_dim(output_dim)
    return hidden_size if output_dim == "auto" else output_dim


def _read(path):
    text = Path(path).read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        import yaml
        value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ValueError("Configuration must be a mapping")
    return value


def _merge(target, override, path=""):
    for key, value in override.items():
        name = f"{path}.{key}".strip(".")
        if name == "graph.output_dim":
            _validate_graph_output_dim(value)
            target[key] = value
            continue
        if key not in target:
            raise ValueError(f"Unknown public configuration key: {name}")
        previous = target[key]
        if isinstance(previous, dict):
            if not isinstance(value, dict):
                raise ValueError(f"Expected mapping: {name}")
            _merge(previous, value, name)
        else:
            numeric = isinstance(previous, float) and type(value) in (int, float)
            if not numeric and type(value) is not type(previous):
                raise ValueError(f"Configuration type mismatch: {name}")
            target[key] = value


def validate(config):
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    if "tfidf" in config:
        raise ValueError("Unsupported configuration: expected only chief-complaint and observation-graph branches")
    required = {
        "": "seed runtime data encoder graph gate classifier training verification",
        "runtime": "device output_dir num_workers pin_memory deterministic",
        "data": "train dev labels",
        "encoder": "pretrained_model local_files_only use_fast max_length padding truncation add_special_tokens dedup_unicode_form",
        "graph": "heads score_scale qk_norm_eps self_loop_weight output_dim negative_slope dropout",
        "gate": "projection_dim hidden_dim dropout layer_norm_eps gelu_approximate",
        "classifier": "hidden_dim dropout",
        "training": "batch_size weight_decay max_epochs patience optimizer stage1 stage2",
        "training.optimizer": "betas eps amsgrad",
        "training.stage1": "bert_lr other_lr",
        "training.stage2": "lr",
        "verification": "rtol atol gradient_rtol gradient_atol",
    }
    for path, keys in required.items():
        current = config
        for key in path.split(".") if path else ():
            if not isinstance(current, dict) or key not in current:
                raise ValueError("Missing configuration mapping: "+path)
            current = current[key]
        if not isinstance(current, dict):
            raise ValueError("Expected configuration mapping: "+path)
        unknown = set(current) - set(keys.split())
        if unknown:
            key = sorted(unknown, key=str)[0]
            name = f"{path}.{key}" if path else str(key)
            raise ValueError("Unknown public configuration key: "+name)
        for key in keys.split():
            if key not in current:
                name = f"{path}.{key}" if path else key
                raise ValueError("Missing configuration key: "+name)

    for section, keys in (("runtime", "pin_memory deterministic"),
                          ("encoder", "local_files_only use_fast truncation add_special_tokens")):
        for key in keys.split():
            if type(config[section][key]) is not bool:
                raise ValueError("Expected boolean: "+section+"."+key)
    if type(config["training"]["optimizer"]["amsgrad"]) is not bool:
        raise ValueError("Expected boolean: training.optimizer.amsgrad")
    for section, keys in (("runtime", "device output_dir"), ("data", "train dev labels"),
                          ("encoder", "pretrained_model")):
        for key in keys.split():
            if not isinstance(config[section][key], str) or not config[section][key].strip():
                raise ValueError("Expected nonempty text: "+section+"."+key)

    def number(path, *, positive=False, integer=False, probability=False):
        current = config
        for key in path.split("."):
            current = current[key]
        if type(current) not in (int, float) or not math.isfinite(current):
            raise ValueError(f"Expected finite number: {path}")
        if integer and type(current) is not int:
            raise ValueError(f"Expected integer: {path}")
        if positive and current <= 0:
            raise ValueError(f"Expected positive number: {path}")
        if probability and not 0 <= current < 1:
            raise ValueError(f"Expected dropout in [0,1): {path}")

    number("seed", integer=True)
    if config["seed"] < 0:
        raise ValueError("seed must be nonnegative")
    for path in ("encoder.max_length", "graph.heads", "gate.projection_dim",
                 "gate.hidden_dim", "classifier.hidden_dim", "training.batch_size",
                 "training.max_epochs", "training.patience"):
        number(path, positive=True, integer=True)
    _validate_graph_output_dim(config["graph"]["output_dim"])
    for path in ("graph.score_scale", "graph.qk_norm_eps", "graph.self_loop_weight",
                 "gate.layer_norm_eps", "training.optimizer.eps",
                 "training.stage1.bert_lr", "training.stage1.other_lr", "training.stage2.lr"):
        number(path, positive=True)
    for path in ("graph.dropout", "gate.dropout", "classifier.dropout"):
        number(path, probability=True)
    number("training.weight_decay")
    number("graph.negative_slope")
    number("runtime.num_workers", integer=True)
    if config["training"]["weight_decay"] < 0 or config["runtime"]["num_workers"] < 0:
        raise ValueError("weight_decay and num_workers must be nonnegative")
    if config["encoder"]["padding"] != "longest":
        raise ValueError("Encoder requires dynamic longest padding")
    if config["encoder"]["dedup_unicode_form"] != "NFKC":
        raise ValueError("Observation node keys require NFKC normalization")
    if config["graph"]["negative_slope"] < 0:
        raise ValueError("LeakyReLU negative_slope must be nonnegative")
    if not config["encoder"]["truncation"] or not config["encoder"]["add_special_tokens"]:
        raise ValueError("BERT inputs require truncation and special tokens")
    if config["gate"]["gelu_approximate"] != "none":
        raise ValueError("gate.gelu_approximate must be none")
    if config["training"]["optimizer"]["amsgrad"]:
        raise ValueError("training.optimizer.amsgrad must be false")
    if not config["encoder"]["use_fast"]:
        raise ValueError("encoder.use_fast must be true")
    betas = config["training"]["optimizer"]["betas"]
    if not isinstance(betas, list) or len(betas) != 2:
        raise ValueError("AdamW needs two betas")
    if any(type(v) not in (int, float) or not 0 <= v < 1 for v in betas):
        raise ValueError("Invalid AdamW betas")
    for key in ("rtol", "atol", "gradient_rtol", "gradient_atol"):
        number(f"verification.{key}", positive=True)
    return config


def load_config(default_path, override_path=None):
    """Load and validate public settings and an optional override."""
    config = _read(default_path)
    def check(mapping):
        for key, value in mapping.items():
            if key.lower() in {"api_key", "base_url", "password", "token", "secret"}:
                raise ValueError("Connection secrets must be in private_config")
            if isinstance(value, dict):
                check(value)
    check(config)
    validate(config)
    if override_path is not None:
        _merge(config, _read(override_path))
    return validate(config)


def load_private(path):
    """Only preparation commands may call this. Never attach it to checkpoints."""
    value = _read(path)
    expected = {"llm": {"augmentation": {"base_url": "", "api_key": ""},
                        "segmentation": {"base_url": "", "api_key": ""}}}
    _merge(expected, value)
    return expected


def write_public(config, path):
    validate(config)
    Path(path).write_text(json.dumps(deepcopy(config), ensure_ascii=False, indent=2)
                          + "\n", encoding="utf-8")
