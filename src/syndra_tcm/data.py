"""Portable JSONL records and graph batches for frozen observations."""
import json
import re
import unicodedata

import torch
from torch.utils.data import Dataset
import dgl
from .records import read_jsonl




class CaseDataset(Dataset):
    def __init__(self, rows):
        self.rows = list(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return {
            "sample_id": str(row["sample_id"]),
            "label": int(row.get("label", -1)),
            "chief_complaint": str(row["chief_complaint"] or ""),
            "detection": str(row["detection"] or ""),
            "observations": list(row["observations"]),
        }


def _full_graph(node_count):
    source = [i for i in range(node_count) for _ in range(node_count)]
    target = [j for _ in range(node_count) for j in range(node_count)]
    return dgl.graph((source, target), num_nodes=node_count)


class CaseCollator:
    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.config = config

    def tokenize(self, texts):
        return self.tokenizer(texts, padding=self.config["padding"],
                              truncation=self.config["truncation"],
                              max_length=self.config["max_length"], return_tensors="pt",
                              add_special_tokens=self.config["add_special_tokens"])

    def __call__(self, rows):
        complaints = [row["chief_complaint"] for row in rows]
        complaint = self.tokenize(complaints)
        presence = torch.tensor([bool(text.strip()) for text in complaints], dtype=torch.bool)
        node_texts = [text for row in rows for text in row["observations"]]
        node_tokens = self.tokenize(node_texts) if node_texts else {
                                         "input_ids": torch.empty((0, self.config["max_length"]), dtype=torch.long),
                                         "attention_mask": torch.empty((0, self.config["max_length"]), dtype=torch.long),
                                     }
        first = []
        seen = {}
        inverse = []
        for text in node_texts:
            key = re.sub(r"\s+", " ", unicodedata.normalize(self.config["dedup_unicode_form"], text).strip())
            if key not in seen:
                seen[key] = len(first)
                first.append(len(inverse))
            inverse.append(seen[key])
        graph = dgl.batch([_full_graph(len(row["observations"])) for row in rows])
        return {
            "complaint": {key: value.long() for key, value in complaint.items()},
            "presence": presence,
            "nodes": {key: value.long() for key, value in node_tokens.items()},
            "first_indices": torch.tensor(first, dtype=torch.long),
            "inverse": torch.tensor(inverse, dtype=torch.long),
            "graph": graph,
            "labels": torch.tensor([row["label"] for row in rows], dtype=torch.long),
            "sample_ids": [row["sample_id"] for row in rows],
        }


def to_device(batch, device):
    if isinstance(batch, dict):
        return {key: to_device(value, device) for key, value in batch.items()}
    if isinstance(batch, torch.Tensor) or isinstance(batch, dgl.DGLGraph):
        return batch.to(device)
    return batch


def case_signature(rows):
    """Bind checkpoints to row content and order without saving clinical text."""
    import hashlib
    digest = hashlib.sha256()
    for row in rows:
        relevant = {key: row[key] for key in ("sample_id", "label", "chief_complaint", "detection", "observations")}
        digest.update(json.dumps(relevant, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()
