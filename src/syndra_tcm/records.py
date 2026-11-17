"""JSONL validation shared by data preparation and model input."""
import json
from pathlib import Path
import unicodedata


SEGMENTATION_HINT = "Use LLM segmentation on detection first (scripts/segment_observations.py)."


def read_records(path, *, labeled, prepared):
    rows, ids = [], set()
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            location = f"{path}:{line_no}"
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f"{location} invalid JSON") from None
            if not isinstance(value, dict):
                raise ValueError(f"{location} must be an object")
            required = {"sample_id", "chief_complaint", "detection"}
            if prepared:
                required.add("observations")
            if labeled:
                required.add("label")
            missing = required - set(value)
            if missing:
                hint = " "+SEGMENTATION_HINT if "observations" in missing else ""
                raise ValueError(f"{location} missing {sorted(missing)}.{hint}")
            for key in ("chief_complaint", "detection"):
                if value[key] is None:
                    value[key] = ""
                if not isinstance(value[key], str):
                    raise ValueError(f"{location} {key} must be text")
            observations = value.get("observations", [])
            if not isinstance(observations, list) or any(not isinstance(x, str) for x in observations):
                raise ValueError(f"{location} observations must be a list of strings")
            value["observations"] = [x for x in observations
                                     if unicodedata.normalize("NFKC", x).strip()]
            if prepared and value["detection"].strip() and not value["observations"]:
                raise ValueError(f"{location} observations is empty for nonempty detection. {SEGMENTATION_HINT}")
            if not isinstance(value["sample_id"], str) or not value["sample_id"]:
                raise ValueError(f"{location} sample_id must be a nonempty string")
            if value["sample_id"] in ids:
                raise ValueError(f"{location} duplicate sample_id")
            if (labeled or "label" in value) and (type(value.get("label")) is not int or value["label"] < 0):
                raise ValueError(f"{location} label must be a nonnegative integer")
            ids.add(value["sample_id"])
            rows.append(value)
    if not rows:
        raise ValueError(f"{path}: input must contain at least one record")
    if prepared and not any(row["observations"] for row in rows):
        raise ValueError(f"{path}: all observations are empty. {SEGMENTATION_HINT}")
    return rows


def read_jsonl(path, *, labeled=True):
    return read_records(path, labeled=labeled, prepared=True)
