"""Prepare observation lists using an external prompt and a chat API."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from syndra_tcm.config import _read, load_private
from syndra_tcm.records import read_records

SEPARATOR = "<SEG>"


class RequestFailure(RuntimeError):
    def __init__(self, message, *, retryable):
        super().__init__(message)
        self.retryable = retryable


def load_settings(path):
    settings = _read(path)
    expected = {"timeout_seconds", "max_attempts", "retry_delay_seconds"}
    if set(settings) != expected:
        raise ValueError("Segmentation configuration requires timeout_seconds, max_attempts and retry_delay_seconds only")
    for key in ("timeout_seconds", "retry_delay_seconds"):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Expected finite number: segmentation.{key}")
    if settings["timeout_seconds"] <= 0 or settings["retry_delay_seconds"] < 0:
        raise ValueError("Segmentation timeout must be positive and retry delay nonnegative")
    if type(settings["max_attempts"]) is not int or settings["max_attempts"] <= 0:
        raise ValueError("segmentation.max_attempts must be a positive integer")
    return settings


def validate_observations(original, observations):
    if (not isinstance(observations, list)
            or any(not isinstance(observation, str) or not observation.strip()
                   for observation in observations)):
        raise ValueError("Invalid segmentation: observations must be a list of nonblank strings")
    if bool(original.strip()) != bool(observations):
        raise ValueError("Invalid segmentation: nonempty detection requires observations and empty detection requires an empty list")
    return observations


def parse_segmentation(original, response):
    if not isinstance(response, str):
        raise ValueError("Invalid segmentation: response must be text")
    return validate_observations(original, response.split(SEPARATOR) if response else [])


def _credentials(path):
    try:
        credentials = load_private(path)["llm"]["segmentation"]
    except Exception:
        raise ValueError("Cannot read private segmentation configuration; check its path and structure") from None
    if any(not isinstance(credentials[key], str) or not credentials[key].strip()
           for key in ("base_url", "api_key")):
        raise ValueError("Fill llm.segmentation.base_url and llm.segmentation.api_key in the local private configuration")
    try:
        parts = urlsplit(credentials["base_url"])
        valid = (parts.scheme in {"http", "https"} and bool(parts.netloc)
                 and not parts.query and not parts.fragment and not parts.username and not parts.password)
    except ValueError:
        valid = False
    if not valid or any(char in credentials["api_key"] for char in "\r\n"):
        raise ValueError("Invalid private segmentation connection settings")
    return credentials


def _http_segment(text, prompt, model, credentials, timeout, *, opener):
    endpoint = credentials["base_url"].rstrip("/")+"/chat/completions"
    body = {"model": model, "messages": [{"role": "system", "content": prompt},
                                         {"role": "user", "content": text}]}
    try:
        request = Request(endpoint, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                          headers={"Content-Type": "application/json",
                                   "Authorization": "Bearer "+credentials["api_key"]}, method="POST")
        with opener(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise RequestFailure(f"LLM request failed (HTTP {exc.code})",
                             retryable=exc.code == 429 or exc.code >= 500) from None
    except (URLError, TimeoutError):
        raise RequestFailure("LLM connection failed or timed out", retryable=True) from None
    except Exception as exc:
        raise RequestFailure(f"Cannot read LLM response ({type(exc).__name__})", retryable=False) from None
    try:
        choice = payload["choices"][0]
        if choice.get("finish_reason") not in ("stop", None):
            raise ValueError("Incomplete response")
        content = choice["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("Non-text response")
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        raise RequestFailure("LLM returned an incomplete or invalid response", retryable=False) from None
    return content


def _cache_key(text, prompt, model):
    identity = json.dumps([text, prompt, model], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _load_cache(path):
    cache = {}
    if not path.exists():
        return cache
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key, observations = row["key"], row["observations"]
                if (not isinstance(key, str) or not isinstance(observations, list)
                        or any(not isinstance(x, str) for x in observations)
                        or (key in cache and cache[key] != observations)):
                    raise ValueError("Invalid cache record")
            except (ValueError, KeyError, TypeError):
                raise ValueError(f"{path}:{line_no} invalid segmentation cache record") from None
            cache[key] = observations
    return cache


def _check_paths(output, cache, read_paths):
    if output.exists() or output.is_symlink():
        raise ValueError("Output already exists; choose a new output file")
    if cache.is_symlink():
        raise ValueError("Cache must not be a symbolic link")
    reads = [path.resolve() for path in read_paths]
    if output.resolve() in reads or cache.resolve() in reads or output.resolve() == cache.resolve():
        raise ValueError("Output and cache must not overwrite each other or any input/configuration file")
    if cache.exists() and any(path.exists() and cache.samefile(path) for path in read_paths):
        raise ValueError("Cache must not alias an input/configuration file")


def _write_output(rows, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                         prefix=".segmentation-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False)+"\n")
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare_observations(input_path, output_path, prompt_path, model, private_path, settings_path,
                         *, cache_path=None, segmenter=None, sleep=time.sleep):
    input_path, output, prompt_path = map(Path, (input_path, output_path, prompt_path))
    private_path, settings_path = map(Path, (private_path, settings_path))
    cache_path = Path(cache_path) if cache_path is not None else output.with_name(output.name+".segmentation-cache.jsonl")
    _check_paths(output, cache_path, [input_path, prompt_path, private_path, settings_path])
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Specify the LLM model name with --model")
    settings = load_settings(settings_path)
    prompt = prompt_path.read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError("The external prompt file must not be empty")
    rows = read_records(input_path, labeled=False, prepared=False)
    if not any(row["detection"].strip() for row in rows):
        raise ValueError(f"{input_path}: all detection texts are empty; no observations can be prepared")
    for index, row in enumerate(rows, 1):
        if SEPARATOR in row["detection"]:
            raise ValueError(f"{input_path}: record {index} detection contains the reserved segmentation separator")
        if row["observations"]:
            try:
                validate_observations(row["detection"], row["observations"])
            except ValueError as exc:
                raise ValueError(f"{input_path}: record {index}: {exc}") from None
    cache = _load_cache(cache_path)
    credentials = None
    report = {"records": len(rows), "requests": 0, "cache_hits": 0, "prepared": 0, "already_prepared": 0}
    for index, row in enumerate(rows, 1):
        text = row["detection"]
        if row["observations"]:
            report["already_prepared"] += 1
            continue
        if not text.strip():
            continue
        location = f"{input_path}: record {index}"
        key = _cache_key(text, prompt, model)
        if key in cache:
            try:
                row["observations"] = list(validate_observations(text, cache[key]))
            except ValueError:
                raise ValueError(f"{location}: cached observations have invalid format") from None
            report["cache_hits"] += 1
            continue
        if segmenter is None and credentials is None:
            credentials = _credentials(private_path)
        for attempt in range(settings["max_attempts"]):
            report["requests"] += 1
            try:
                response = (segmenter(text) if segmenter is not None else
                            _http_segment(text, prompt, model, credentials, settings["timeout_seconds"], opener=urlopen))
                break
            except RequestFailure as exc:
                if not exc.retryable or attempt+1 == settings["max_attempts"]:
                    raise ValueError(f"{location}: {exc}") from None
                sleep(settings["retry_delay_seconds"]*(attempt+1))
            except Exception as exc:
                raise ValueError(f"{location}: LLM request failed ({type(exc).__name__})") from None
        try:
            observations = parse_segmentation(text, response)
        except ValueError as exc:
            raise ValueError(f"{location}: {exc}") from None
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"key": key, "observations": observations}, ensure_ascii=False)+"\n")
        cache[key] = list(observations)
        row["observations"] = observations
        report["prepared"] += 1
    if not any(row["observations"] for row in rows):
        raise ValueError(f"{input_path}: all observations remain empty; LLM segmentation is required")
    _write_output(rows, output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare observations from detection using an external LLM prompt")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", default=str(ROOT/"config/segmentation.yaml"))
    parser.add_argument("--private-config", default=str(ROOT/"config/private_config.yaml"))
    parser.add_argument("--cache")
    args = parser.parse_args(argv)
    try:
        report = prepare_observations(args.input, args.output, args.prompt_file, args.model,
                                      args.private_config, args.config, cache_path=args.cache)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
