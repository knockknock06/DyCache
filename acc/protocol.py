"""Frozen Table II configuration and portable asset handling."""
from array import array
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import sys

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
REFERENCE = ROOT / "reference"
NATIVE = ROOT / "native"
LONGBENCH = ROOT / "vendor" / "longbench"
TASKS = ("qasper", "gov_report", "repobench-p", "samsum")
MODELS = ("longchat", "llama", "mistral")
BUDGETS = (1024, 2048)
CAP = 31500
MODEL_IDS = {"llama": "Llama-3.1-8B-Instruct", "mistral": "Mistral-7B-Instruct-v0.2"}
LONGCHAT_NAME = "longchat-v1.5-7b-32k"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def token_sha(ids):
    values = array("I", ids)
    if sys.byteorder != "little":
        values.byteswap()
    return hashlib.sha256(values.tobytes()).hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_manifest():
    return read_json(ASSETS / "manifest.json")


def model_path(model, download=False):
    entry = read_manifest()["models"][model]
    override = os.getenv(f"ACC_MODEL_{model.upper()}")
    if override:
        path = Path(override).expanduser().resolve()
    else:
        from huggingface_hub import snapshot_download
        try:
            path = Path(snapshot_download(
                entry["repo"], revision=entry["revision"], local_files_only=not download,
                allow_patterns=[*entry["files"], *entry["weight_shards"]],
            ))
        except Exception as error:
            raise RuntimeError(
                f"Could not find {entry['repo']} at {entry['revision']}. "
                f"Run table2.py assets --download or set ACC_MODEL_{model.upper()}."
            ) from error
    for filename, expected in entry["files"].items():
        if not (path / filename).is_file() or sha256(path / filename) != expected:
            raise ValueError(f"Missing or mismatched {model} snapshot file: {path / filename}")
    for filename in entry["weight_shards"]:
        if not (path / filename).is_file():
            raise FileNotFoundError(path / filename)
    return path


def dataset_archive(download=False):
    entry = read_manifest()["dataset"]
    if override := os.getenv("ACC_LONGBENCH_ARCHIVE"):
        path = Path(override).expanduser().resolve()
    else:
        from huggingface_hub import hf_hub_download
        try:
            path = Path(hf_hub_download(entry["repo"], entry["filename"], repo_type="dataset",
                revision=entry["revision"], local_files_only=not download))
        except Exception as error:
            raise RuntimeError(
                "Could not find the pinned LongBench archive. Run table2.py assets --download "
                "or set ACC_LONGBENCH_ARCHIVE to the original data.zip."
            ) from error
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"Wrong LongBench archive: {path}")
    return path


def factor_root(model):
    expected = read_manifest()["factors"][model]
    for name, digest in expected.items():
        if sha256(ASSETS / name) != digest:
            raise ValueError(f"Factor does not match its manifest: {ASSETS / name}")
    return ASSETS, expected


def conditions(model):
    budgets = (*BUDGETS, None) if model == "longchat" else (None, *BUDGETS)
    for budget in budgets:
        yield ("original-dense" if budget is None else f"original-quest{budget}"), budget, False
    for budget in BUDGETS:
        if model == "longchat":
            yield f"dycache-quest{budget}", budget, False
        else:
            yield f"cskv-quest{budget}", budget, True


def selected_cells(models, profile, smoke_id):
    sample = read_json(REFERENCE / "sampling.json")["selection"]
    task_counts = {task: info["count"] for task, info in read_manifest()["dataset"]["tasks"].items()}
    for model in models:
        for condition, budget, compressed in conditions(model):
            if profile == "sampled":
                sample_condition = f"original-quest{budget}" if condition.startswith("dycache-quest") else condition
                tasks = sample[model][sample_condition]
            else:
                tasks = TASKS if profile == "full" else ("qasper",)
            for task in tasks:
                yield dict(model=model, condition=condition, budget=budget, compressed=compressed,
                           task=task, start=smoke_id if profile == "smoke" else 0,
                           stop=smoke_id + 1 if profile == "smoke" else task_counts[task])


def neural_scope(model):
    return "longchat" if model == "longchat" else "gqa"


def cell_key(cell):
    return "/".join(cell[key] for key in ("model", "condition", "task"))


def archived_scores():
    with (REFERENCE / "archive_audit.csv").open(newline="", encoding="utf-8") as stream:
        return {"/".join(row[k] for k in ("model", "method", "dataset")): row for row in csv.DictReader(stream)}


def shard_paths(run, plan, scope, model=None):
    for cell in plan["cells"]:
        if neural_scope(cell["model"]) != scope or (model and cell["model"] != model):
            continue
        directory = run / "predictions" / cell_key(cell)
        for start in range(cell["start"], cell["stop"], 12):
            stop = min(start + 12, cell["stop"])
            yield cell, start, stop, directory / f"{start:04d}-{stop:04d}"


@contextmanager
def claim(path):
    with path.with_suffix(".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield not path.with_suffix(".done").exists()
