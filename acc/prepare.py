"""Prepare LongBench-E rows and reproduce the original model-specific prompts."""
import hashlib
from pathlib import Path
import shutil
import tempfile
import zipfile

from protocol import (
    CAP, LONGBENCH, TASKS, cell_key, dataset_archive, factor_root, model_path,
    read_json, read_jsonl, read_manifest, selected_cells, token_sha, write_json,
)


def gqa_tokenizer(model, path):
    from transformers import AutoTokenizer

    if model == "llama":
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            str(path), use_fast=True, padding_side="left", from_slow=True, local_files_only=True
        )
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def asset_paths(models, download=False):
    archive = dataset_archive(download)
    paths = {model: model_path(model, download) for model in models}
    print(f"LongBench-E archive: {archive}", flush=True)
    for model, path in paths.items():
        print(f"{model}: {path}", flush=True)
    return archive, paths


def prepare_input(model, tokenizer, index, row, template):
    prompt = template.format(**row)
    if model == "llama":
        ids = tokenizer(prompt, add_special_tokens=False).input_ids
        truncated = len(ids) > CAP - 256
        if truncated:
            half = (CAP - 256) // 2
            prompt = tokenizer.decode(ids[:half], skip_special_tokens=True) + tokenizer.decode(ids[-half:], skip_special_tokens=True)
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                             add_generation_prompt=True, tokenize=True)
        if len(ids) > CAP or ids.count(tokenizer.bos_token_id) != 1:
            raise ValueError(f"Llama chat template produced invalid input for row {index}")
    else:
        # LongBench's build_chat leaves the prompt unchanged for Mistral.
        ids = tokenizer(prompt).input_ids
        truncated = len(ids) > CAP
        if truncated:
            half = CAP // 2
            prompt = tokenizer.decode(ids[:half], skip_special_tokens=True) + tokenizer.decode(ids[-half:], skip_special_tokens=True)
            ids = tokenizer(prompt).input_ids
    return dict(sample_id=index, row=row, input_ids=ids if model == "llama" else None,
                input_sha256=token_sha(ids), truncated=truncated)


def build_run(run, models, profile, smoke_id):
    if run.exists():
        raise FileExistsError(f"Use a new directory for prepare: {run}. For an existing run, rerun worker.")
    if not 0 <= smoke_id < read_manifest()["dataset"]["tasks"]["qasper"]["count"]:
        raise ValueError("The smoke sample ID is outside the Qasper split.")
    if any(model != "longchat" for model in models):
        from runtime import verify_environment
        verify_environment("gqa")

    archive, paths = asset_paths(models)
    factors = {}
    for model in models:
        if model != "longchat":
            root, checksums = factor_root(model)
            factors[model] = dict(root=str(root), files=checksums)

    cells = list(selected_cells(models, profile, smoke_id))
    templates = read_json(LONGBENCH / "config" / "dataset2prompt.json")
    dataset = read_manifest()["dataset"]["tasks"]
    run.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{run.name}-", dir=run.parent) as temp:
        staging = Path(temp) / "run"
        staging.mkdir()
        (staging / "data").mkdir()
        with zipfile.ZipFile(archive) as bundle:
            for task in TASKS:
                payload = bundle.read(f"data/{task}_e.jsonl")
                if hashlib.sha256(payload).hexdigest() != dataset[task]["sha256"]:
                    raise ValueError(f"Pinned LongBench-E split failed checksum: {task}")
                (staging / "data" / f"{task}.jsonl").write_bytes(payload)
        for model in models:
            if model == "longchat":
                continue
            tokenizer = gqa_tokenizer(model, paths[model])
            for task in dict.fromkeys(cell["task"] for cell in cells if cell["model"] == model):
                rows = read_jsonl(staging / "data" / f"{task}.jsonl")
                if len(rows) != dataset[task]["count"]:
                    raise ValueError(f"Incorrect number of records for {task}")
                print(f"Preparing {model} {task}", flush=True)
                prepared = [prepare_input(model, tokenizer, index, row, templates[task])
                            for index, row in enumerate(rows)]
                write_json(staging / "inputs" / model / f"{task}.json", prepared)
        for cell in cells:
            (staging / "predictions" / cell_key(cell)).mkdir(parents=True)
        plan = dict(protocol_version=1, profile=profile, models=list(models), cells=cells,
                    model_paths={key: str(path) for key, path in paths.items()}, factors=factors,
                    predictions=sum(cell["stop"] - cell["start"] for cell in cells))
        write_json(staging / "plan.json", plan)
        if run.exists():
            raise FileExistsError(run)
        shutil.move(str(staging), str(run))
    print(f"Prepared {len(cells)} cells and {plan['predictions']:,} predictions in {run}", flush=True)
