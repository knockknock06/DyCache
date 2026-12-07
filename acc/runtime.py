"""Run Table II inference for LongChat, Llama-3.1, and Mistral."""
import ast
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import socket
import sys
import time
from types import SimpleNamespace

from prepare import gqa_tokenizer
from protocol import (
    CAP, LONGBENCH, LONGCHAT_NAME, MODEL_IDS, NATIVE, ROOT, cell_key,
    claim, read_json, read_jsonl, sha256, shard_paths, token_sha, write_json,
)

ENVIRONMENTS = {
    "longchat": {
        "cuda": "12.4",
        "versions": {"torch": "2.5.0", "transformers": "4.45.2", "tokenizers": "0.20.3",
                     "datasets": "3.0.1", "accelerate": "1.0.1", "flash-attn": "2.6.3"},
    },
    "gqa": {
        "cuda": "12.1",
        "versions": {"torch": "2.4.0", "transformers": "4.38.2", "tokenizers": "0.15.2",
                     "datasets": "2.19.2", "accelerate": "0.32.1"},
    },
}


def verify_environment(scope):
    import torch

    environment = ENVIRONMENTS[scope]
    versions = {package: version(package).split("+")[0] for package in environment["versions"]}
    if versions != environment["versions"] or torch.version.cuda != environment["cuda"]:
        raise RuntimeError(f"Use the {scope} environment from scripts/setup.sh. "
                           f"Detected CUDA build {torch.version.cuda} and {versions}.")
    return torch


def gpu_environment(scope):
    if not os.environ.get("SLURM_JOB_ID") and "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise RuntimeError("Use a Slurm GPU allocation or set CUDA_VISIBLE_DEVICES to your allocated GPU(s).")
    torch = verify_environment(scope)
    torch.set_num_threads(2)
    count = torch.cuda.device_count()
    allowed = (1, 2) if scope == "longchat" else (1,)
    if count not in allowed:
        raise RuntimeError(f"{scope} expects {allowed} visible CUDA device count(s). Found {count}.")
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        expected = ((torch.arange(65536) % 4096) + 1).to(dtype)
        for source in range(count):
            for target in range(count):
                actual = expected.to(f"cuda:{source}").to(f"cuda:{target}").cpu()
                if not torch.equal(actual, expected):
                    raise RuntimeError(f"CUDA transfer mismatch {source} -> {target} for {dtype}")
    print("CUDA device and transfer checks passed:", [torch.cuda.get_device_name(i) for i in range(count)])
    return torch


def native_mistral_predictor():
    # Use the original LongBench prediction and seed functions without the distributed CLI.
    import numpy
    import torch
    from tqdm import tqdm

    source = LONGBENCH / "pred.py"
    tree = ast.parse(source.read_text())
    names = {"get_pred", "build_chat", "post_process", "seed_everything"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = dict(torch=torch, np=numpy, random=random, json=json, tqdm=tqdm,
                     dist=SimpleNamespace(destroy_process_group=lambda: None))
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


def load_cskv(model_name, model, factors):
    sys.path.insert(0, str(ROOT / "vendor" / "cskv"))
    from cskv_src.cskv_wrapper import get_cskv_model

    root = Path(factors["root"])
    for file, expected in factors["files"].items():
        if sha256(root / file) != expected:
            raise ValueError(f"Checkpoint changed after prepare: {root / file}")
    if model_name == "llama":
        from evaluation.cskv_llama31 import patch_cskv_classes
        patch_cskv_classes()
    options = SimpleNamespace(model_id=MODEL_IDS[model_name], k_density=0.5, v_density=0.5,
        k_bits=16, v_bits=16, use_asvd=True, use_init_params=False, use_window=True, q_window_size=32,
        kv_ckpt_root_path=str(root / "checkpoints"), asvd_calib_root=str(root / "asvd"), attn_impl="sdpa")
    model = get_cskv_model(model, options).eval()
    if not all(layer.self_attn.k_compressed_dim == layer.self_attn.v_compressed_dim == 512
               for layer in model.model.layers):
        raise ValueError("Unexpected CSKV projection rank")
    return model


class GQA:
    def __init__(self, run, plan, model_name, compressed, identity, torch):
        from evaluation.cskv_quest import install, set_budget
        from transformers import AutoConfig, AutoModelForCausalLM, set_seed

        set_seed(42)
        self.run, self.model_name, self.torch = run, model_name, torch
        self.set_budget, self.inputs = set_budget, {}
        self.path = plan["model_paths"][model_name]
        self.tokenizer = gqa_tokenizer(model_name, self.path)
        self.prompts = read_json(LONGBENCH / "config" / "dataset2prompt.json")
        self.limits = read_json(LONGBENCH / "config" / "dataset2maxlen.json")
        if model_name == "llama":
            from evaluation.cskv_llama31 import install_quest, load

            self.model = load(self.path)
            if compressed:
                self.model = load_cskv(model_name, self.model, plan["factors"][model_name])
            install_quest(self.model, None)
        else:
            self.native = native_mistral_predictor()
            self.native["seed_everything"](42)
            config = AutoConfig.from_pretrained(self.path, local_files_only=True)
            config.max_position_embeddings = 32768
            self.model = AutoModelForCausalLM.from_pretrained(
                self.path, config=config, torch_dtype=torch.float16, device_map="auto",
                attn_implementation="sdpa", local_files_only=True,
            ).eval()
            if compressed:
                self.model = load_cskv(model_name, self.model, plan["factors"][model_name])
            install(self.model, None)
            self.quest_forwards = [layer.self_attn.forward for layer in self.model.model.layers]
            self.native["load_model_and_tokenizer"] = lambda *_: (self.model, self.tokenizer)
            scratch = run / "scratch" / identity
            scratch.mkdir(parents=True, exist_ok=True)
            self.temp_output = scratch / "mistral.jsonl"

    def activate(self, budget, task):
        self.set_budget(self.model, budget)
        if self.model_name == "mistral":
            plain = budget is None and task in ("qasper", "gov_report")
            for layer, patched in zip(self.model.model.layers, self.quest_forwards):
                attention = layer.self_attn
                attention.forward = attention.quest_native_forward if plain else patched

    def _mistral_predict(self, task, item):
        captured = {}
        generate = self.model.generate

        def capture_generation(*args, **kwargs):
            output = generate(*args, **kwargs)
            ids = kwargs["input_ids"][0].tolist()
            captured["input_sha256"] = token_sha(ids)
            captured["generated_ids"] = output[0, len(ids):].tolist()
            return output

        self.model.generate = capture_generation
        self.temp_output.write_text("")
        model_id = MODEL_IDS[self.model_name]
        try:
            self.native["get_pred"](0, 1, [item["row"]], CAP, self.limits[task],
                self.prompts[task], task, "cuda", model_id, {model_id: self.path}, str(self.temp_output))
        finally:
            self.model.generate = generate
        row, = read_jsonl(self.temp_output)
        if self.tokenizer.decode(captured["generated_ids"], skip_special_tokens=True) != row["pred"]:
            raise ValueError("The native Mistral postprocessor changed the decoded text")
        return row, captured

    def predict(self, task, index):
        if task not in self.inputs:
            self.inputs[task] = read_json(self.run / "inputs" / self.model_name / f"{task}.json")
        item = self.inputs[task][index]
        source = item["row"]
        self.torch.cuda.empty_cache()
        if self.model_name == "llama":
            ids = self.torch.tensor([item["input_ids"]], device="cuda")
            with self.torch.inference_mode():
                output = self.model.generate(
                    input_ids=ids, attention_mask=self.torch.ones_like(ids), max_new_tokens=self.limits[task],
                    do_sample=False, pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.model.generation_config.eos_token_id, use_cache=True,
                )[0, len(item["input_ids"]):].tolist()
            row = dict(pred=self.tokenizer.decode(output, skip_special_tokens=True))
            captured = dict(input_sha256=token_sha(item["input_ids"]), generated_ids=output)
        else:
            row, captured = self._mistral_predict(task, item)
        if captured["input_sha256"] != item["input_sha256"]:
            raise ValueError(f"Prompt token IDs differ between preparation and inference: {task}/{index}")
        return dict(pred=row["pred"], answers=source["answers"], length=source["length"],
                    all_classes=source["all_classes"], doc_id=source["_id"], **captured)


class LongChat:
    def __init__(self, run, plan):
        self.args = SimpleNamespace(quest=True, token_budget=2048, chunk_size=16)
        sys.path.insert(0, str(NATIVE))
        bench = NATIVE / "evaluation" / "LongBench"
        self.native = self._load(bench / "pred.py")
        self.samsum = self._load(bench / "pred_samsum.py")
        self.native["seed_everything"](42)
        self.model, self.tokenizer = self.native["load_model_and_tokenizer"](
            plan["model_paths"]["longchat"], LONGCHAT_NAME, "cuda"
        )
        from evaluation import quest_attention
        if Path(quest_attention.__file__).resolve() != NATIVE / "evaluation" / "quest_attention.py":
            raise RuntimeError("LongChat did not load the bundled native Quest attention")
        self.layers = [layer for layer in self.model.modules() if hasattr(layer, "layer_id")]
        if sorted(layer.layer_id for layer in self.layers) != list(range(32)):
            raise RuntimeError("Expected 32 native LongChat attention layers")
        from longchat_restore import with_prompt_restore

        self.dense_forward = [layer.flash_forward for layer in self.layers]
        self.quest_forward = [layer.forward for layer in self.layers]
        self.restore_forward = [
            with_prompt_restore(layer, forward) if layer.layer_id >= 2 else forward
            for layer, forward in zip(self.layers, self.quest_forward)
        ]
        self.prompts = read_json(bench / "config" / "dataset2prompt.json")
        self.limits = read_json(bench / "config" / "dataset2maxlen.json")
        self.run, self.source = run, {}
        print("LongChat device map:", self.model.hf_device_map, flush=True)

    def _load(self, path):
        namespace = dict(__name__="table2_longchat", args=self.args)
        exec(compile(path.read_bytes(), str(path), "exec"), namespace)
        return namespace

    def activate(self, budget, restore):
        if restore:
            forwards = self.restore_forward
        else:
            forwards = self.dense_forward if budget is None else self.quest_forward
        for layer, forward in zip(self.layers, forwards):
            layer.token_budget = budget
            layer.forward = forward

    def predict(self, task, index):
        if task not in self.source:
            self.source[task] = read_jsonl(self.run / "data" / f"{task}.jsonl")
        source = self.source[task][index]
        predictor = self.samsum if task == "samsum" else self.native
        row, = predictor["get_pred"](self.model, self.tokenizer, [source], CAP, self.limits[task],
                                     self.prompts[task], task, "cuda", LONGCHAT_NAME)
        for key in ("answers", "length", "all_classes"):
            if row[key] != source[key]:
                raise ValueError(f"Native metadata differs from raw data: {task}/{index}/{key}")
        return row


def resume_shard(path):
    if not path.exists():
        return []
    # An interrupted write can only leave an incomplete final line.
    with path.open("r+b") as stream:
        payload = stream.read()
        if payload and not payload.endswith(b"\n"):
            stream.truncate(payload.rfind(b"\n") + 1)
    return read_jsonl(path)


def run_worker(run, scope, model, shard_index=0, shard_count=1):
    plan = read_json(run / "plan.json")
    pending = list(shard_paths(run, plan, scope, model))
    if not pending:
        raise ValueError(f"No planned shards for {scope} {model or ''}")
    pending = pending[shard_index::shard_count]
    if not pending:
        print(f"No shards assigned to worker {shard_index}", flush=True)
        return
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="2", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    torch = gpu_environment(scope)
    identity = f"{socket.gethostname().split('.')[0]}-{os.getpid()}"
    active = generator = None
    while pending:
        pending = [job for job in pending if not job[3].with_suffix(".done").exists()]
        candidates = sorted(pending, key=lambda job: (job[0]["model"], job[0]["compressed"]) != active)
        for cell, start, stop, path in candidates:
            with claim(path) as owned:
                if not owned:
                    continue
                group = cell["model"], cell["compressed"]
                if group != active:
                    del generator
                    gc.collect()
                    torch.cuda.empty_cache()
                    generator = (LongChat(run, plan) if scope == "longchat"
                                 else GQA(run, plan, *group, identity, torch))
                    active = group
                if scope == "longchat":
                    generator.activate(cell["budget"], cell["condition"].startswith("dycache-quest"))
                else:
                    generator.activate(cell["budget"], cell["task"])
                output = path.with_suffix(".jsonl")
                previous = [row["sample_id"] for row in resume_shard(output)]
                if previous != list(range(start, start + len(previous))) or len(previous) > stop - start:
                    raise ValueError(f"Invalid saved shard: {output}")
                for index in range(start + len(previous), stop):
                    began = time.monotonic()
                    row = generator.predict(cell["task"], index)
                    row.update(sample_id=index, seconds=time.monotonic() - began, worker=identity)
                    with output.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(cell_key(cell), index, round(row["seconds"], 2), flush=True)
                write_json(path.with_suffix(".done"), dict(start=start, stop=stop, worker=identity))
                break
        else:
            if pending:
                time.sleep(5)
    print(f"All planned {scope} {model or ''} shards are complete", flush=True)
