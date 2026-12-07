"""Simulate decode compute at the operating points used in Figs. 8–11."""

import csv
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

from baselines import DY_CACHE_BW, METHODS, MODELS, NPU_HZ, kv_hidden
from core.simulator_gqa_model_sweep import GQAModelSweep
from fixed_batch import compute_components_ms, make_args
from llm_hkv_model_sweep_throughput import ModelShape, compute_per_layer, method_restore
import capacity
import decode_step


WORKLOADS = Path(__file__).resolve().parents[1] / "inputs" / "simulator_workloads.csv"


@dataclass(frozen=True)
class Point:
    figure: int
    method: str
    model: ModelShape
    array_size: int
    prompt: int
    context: int
    budget: int
    batch: int
    memory_gb: float
    fixed_gb: float
    weight_gb: float
    base_compute_ms: float = 0.0
    total_ms: float = 0.0
    components: dict | None = None

    @property
    def compute_method(self):
        return "Full KV Sparse Compute" if self.method in METHODS else self.method

    @property
    def case(self):
        if self.figure == 9:
            return self.model.name
        if self.figure == 10:
            return self.context - self.prompt
        return self.context

    @property
    def capacity_gb(self):
        return self.memory_gb - self.weight_gb if self.figure == 11 else None

    @property
    def key(self):
        return self.figure, self.budget, self.case, self.method, self.capacity_gb, self.batch

    @property
    def throughput(self):
        return 1000 * self.batch / self.total_ms if self.batch else 0.0

    @property
    def full_kv_bytes_per_token(self):
        return 4 * kv_hidden(self.model) * self.model.num_layers * self.batch


def workload_points(figure, array_size):
    with WORKLOADS.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["figure"]) != figure:
                continue
            yield Point(figure, row["method"], MODELS[row["model"]], array_size,
                        int(row["prompt_tokens"]), int(row["context_tokens"]),
                        int(row["attention_budget_tokens"]), int(row["batch"]),
                        float(row["total_device_budget_GB"]), float(row["fixed_device_overhead_GB"]),
                        float(row["weight_GB"]))


def fixed_batch_point(point, comp, cache):
    cli = SimpleNamespace(
        seq_len=point.context, array_height=point.array_size, array_width=point.array_size,
        frequency_mhz=NPU_HZ / 1e6, bytes_per_element=2,
        ssd_bandwidth_gb_s=DY_CACHE_BW, ours_restore_per_request=80,
    )
    args = make_args(cli, point.budget)
    parts = compute_components_ms(args, comp, cache, point.model, point.batch, point.compute_method)
    base = sum(parts[name] for name in ("Projections", "Attention", "MLP"))
    return replace(point, base_compute_ms=base, total_ms=sum(parts.values()), components=parts)


def model_point(point, comp, cache):
    gqa = point.model.num_heads != point.model.num_kv_heads
    args = SimpleNamespace(
        seq_len=point.context, attention_budget=point.budget, frequency=NPU_HZ,
        kv_fraction=point.budget / 10000, ours_restore_per_request=25 if gqa else 80,
    )
    method = point.compute_method
    if gqa:
        base = GQAModelSweep(args, point.model, comp, cache).compute_ms(method, point.batch)
    else:
        cycles = compute_per_layer(args, comp, cache, point.model, point.batch, method, method_restore(args, method))
        base = cycles * point.model.num_layers / NPU_HZ * 1000
    return replace(point, base_compute_ms=base, total_ms=base)


def decode_point(point, comp, cache):
    model = point.model
    args = SimpleNamespace(
        hidden_size=model.hidden_size, num_heads=model.num_heads, num_kv_heads=model.num_kv_heads,
        num_layers=model.num_layers, intermediate_size=model.intermediate_size,
        attention_budget=point.budget, prompt_seq_len=point.prompt,
        kv_fraction=.1 if point.budget == 1024 else .2,
        ours_restore_per_request=None, without_ours_restore_per_request=None,
    )
    base = decode_step.compute_ms(args, comp, cache, NPU_HZ, point.case, point.compute_method, point.batch)
    return replace(point, base_compute_ms=base, total_ms=base)


def capacity_point(point, comp, cache):
    args = capacity.Args()
    args.frequency = NPU_HZ
    method = point.compute_method
    restore = capacity.restore_for(args, point.context, method)
    if not point.batch:
        storage = capacity.storage_for(args, point.context, method, restore, 1)
        if storage["total_device_bytes"] <= point.capacity_gb * 1e9:
            raise ValueError(f"Operating point is feasible with a positive batch: {point.key}")
        return point

    cycles = capacity.compute_per_layer(comp, cache, args, point.context, point.batch, method, restore)
    base = capacity.compute_ms_total(args, cycles, 0.0)
    return replace(point, base_compute_ms=base, total_ms=base)


def simulate(figure, array_size, timing):
    compute = {8: fixed_batch_point, 9: model_point, 10: decode_point, 11: capacity_point}[figure]
    cache = {}
    return [compute(point, timing.comp, cache) for point in workload_points(figure, array_size)]
