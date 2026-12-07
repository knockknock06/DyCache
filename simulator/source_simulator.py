"""Re-simulate the original operating points at their recorded batch sizes."""

from dataclasses import dataclass
import math
from types import SimpleNamespace

import pandas as pd

from baselines import FINAL, GB, MODELS, NPU_HZ, kv_hidden
from core.simulator_gqa_model_sweep import GQAModelSweep
from fixed_batch import compute_components_ms, make_args
from llm_hkv_model_sweep_throughput import compute_per_layer, method_restore
import capacity
import decode_step


@dataclass(frozen=True)
class SourcePoint:
    figure: int
    method: str
    model: str
    budget: int
    batch: int
    case: int | str
    capacity_gb: float | None
    base_ms: float
    total_ms: float
    saved_ms: float
    components: dict | None = None

    @property
    def key(self):
        return self.figure, self.budget, self.case, self.method, self.capacity_gb, self.batch

    @property
    def throughput(self):
        return 1000 * self.batch / self.total_ms if self.batch else 0.0

    def audit_row(self):
        return {
            "figure": self.figure, "model": self.model, "method": self.method,
            "case": self.case if self.figure != 9 else "", "budget": self.budget,
            "batch": self.batch, "metric": "total_ms" if self.batch else "throughput (infeasible)",
            "simulated": self.total_ms, "saved": self.saved_ms, "error": self.total_ms - self.saved_ms,
        }


def fixed_batch_points(comp):
    file = FINAL / "fixed_bs_normalized_total_latency_decode_palette_full_offload.csv"
    data = pd.read_csv(file)
    cli = SimpleNamespace(
        seq_len=15000, array_height=128, array_width=128, frequency_mhz=700, bytes_per_element=2,
        weight_bytes_per_param=2, memory_budget_gb=48, kv_allocation_overhead=.1,
        ssd_bandwidth_gb_s=4, alisa_dram_budget_fraction=.5, alisa_recompute_ratio=.01,
        solidattention_miss_fetch_ratio=.25, ours_restore_per_request=80,
    )
    cache = {}
    for row in data[data.batch_size.isin((1, 2, 4, 8))].itertuples(index=False):
        args = make_args(cli, row.attention_budget)
        parts, _ = compute_components_ms(args, comp, cache, MODELS[row.model], row.batch_size, row.method)
        base_ms = sum(parts[name] for name in ("Projections", "Attention", "MLP"))
        yield SourcePoint(8, row.method, row.model, row.attention_budget, row.batch_size, row.seq_len, None,
                          base_ms, sum(parts.values()), row.decode_total_ms, parts)


def model_points(comp):
    cache = {}
    for budget in (1000, 2000):
        file, = FINAL.glob(f"*merged_budget{budget}.csv")
        data = pd.read_csv(file)
        for row in data[data.model.ne("Geomean")].itertuples(index=False):
            model = MODELS[row.model]
            batch = int(row.selected_batch_size)
            args = SimpleNamespace(
                seq_len=15000, attention_budget=budget, bytes_per_element=2, weight_bytes_per_param=2,
                kv_fraction=budget / 10000, hidden_fraction=1 - budget / 10000, kv_allocation_overhead=.1,
                alisa_dram_budget_fraction=.5, alisa_recompute_ratio=.01, ours_restore_per_request=80,
                without_ours_restore_per_request=None, memory_budget_gb=48, frequency=NPU_HZ,
                offload_bandwidth_gb_s=4, solidattention_miss_fetch_ratio=.25,
            )
            if model.num_heads != model.num_kv_heads:
                args.ours_restore_per_request = 25
                outcome = GQAModelSweep(args, model, comp, cache).evaluate(row.method, batch)
                base_ms = outcome["compute_ms"] - outcome["ALISA_recompute_ms"]
                total_ms = outcome["decode_total_ms"]
            else:
                # In the original MHA figure, the ALISA bars used Full Offload timing.
                method = "SolidAttention" if row.method == "ALISA" else row.method
                cycles = compute_per_layer(args, comp, cache, model, batch, method, method_restore(args, method))
                base_ms = cycles * model.num_layers / NPU_HZ * 1000
                total_ms = base_ms
                if row.method in ("ALISA", "SolidAttention"):
                    fetch = batch * budget * 4 * kv_hidden(model) * model.num_layers / (4 * GB) * 1000
                    total_ms += fetch * (1 if row.method == "ALISA" else .25)
            yield SourcePoint(9, row.method, row.model, budget, batch, row.model, None,
                              base_ms, total_ms, 1000 * batch / row.throughput_tokens_per_s)


def decode_points(comp):
    cache = {}
    for budget in (1024, 2048):
        path, = FINAL.glob(f"decode_step_throughput_budget{budget}_mem48*freq700mhz.csv")
        data = pd.read_csv(path)
        args = SimpleNamespace(
            hidden_size=4096, num_heads=32, num_kv_heads=32, num_layers=32, intermediate_size=11008,
            bytes_per_element=2, weight_gb=13.48, attention_budget=budget, prompt_seq_len=15000,
            kv_fraction=.1 if budget == 1024 else .2, hidden_fraction=.9 if budget == 1024 else .8,
            fixed_device_overhead_gb=2.88 if budget == 1024 else 7.71, offload_bandwidth_gb_s=4,
            ours_restore_per_request=None, without_ours_restore_per_request=None,
            alisa_dram_budget_fraction=.5, alisa_recompute_ratio=.01, offload_ratio=.10, recompute_ratio=.01,
        )
        for row in data[data.decode_step.ne("Geomean")].itertuples(index=False):
            batch, step = int(row.selected_batch_size), int(row.decode_step)
            method = "SolidAttention" if row.method == "ALISA" else row.method
            base_ms, _, fetch, _, _ = decode_step.compute_latency(args, comp, cache, NPU_HZ, step, method, batch)
            total_ms = base_ms
            if row.method in ("ALISA", "SolidAttention"):
                total_ms += fetch * (1 if row.method == "ALISA" else .25)
            yield SourcePoint(10, row.method, "Llama2-7B", budget, batch, step, None,
                              base_ms, total_ms, row.decode_total_ms)


def capacity_points(comp):
    args = capacity.Args()
    vars(args).update(frequency=NPU_HZ, array_height=128, array_width=128, offload_bandwidth_gb_s=4,
                      solidattention_miss_fetch_ratio=.25)
    cache = {}
    for row in pd.read_csv(FINAL / "capacity_plotted_data.csv").itertuples(index=False):
        batch = int(row.selected_batch_size)
        if batch == 0:
            outcome = capacity.evaluate_point(args, comp, cache, row.seq_len, row.method, row.memory_budget_GB)
            if outcome["throughput_tokens_per_s"] != 0:
                raise ValueError(f"Expected a capacity-infeasible point: {row}")
            base_ms = total_ms = 0.0
        else:
            method = "SolidAttention" if row.method == "ALISA" else row.method
            restore = capacity.restore_for(args, row.seq_len, method)
            if restore != row.restore_hidden_per_request:
                raise ValueError(f"Restore count differs from the recorded experiment: {row}")
            cycles = capacity.compute_per_layer(comp, cache, args, row.seq_len, batch, method, restore)
            base_ms = capacity.compute_ms_total(args, cycles, 0.0)
            total_ms = base_ms
            if row.method in ("ALISA", "SolidAttention"):
                fetch = batch * row.attention_budget * args.hidden_size * 4 * args.num_layers / (4 * GB) * 1000
                total_ms += fetch * (1 if row.method == "ALISA" else .25)
        yield SourcePoint(11, row.method, "Llama2-7B", row.attention_budget, batch, row.seq_len,
                          row.memory_budget_GB, base_ms, total_ms, row.decode_total_ms)


def simulate(figure, timing):
    sweep = {8: fixed_batch_points, 9: model_points, 10: decode_points, 11: capacity_points}[figure]
    points = list(sweep(timing.comp))
    for point in points:
        if not math.isclose(point.total_ms, point.saved_ms, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"Original simulator timing differs from the archived operating point: {point}")
    return points
