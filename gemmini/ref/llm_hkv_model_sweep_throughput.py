#!/usr/bin/env python3

import argparse
import csv
import math
import os
import sys
from dataclasses import dataclass

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arch.accelerator import Accelerator
from core.simulator_comp import SimulatorComp


METHOD_ORDER = [
    "Full KV Sparse Compute",
    "Full KV Compute",
    # "Offload",
    "ALISA",
    "SolidAttention",
    "H-Cache",
    "w/o Ours",
    "Ours",
]
METHOD_COLORS = {
    "Full KV Sparse Compute": "#4C78A8",
    "Full KV Compute": "#A0CBE8",
    "Offload": "#72B7B2",
    "ALISA": "#EDC948",
    "SolidAttention": "#E45756",
    "Recompute": "#9D755D",
    "H-Cache": "#B279A2",
    "w/o Ours": "#F58518",
    "Ours": "#54A24B",
}


@dataclass(frozen=True)
class ModelShape:
    name: str
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    num_layers: int
    intermediate_size: int
    param_count_b: float
    moe_intermediate_size: int = 0
    num_experts_per_tok: int = 0
    num_shared_experts: int = 0
    dense_layers: int = 0


MODEL_SHAPES = [
    ModelShape("Llama2-7B", 4096, 32, 32, 32, 11008, 6.74),
    ModelShape("Llama2-13B", 5120, 40, 40, 40, 13824, 13.02),
    ModelShape("Qwen1.5-14B", 5120, 40, 40, 40, 13696, 14.20),
    ModelShape("DeepSeek-MoE-16B", 2048, 16, 16, 28, 10944, 16.40, 1408, 6, 2, 1),
    ModelShape("Llama-30B", 6656, 52, 52, 60, 17920, 30.00),
]

MHA_UNDER20_MODEL_SHAPES = [
    ModelShape("OPT-6.7B", 4096, 32, 32, 32, 16384, 6.70),
    ModelShape("Llama2-7B", 4096, 32, 32, 32, 11008, 6.74),
    ModelShape("Qwen1.5-7B", 4096, 32, 32, 32, 11008, 7.00),
    ModelShape("Llama2-13B", 5120, 40, 40, 40, 13824, 13.02),
    ModelShape("Qwen-14B", 5120, 40, 40, 40, 27392, 14.00),
    ModelShape("Qwen1.5-14B", 5120, 40, 40, 40, 13696, 14.20),
]


def get_model_shapes(model_set):
    if model_set == "main":
        return MODEL_SHAPES
    if model_set == "mha_under20":
        return MHA_UNDER20_MODEL_SHAPES
    raise ValueError(f"Unknown model_set: {model_set}")


def restore_scalesim_files():
    cfg = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "core",
        "scalesim_cfg",
        "config.cfg",
    )
    with open(cfg, "r", encoding="utf-8") as f:
        text = f.read()
    text = text.replace("ArrayHeight: 128", "ArrayHeight: 32")
    text = text.replace("ArrayWidth: 128", "ArrayWidth: 32")
    text = text.replace("ArrayHeight: 256", "ArrayHeight: 32")
    text = text.replace("ArrayWidth: 256", "ArrayWidth: 32")
    text = text.replace("ArrayHeight: 64", "ArrayHeight: 32")
    text = text.replace("ArrayWidth: 64", "ArrayWidth: 32")
    with open(cfg, "w", encoding="utf-8") as f:
        f.write(text)

    gemm = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "core",
        "scalesim_cfg",
        "gemm.csv",
    )
    with open(gemm, "w", encoding="utf-8") as f:
        f.write("Layer Name,M,N,K,blank\n")
        f.write("QPROJ,40,32,32,-1\n")


def kv_hidden(model):
    return model.num_kv_heads * (model.hidden_size // model.num_heads)


def active_intermediate_size(model):
    if model.moe_intermediate_size <= 0:
        return model.intermediate_size
    active_experts = model.num_experts_per_tok + model.num_shared_experts
    moe_intermediate = model.moe_intermediate_size * active_experts
    dense_layers = min(model.dense_layers, model.num_layers)
    moe_layers = model.num_layers - dense_layers
    return math.ceil(
        (dense_layers * model.intermediate_size + moe_layers * moe_intermediate)
        / model.num_layers
    )


def expected_recompute_layers(model):
    # A recomputed KV request targets one layer. If target layers are uniformly
    # distributed over 1..L, the expected prefix depth is (L + 1) / 2.
    return (model.num_layers + 1) / 2


def alisa_recompute_tokens(args):
    """Tokens per request restored from resident activations instead of CPU KV."""
    backend_budget_tokens = math.floor(
        min(args.seq_len + 1, args.attention_budget)
        * (1.0 - args.alisa_dram_budget_fraction)
    )
    requested_tokens = math.ceil(args.seq_len * args.alisa_recompute_ratio)
    return min(backend_budget_tokens, requested_tokens)


def full_kv_bytes(args, model, batch_size):
    return (
        batch_size
        * args.seq_len
        * 2
        * kv_hidden(model)
        * args.bytes_per_element
        * model.num_layers
    )


def full_hidden_bytes(args, model, batch_size):
    return (
        batch_size
        * args.seq_len
        * model.hidden_size
        * args.bytes_per_element
        * model.num_layers
    )


def restored_kv_bytes(args, model, batch_size, restore_per_request):
    # Transient one-layer KV working buffer. It is reused after each layer.
    return batch_size * restore_per_request * 2 * kv_hidden(model) * args.bytes_per_element


def weight_bytes(args, model):
    return model.param_count_b * 1e9 * args.weight_bytes_per_param


def storage_for(args, model, method, restore_per_request, batch_size):
    full_kv = full_kv_bytes(args, model, batch_size)
    full_hidden = full_hidden_bytes(args, model, batch_size)
    restored = restored_kv_bytes(args, model, batch_size, restore_per_request)

    if method == "Full KV Sparse Compute" or method == "Full KV Compute":
        base_kv = full_kv
        hidden = 0.0
        restored_kv = 0.0
        host = 0.0
    elif method == "Ours" or method == "w/o Ours":
        base_kv = args.kv_fraction * full_kv
        hidden = args.hidden_fraction * full_hidden
        restored_kv = restored
        host = 0.0
    elif method == "H-Cache":
        base_kv = 0.0
        hidden = full_hidden
        restored_kv = restored
        host = 0.0
    elif method == "Offload":
        base_kv = (1.0 - args.offload_ratio) * full_kv
        hidden = 0.0
        restored_kv = 0.0
        host = args.offload_ratio * full_kv
    elif method == "ALISA":
        # Match Ours' persistent byte budget.  In ALISA Phase III the model
        # weights and activations remain on the accelerator, and evicted KV is
        # reconstructed from those activations.  Spend the remaining matched
        # budget on resident KV.
        matched_persistent_budget = (
            args.kv_fraction * full_kv
            + args.hidden_fraction * full_hidden
        )
        hidden = full_hidden
        base_kv = min(full_kv, max(0.0, matched_persistent_budget - hidden))
        restored_kv = 0.0
        recomputed_kv = (
            batch_size
            * alisa_recompute_tokens(args)
            * 2
            * kv_hidden(model)
            * args.bytes_per_element
            * model.num_layers
        )
        host = max(0.0, full_kv - base_kv - recomputed_kv)
    elif method == "SolidAttention":
        # SolidAttention keeps no KV cache resident on device. The complete KV
        # cache lives on the host and one full layer is prefetched at a time.
        base_kv = 0.0
        hidden = 0.0
        restored_kv = 0.0
        host = full_kv
    elif method == "Recompute":
        base_kv = (1.0 - args.recompute_ratio) * full_kv
        hidden = 0.0
        restored_kv = 0.0
        host = 0.0
    else:
        raise ValueError(method)

    kv_allocation_overhead = getattr(args, "kv_allocation_overhead", 0.0) * base_kv
    offload_staging = 0.0
    host_transfer = 0.0
    if method == "Offload":
        # Layer-wise Offload keeps a fraction of complete layers on the host.
        # Only the complete KV cache for the layer currently being evaluated
        # needs to be staged on device. Do not apply the global resident-KV
        # allocation overhead to the entire device-resident Offload cache.
        kv_allocation_overhead = 0.0
        offload_staging = full_kv / model.num_layers
        host_transfer = host
    elif method == "ALISA":
        # ALISA Phase III deletes beta KV tokens from CPU memory and restores
        # them from resident activations.  Only the rest of the backend share
        # is synchronously transferred; load, recompute, and attention are
        # additive in Algorithm 2 / the paper's execution-time objective.
        kv_allocation_overhead = 0.0
        host_budget_tokens = min(
            args.seq_len + 1,
            args.attention_budget,
        ) * (1.0 - args.alisa_dram_budget_fraction)
        fetched_tokens = max(0.0, host_budget_tokens - alisa_recompute_tokens(args))
        available_host_tokens = args.seq_len * (
            host / full_kv if full_kv > 0 else 0.0
        )
        if fetched_tokens > available_host_tokens + 1e-12:
            raise ValueError(
                f"ALISA needs {fetched_tokens:g} fetched backend KV tokens "
                f"but only {available_host_tokens:g} are offloaded per request"
            )
        one_layer_transfer = (
            batch_size
            * fetched_tokens
            * 2
            * kv_hidden(model)
            * args.bytes_per_element
        )
        # Fetched and recomputed tensors share a budget-sized layer workspace.
        offload_staging = (
            batch_size
            * host_budget_tokens
            * 2
            * kv_hidden(model)
            * args.bytes_per_element
        )
        host_transfer = one_layer_transfer * model.num_layers
    elif method == "SolidAttention":
        # SolidAttention prefetches only the sparse-attention budget for each
        # layer. Prefetching is layer-wise, so only one layer's budget-sized KV
        # buffer is staged on device at a time.
        kv_allocation_overhead = 0.0
        prefetched_tokens = min(args.seq_len + 1, args.attention_budget)
        one_layer_transfer = (
            batch_size
            * prefetched_tokens
            * 2
            * kv_hidden(model)
            * args.bytes_per_element
        )
        offload_staging = args.solidattention_load_ratio * one_layer_transfer
        host_transfer = offload_staging * model.num_layers
    return {
        "base_kv_bytes": base_kv,
        "kv_allocation_overhead_bytes": kv_allocation_overhead,
        "offload_staging_bytes": offload_staging,
        "hidden_bytes": hidden,
        "restored_kv_bytes": restored_kv,
        "host_offloaded_bytes": host,
        "host_transfer_bytes": host_transfer,
        "device_bytes": base_kv + kv_allocation_overhead + offload_staging + hidden + restored_kv,
        "system_bytes": base_kv + kv_allocation_overhead + offload_staging + hidden + restored_kv + host,
    }


def capacity_device_bytes(args, model, storage):
    total = storage["device_bytes"]
    if args.include_weight_memory:
        total += weight_bytes(args, model)
    return total


def run_gemm_cached(comp, cache, m_size, n_size, k_size):
    key = (int(m_size), int(n_size), int(k_size))
    if key not in cache:
        cache[key] = comp.run_gemm_dense(*key)
    return cache[key]


def gate_up_cached(comp, cache, m_size, hidden_size, intermediate_size):
    key = ("gate_up", int(m_size), int(hidden_size), int(intermediate_size))
    if key not in cache:
        cycles, _, _ = comp.run_gate_up_proj_act_dense(
            {
                "m_size": int(m_size),
                "in_features": int(hidden_size),
                "out_features": int(intermediate_size),
            }
        )
        cache[key] = cycles
    return cache[key]


def compute_per_layer(args, comp, gemm_cache, model, batch_size, method, restore_per_request):
    hidden = model.hidden_size
    head_dim = hidden // model.num_heads
    model_kv_hidden = kv_hidden(model)
    mlp_intermediate = active_intermediate_size(model)
    context_len = args.seq_len + 1 if method == "Full KV Compute" else min(args.seq_len + 1, args.attention_budget)
    restore_total = (
        0
        if method in [
            "Full KV Sparse Compute",
            "Full KV Compute",
            "Offload",
            "ALISA",
            "SolidAttention",
            "Recompute",
        ]
        else batch_size * restore_per_request
    )

    q_proj = run_gemm_cached(comp, gemm_cache, batch_size, hidden, hidden)
    kv_proj = run_gemm_cached(comp, gemm_cache, batch_size + restore_total, 2 * model_kv_hidden, hidden)
    attention = (
        run_gemm_cached(comp, gemm_cache, 1, context_len, head_dim)
        + run_gemm_cached(comp, gemm_cache, 1, head_dim, context_len)
    ) * batch_size * model.num_heads
    o_proj = run_gemm_cached(comp, gemm_cache, batch_size, hidden, hidden)
    gate_up = gate_up_cached(comp, gemm_cache, batch_size, hidden, mlp_intermediate)
    down = run_gemm_cached(comp, gemm_cache, batch_size, hidden, mlp_intermediate)

    recompute = 0
    if method == "ALISA":
        # Paper-faithful Phase III operation: activations are resident, so
        # restoring an evicted token's KV requires its K/V projection at every
        # layer, not a replay of the transformer prefix.
        recompute_m = batch_size * alisa_recompute_tokens(args)
        if recompute_m > 0:
            recompute = run_gemm_cached(
                comp,
                gemm_cache,
                recompute_m,
                2 * model_kv_hidden,
                hidden,
            )
    elif method == "Recompute":
        recompute_tokens = math.ceil(args.seq_len * args.recompute_ratio)
        recompute_m = batch_size * recompute_tokens
        recompute_qkv = run_gemm_cached(comp, gemm_cache, recompute_m, hidden + 2 * model_kv_hidden, hidden)
        recompute_attention = (
            run_gemm_cached(comp, gemm_cache, 1, context_len, head_dim)
            + run_gemm_cached(comp, gemm_cache, 1, head_dim, context_len)
        ) * recompute_m * model.num_heads
        recompute_o = run_gemm_cached(comp, gemm_cache, recompute_m, hidden, hidden)
        recompute_gate_up = gate_up_cached(comp, gemm_cache, recompute_m, hidden, mlp_intermediate)
        recompute_down = run_gemm_cached(comp, gemm_cache, recompute_m, hidden, mlp_intermediate)
        recompute = recompute_qkv + recompute_attention + recompute_o + recompute_gate_up + recompute_down
        recompute *= expected_recompute_layers(model) / model.num_layers

    return q_proj + kv_proj + attention + o_proj + gate_up + down + recompute


def method_restore(args, method):
    if method == "Ours":
        return args.ours_restore_per_request
    if method == "w/o Ours":
        override = getattr(args, "without_ours_restore_per_request", None)
        if override is not None:
            return override
        return round(args.attention_budget * (1.0 - args.kv_fraction))
    if method == "H-Cache":
        return args.attention_budget
    return 0


def solidattention_latency(args, compute_ms, offload_ms):
    if args.solidattention_latency_model == "compute_plus_miss_fetch":
        miss_ms = args.solidattention_miss_fetch_ratio * offload_ms
        return compute_ms + miss_ms, miss_ms
    if args.solidattention_latency_model == "overlap_plus_percent":
        overlapped_ms = max(compute_ms, offload_ms)
        miss_ms = args.solidattention_miss_overhead_ratio * overlapped_ms
        return overlapped_ms + miss_ms, miss_ms
    raise ValueError(args.solidattention_latency_model)


def evaluate_method(
    args,
    comp,
    gemm_cache,
    model,
    method,
    forced_batch_size=None,
):
    restore = method_restore(args, method)
    best = None
    method_fixed_batch_size = forced_batch_size
    if method_fixed_batch_size is None:
        method_fixed_batch_size = args.fixed_batch_size
    if (
        method_fixed_batch_size is None
        and method == "SolidAttention"
        and args.solidattention_fixed_batch_size is not None
    ):
        method_fixed_batch_size = args.solidattention_fixed_batch_size
    batch_sizes = (
        [method_fixed_batch_size]
        if method_fixed_batch_size is not None
        else range(1, args.max_batch_size + 1)
    )
    for batch_size in batch_sizes:
        storage = storage_for(args, model, method, restore, batch_size)
        capacity_bytes = capacity_device_bytes(args, model, storage)
        if capacity_bytes > args.memory_budget_gb * 1e9:
            continue
        cycles_per_layer = compute_per_layer(args, comp, gemm_cache, model, batch_size, method, restore)
        compute_ms = cycles_per_layer * model.num_layers / args.frequency * 1000
        alisa_recompute_ms = 0.0
        if method == "ALISA" and alisa_recompute_tokens(args) > 0:
            alisa_recompute_cycles = run_gemm_cached(
                comp,
                gemm_cache,
                batch_size * alisa_recompute_tokens(args),
                2 * kv_hidden(model),
                model.hidden_size,
            )
            alisa_recompute_ms = (
                alisa_recompute_cycles
                * model.num_layers
                / args.frequency
                * 1000
            )
        offload_ms = 0.0
        if method in ["Offload", "ALISA", "SolidAttention"]:
            offload_ms = storage["host_transfer_bytes"] / (args.offload_bandwidth_gb_s * 1e9) * 1000
        solidattention_miss_ms = 0.0
        if method == "SolidAttention":
            total_ms, solidattention_miss_ms = solidattention_latency(
                args,
                compute_ms,
                offload_ms,
            )
        else:
            total_ms = compute_ms + offload_ms
        throughput = batch_size / (total_ms / 1000)
        candidate = {
            "model": model.name,
            "method": method,
            "selected_batch_size": batch_size,
            "memory_budget_GB": args.memory_budget_gb,
            "used_device_GB": capacity_bytes / 1e9,
            "cache_device_GB": storage["device_bytes"] / 1e9,
            "kv_allocation_overhead_GB": storage["kv_allocation_overhead_bytes"] / 1e9,
            "offload_staging_GB": storage["offload_staging_bytes"] / 1e9,
            "weight_GB": weight_bytes(args, model) / 1e9 if args.include_weight_memory else 0.0,
            "host_offloaded_GB": storage["host_offloaded_bytes"] / 1e9,
            "host_transfer_GB": storage["host_transfer_bytes"] / 1e9,
            "compute_ms": compute_ms,
            "alisa_recompute_tokens_per_request": (
                alisa_recompute_tokens(args) if method == "ALISA" else 0
            ),
            "alisa_recompute_ms": alisa_recompute_ms,
            "offload_ms": offload_ms,
            "solidattention_miss_ms": solidattention_miss_ms,
            "decode_total_ms": total_ms,
            "throughput_tokens_per_s": throughput,
            "restore_hidden_per_request": restore,
            "kv_hidden": kv_hidden(model),
            "hidden_size": model.hidden_size,
            "num_heads": model.num_heads,
            "num_kv_heads": model.num_kv_heads,
            "num_layers": model.num_layers,
            "intermediate_size": model.intermediate_size,
            "effective_intermediate_size": active_intermediate_size(model),
            "expected_recompute_layers": expected_recompute_layers(model) if method == "Recompute" else "",
        }
        if best is None or candidate["throughput_tokens_per_s"] > best["throughput_tokens_per_s"]:
            best = candidate
    if best is None:
        fallback_batch_size = (
            method_fixed_batch_size
            if method_fixed_batch_size is not None
            else 1
        )
        storage = storage_for(
            args,
            model,
            method,
            restore,
            fallback_batch_size,
        )
        capacity_bytes = capacity_device_bytes(args, model, storage)
        if args.include_weight_memory and capacity_bytes > args.memory_budget_gb * 1e9:
            return {
                "model": model.name,
                "method": method,
                "selected_batch_size": fallback_batch_size,
                "memory_budget_GB": args.memory_budget_gb,
                "used_device_GB": capacity_bytes / 1e9,
                "cache_device_GB": storage["device_bytes"] / 1e9,
                "kv_allocation_overhead_GB": storage["kv_allocation_overhead_bytes"] / 1e9,
                "offload_staging_GB": storage["offload_staging_bytes"] / 1e9,
                "weight_GB": weight_bytes(args, model) / 1e9,
                "host_offloaded_GB": storage["host_offloaded_bytes"] / 1e9,
                "host_transfer_GB": storage["host_transfer_bytes"] / 1e9,
                "compute_ms": "",
                "alisa_recompute_tokens_per_request": "",
                "alisa_recompute_ms": "",
                "offload_ms": "",
                "solidattention_miss_ms": "",
                "decode_total_ms": "",
                "throughput_tokens_per_s": 0.0,
                "restore_hidden_per_request": restore,
                "kv_hidden": kv_hidden(model),
                "hidden_size": model.hidden_size,
                "num_heads": model.num_heads,
                "num_kv_heads": model.num_kv_heads,
                "num_layers": model.num_layers,
                "intermediate_size": model.intermediate_size,
                "effective_intermediate_size": active_intermediate_size(model),
                "expected_recompute_layers": expected_recompute_layers(model) if method == "Recompute" else "",
                "status": "OOM",
            }
        cycles_per_layer = compute_per_layer(
            args,
            comp,
            gemm_cache,
            model,
            fallback_batch_size,
            method,
            restore,
        )
        compute_ms = cycles_per_layer * model.num_layers / args.frequency * 1000
        alisa_recompute_ms = 0.0
        if method == "ALISA" and alisa_recompute_tokens(args) > 0:
            alisa_recompute_cycles = run_gemm_cached(
                comp,
                gemm_cache,
                fallback_batch_size * alisa_recompute_tokens(args),
                2 * kv_hidden(model),
                model.hidden_size,
            )
            alisa_recompute_ms = (
                alisa_recompute_cycles
                * model.num_layers
                / args.frequency
                * 1000
            )
        offload_ms = 0.0
        if method in ["Offload", "ALISA", "SolidAttention"]:
            offload_ms = storage["host_transfer_bytes"] / (args.offload_bandwidth_gb_s * 1e9) * 1000
        solidattention_miss_ms = 0.0
        if method == "SolidAttention":
            total_ms, solidattention_miss_ms = solidattention_latency(
                args,
                compute_ms,
                offload_ms,
            )
        else:
            total_ms = compute_ms + offload_ms
        best = {
            "model": model.name,
            "method": method,
            "selected_batch_size": fallback_batch_size,
            "memory_budget_GB": args.memory_budget_gb,
            "used_device_GB": capacity_bytes / 1e9,
            "cache_device_GB": storage["device_bytes"] / 1e9,
            "kv_allocation_overhead_GB": storage["kv_allocation_overhead_bytes"] / 1e9,
            "offload_staging_GB": storage["offload_staging_bytes"] / 1e9,
            "weight_GB": weight_bytes(args, model) / 1e9 if args.include_weight_memory else 0.0,
            "host_offloaded_GB": storage["host_offloaded_bytes"] / 1e9,
            "host_transfer_GB": storage["host_transfer_bytes"] / 1e9,
            "compute_ms": compute_ms,
            "alisa_recompute_tokens_per_request": (
                alisa_recompute_tokens(args) if method == "ALISA" else 0
            ),
            "alisa_recompute_ms": alisa_recompute_ms,
            "offload_ms": offload_ms,
            "solidattention_miss_ms": solidattention_miss_ms,
            "decode_total_ms": total_ms,
            "throughput_tokens_per_s": fallback_batch_size / (total_ms / 1000),
            "restore_hidden_per_request": restore,
            "kv_hidden": kv_hidden(model),
            "hidden_size": model.hidden_size,
            "num_heads": model.num_heads,
            "num_kv_heads": model.num_kv_heads,
            "num_layers": model.num_layers,
            "intermediate_size": model.intermediate_size,
            "effective_intermediate_size": active_intermediate_size(model),
            "expected_recompute_layers": expected_recompute_layers(model) if method == "Recompute" else "",
            "status": "over_capacity",
            "over_capacity": True,
        }
    else:
        best["status"] = "ok"
    return best


def write_csv(rows, output_path):
    fieldnames = [
        "model",
        "method",
        "selected_batch_size",
        "memory_budget_GB",
        "used_device_GB",
        "cache_device_GB",
        "kv_allocation_overhead_GB",
        "offload_staging_GB",
        "weight_GB",
        "host_offloaded_GB",
        "host_transfer_GB",
        "compute_ms",
        "alisa_recompute_tokens_per_request",
        "alisa_recompute_ms",
        "offload_ms",
        "solidattention_miss_ms",
        "decode_total_ms",
        "throughput_tokens_per_s",
        "restore_hidden_per_request",
        "kv_hidden",
        "hidden_size",
        "num_heads",
        "num_kv_heads",
        "num_layers",
        "intermediate_size",
        "effective_intermediate_size",
        "expected_recompute_layers",
        "status",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def add_geomean_rows(rows, model_shapes):
    model_names = [model.name for model in model_shapes]
    row_map = {(row["model"], row["method"]): row for row in rows}
    geomean_rows = []
    for method in METHOD_ORDER:
        valid_rows = [
            row_map[(model_name, method)]
            for model_name in model_names
            if row_map[(model_name, method)].get("status") != "OOM"
        ]
        throughputs = [row["throughput_tokens_per_s"] for row in valid_rows]
        latency = [row["decode_total_ms"] for row in valid_rows if row["decode_total_ms"] != ""]
        used_device = [row["used_device_GB"] for row in valid_rows]
        if not throughputs:
            gm_thr = 0.0
            gm_lat = ""
            gm_used = 0.0
        else:
            gm_thr = math.exp(sum(math.log(max(v, 1e-30)) for v in throughputs) / len(throughputs))
            gm_lat = math.exp(sum(math.log(max(v, 1e-30)) for v in latency) / len(latency)) if latency else ""
            gm_used = math.exp(sum(math.log(max(v, 1e-30)) for v in used_device) / len(used_device))
        geomean_rows.append(
            {
                "model": "Geomean",
                "method": method,
                "selected_batch_size": 0,
                "memory_budget_GB": rows[0]["memory_budget_GB"],
                "used_device_GB": gm_used,
                "cache_device_GB": "",
                "kv_allocation_overhead_GB": "",
                "offload_staging_GB": "",
                "weight_GB": "",
                "host_offloaded_GB": 0.0,
                "host_transfer_GB": 0.0,
                "compute_ms": "",
                "alisa_recompute_tokens_per_request": "",
                "alisa_recompute_ms": "",
                "offload_ms": "",
                "solidattention_miss_ms": "",
                "decode_total_ms": gm_lat,
                "throughput_tokens_per_s": gm_thr,
                "restore_hidden_per_request": "",
                "kv_hidden": "",
                "hidden_size": "",
                "num_heads": "",
                "num_kv_heads": "",
                "num_layers": "",
                "intermediate_size": "",
                "effective_intermediate_size": "",
                "expected_recompute_layers": "",
                "status": f"geomean_n={len(throughputs)}",
            }
        )
    return rows + geomean_rows


def plot_grouped(rows, output_path, args, model_shapes):
    model_names = [model.name for model in model_shapes] + ["Geomean"]
    row_map = {(row["model"], row["method"]): row for row in rows}
    group_width = 0.82
    bar_width = group_width / len(METHOD_ORDER)
    x_base = list(range(len(model_names)))

    fig, ax = plt.subplots(figsize=(13.5, 6.4))
    for idx, method in enumerate(METHOD_ORDER):
        xs = [x + idx * bar_width - group_width / 2 + bar_width / 2 for x in x_base]
        ys = [row_map[(model, method)]["throughput_tokens_per_s"] for model in model_names]
        bars = ax.bar(xs, ys, width=bar_width, color=METHOD_COLORS[method], edgecolor="white", label=method)
        for bar, model in zip(bars, model_names):
            row = row_map[(model, method)]
            if model != "Geomean":
                if row.get("status") == "OOM":
                    label = "OOM"
                else:
                    label = f"bs={int(row['selected_batch_size'])}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    max(bar.get_height(), 0.02 * max(ys)) * 1.015,
                    label,
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )

    ax.set_xticks(x_base)
    ax.set_xticklabels(model_names)
    ax.set_ylabel("Throughput (decode tokens/s)")
    budget_scope = "weights+cache" if args.include_weight_memory else "cache-only"
    batch_description = (
        f"all methods fixed BS={args.fixed_batch_size}"
        if args.fixed_batch_size is not None
        else (
            f"SolidAttention/ALISA BS=Ours BS, others searched BS=1..{args.max_batch_size}"
            if (
                args.solidattention_match_ours_batch
                and args.alisa_match_ours_batch
            )
            else (
                f"SolidAttention BS=Ours BS, others searched BS=1..{args.max_batch_size}"
                if args.solidattention_match_ours_batch
                else (
                    f"ALISA BS=Ours BS, others searched BS=1..{args.max_batch_size}"
                    if args.alisa_match_ours_batch
                    else (
                        f"SolidAttention fixed BS={args.solidattention_fixed_batch_size}, "
                        f"others searched BS=1..{args.max_batch_size}"
                        if args.solidattention_fixed_batch_size is not None
                        else f"all methods searched BS=1..{args.max_batch_size}"
                    )
                )
            )
        )
    )
    solid_latency_description = (
        f"T=C+{args.solidattention_miss_fetch_ratio:g}F"
        if args.solidattention_latency_model == "compute_plus_miss_fetch"
        else (
            f"T={1 + args.solidattention_miss_overhead_ratio:g}"
            "×max(C,F)"
        )
    )
    ax.set_title(
        "Capacity-Constrained Decode Throughput Across Models\n"
        f"Memory budget={args.memory_budget_gb:g}GB {budget_scope}, seq_len={args.seq_len}, budget={args.attention_budget}, "
        f"SA={args.array_height}x{args.array_width}@{args.frequency_mhz:g}MHz; "
        f"SolidAttention BW={args.offload_bandwidth_gb_s:g}GB/s, "
        f"{solid_latency_description}; "
        f"ALISA DRAM/backend budget={args.alisa_dram_budget_fraction:.0%}/"
        f"{1.0 - args.alisa_dram_budget_fraction:.0%}, "
        f"recompute={args.alisa_recompute_ratio:.0%}×seq from resident activations, "
        "T=C+R_KV+F_remaining; "
        f"{batch_description}; "
        "geomean is over absolute throughput"
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, frameon=True, facecolor="white", framealpha=0.92)
    ymax = max(row["throughput_tokens_per_s"] for row in rows)
    ax.set_ylim(0, ymax * 1.23)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="simulator/results_llm_hkv_model_sweep_budget1k_s15000_sa128_budget40gb")
    parser.add_argument("--model_set", type=str, default="main", choices=["main", "mha_under20"])
    parser.add_argument("--memory_budget_gb", type=float, default=40.0)
    parser.add_argument("--seq_len", type=int, default=15000)
    parser.add_argument("--attention_budget", type=int, default=1000)
    parser.add_argument("--array_height", type=int, default=128)
    parser.add_argument("--array_width", type=int, default=128)
    parser.add_argument("--frequency_mhz", type=float, default=500.0)
    parser.add_argument("--bytes_per_element", type=int, default=2)
    parser.add_argument("--weight_bytes_per_param", type=float, default=2.0)
    parser.add_argument("--include_weight_memory", action="store_true")
    parser.add_argument("--kv_fraction", type=float, default=0.20)
    parser.add_argument("--hidden_fraction", type=float, default=0.80)
    parser.add_argument("--kv_allocation_overhead", type=float, default=0.0)
    parser.add_argument("--offload_ratio", type=float, default=0.10)
    parser.add_argument("--recompute_ratio", type=float, default=0.10)
    parser.add_argument("--offload_bandwidth_gb_s", type=float, default=32.0)
    parser.add_argument(
        "--alisa_dram_budget_fraction",
        type=float,
        default=0.50,
        help="Fraction of ALISA's sparse attention budget served by device DRAM.",
    )
    parser.add_argument(
        "--alisa_recompute_ratio",
        type=float,
        default=0.01,
        help=(
            "Fraction of the full sequence whose CPU KV is deleted and "
            "recomputed from accelerator-resident activations in ALISA Phase III."
        ),
    )
    parser.add_argument(
        "--solidattention_load_ratio",
        type=float,
        default=1.0,
        help="Fraction of the per-layer attention-budget KV prefetched by SolidAttention.",
    )
    parser.add_argument(
        "--solidattention_miss_overhead_ratio",
        type=float,
        default=0.10,
        help=(
            "Additional SolidAttention latency after compute/prefetch overlap, "
            "expressed as a fraction of the overlapped layer latency."
        ),
    )
    parser.add_argument(
        "--solidattention_latency_model",
        choices=["compute_plus_miss_fetch", "overlap_plus_percent"],
        default="compute_plus_miss_fetch",
        help=(
            "SolidAttention latency equation. compute_plus_miss_fetch uses "
            "T=C+miss_fetch_ratio*F."
        ),
    )
    parser.add_argument(
        "--solidattention_miss_fetch_ratio",
        type=float,
        default=0.30,
        help="Miss-fetch time as a fraction of the original prefetch time F.",
    )
    parser.add_argument("--ours_restore_per_request", type=int, default=50)
    parser.add_argument("--without_ours_restore_per_request", type=int, default=None)
    parser.add_argument("--max_batch_size", type=int, default=64)
    parser.add_argument(
        "--fixed_batch_size",
        type=int,
        default=None,
        help="Use one fixed batch size for every model and method instead of searching.",
    )
    parser.add_argument(
        "--solidattention_fixed_batch_size",
        type=int,
        default=None,
        help="Fix only SolidAttention to this batch size; other methods still search.",
    )
    parser.add_argument(
        "--solidattention_match_ours_batch",
        action="store_true",
        help="Force SolidAttention to use the capacity-optimal batch selected by Ours.",
    )
    parser.add_argument(
        "--alisa_match_ours_batch",
        action="store_true",
        help="Force ALISA to use the capacity-optimal batch selected by Ours.",
    )
    args = parser.parse_args()

    if args.solidattention_miss_overhead_ratio < 0:
        raise ValueError("solidattention_miss_overhead_ratio must be non-negative")
    if args.solidattention_miss_fetch_ratio < 0:
        raise ValueError("solidattention_miss_fetch_ratio must be non-negative")
    if args.frequency_mhz <= 0:
        raise ValueError("frequency_mhz must be positive")
    if not 0.0 <= args.alisa_dram_budget_fraction <= 1.0:
        raise ValueError("alisa_dram_budget_fraction must be between 0 and 1")
    if not 0.0 <= args.alisa_recompute_ratio <= 1.0:
        raise ValueError("alisa_recompute_ratio must be between 0 and 1")
    if args.fixed_batch_size is not None and args.fixed_batch_size <= 0:
        raise ValueError("fixed_batch_size must be positive")
    if (
        args.solidattention_fixed_batch_size is not None
        and args.solidattention_fixed_batch_size <= 0
    ):
        raise ValueError("solidattention_fixed_batch_size must be positive")
    if (
        args.solidattention_match_ours_batch
        or args.alisa_match_ours_batch
    ) and args.fixed_batch_size is not None:
        raise ValueError(
            "match-Ours batch options cannot be combined with fixed_batch_size"
        )
    if (
        args.solidattention_match_ours_batch
        and args.solidattention_fixed_batch_size is not None
    ):
        raise ValueError(
            "solidattention_match_ours_batch cannot be combined with "
            "solidattention_fixed_batch_size"
        )

    os.makedirs(args.output_dir, exist_ok=True)
    accelerator = Accelerator("dense")
    accelerator.systolic_config["array_height"] = args.array_height
    accelerator.systolic_config["array_width"] = args.array_width
    accelerator.frequency = args.frequency_mhz * 1e6
    args.frequency = accelerator.frequency
    comp = SimulatorComp(accelerator)
    gemm_cache = {}
    model_shapes = get_model_shapes(args.model_set)

    rows = []
    try:
        for model in model_shapes:
            ours_row = None
            if (
                args.solidattention_match_ours_batch
                or args.alisa_match_ours_batch
            ):
                ours_row = evaluate_method(
                    args,
                    comp,
                    gemm_cache,
                    model,
                    "Ours",
                )
            for method in METHOD_ORDER:
                if method == "Ours" and ours_row is not None:
                    rows.append(ours_row)
                    continue
                forced_batch_size = None
                if method == "SolidAttention" and (
                    ours_row is not None
                    and args.solidattention_match_ours_batch
                ):
                    forced_batch_size = int(ours_row["selected_batch_size"])
                if method == "ALISA" and (
                    ours_row is not None
                    and args.alisa_match_ours_batch
                ):
                    forced_batch_size = int(ours_row["selected_batch_size"])
                rows.append(
                    evaluate_method(
                        args,
                        comp,
                        gemm_cache,
                        model,
                        method,
                        forced_batch_size=forced_batch_size,
                    )
                )
        rows = add_geomean_rows(rows, model_shapes)
        write_csv(rows, os.path.join(args.output_dir, "model_sweep_capacity_throughput.csv"))
        plot_grouped(rows, os.path.join(args.output_dir, "model_sweep_capacity_throughput.png"), args, model_shapes)
    finally:
        restore_scalesim_files()

    print("wrote", args.output_dir)


if __name__ == "__main__":
    main()
