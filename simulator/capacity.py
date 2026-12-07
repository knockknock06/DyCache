"""Numeric functions from Focus simulator/utils/plot_seqlen_sweep_low_dram_throughput.py."""

import math

from sequence_length import (
    attention_budget_for_seq_len, compute_ms_total, compute_per_layer as original_compute_per_layer,
    method_restore, run_gemm_cached, storage_for as original_storage_for,
)


class Args:
    seq_lens = "1000,2000,3000,4000,5000,6000,7000,8000"
    memory_budget_min_gb = 0
    memory_budget_max_gb = 15
    plot_columns = 4
    batch_label_stride_gb = 1
    attention_budget = 256
    attention_budget_ratio = 0.07
    ours_restore_min = 5
    ours_restore_max = 30
    ours_restore_anchor_seq_len = 1000
    ours_restore_growth_per_1k = 25.0 / 7.0
    hidden_size = 4096
    num_heads = 32
    num_kv_heads = 32
    num_layers = 32
    intermediate_size = 11008
    array_height = 256
    array_width = 256
    bytes_per_element = 2
    kv_fraction = 0.10
    hidden_fraction = 0.90
    offload_ratio = 0.10
    recompute_ratio = 0.01
    offload_bandwidth_gb_s = 32.0
    replacement_baselines = False
    alisa_dram_budget_fraction = 0.50
    alisa_recompute_ratio = 0.01
    solidattention_load_ratio = 1.0
    solidattention_miss_fetch_ratio = 0.30
    frequency_mhz = 500.0


def restore_for(args, seq_len, method):
    if method == "Ours":
        offset_1k = (
            seq_len - args.ours_restore_anchor_seq_len
        ) / 1000.0
        return max(
            0,
            int(
                round(
                    args.ours_restore_min
                    + offset_1k * args.ours_restore_growth_per_1k
                )
            ),
        )
    return method_restore(args, seq_len, method)


def alisa_recompute_tokens(args, seq_len):
    backend_budget_tokens = math.floor(
        min(seq_len + 1, attention_budget_for_seq_len(args, seq_len))
        * (1.0 - args.alisa_dram_budget_fraction)
    )
    requested_tokens = math.ceil(seq_len * args.alisa_recompute_ratio)
    return min(backend_budget_tokens, requested_tokens)


def storage_for(args, seq_len, method, restore_per_request, batch_size):
    if method == "ALISA":
        # Match Ours' exact per-batch device footprint for a capacity-fair sweep.
        ours_restore = restore_for(args, seq_len, "Ours")
        return original_storage_for(
            args, seq_len, "Ours", ours_restore, batch_size
        )
    if method == "SolidAttention":
        full_kv = (
            batch_size
            * seq_len
            * 2
            * args.hidden_size
            * args.bytes_per_element
            * args.num_layers
        )
        return {
            "base_kv_cache_bytes": 0.0,
            "restored_kv_cache_bytes": 0.0,
            "hidden_state_cache_bytes": 0.0,
            "host_offloaded_kv_bytes": full_kv,
            "total_device_bytes": 0.0,
            "total_system_bytes": full_kv,
        }
    return original_storage_for(
        args, seq_len, method, restore_per_request, batch_size
    )


def compute_per_layer(comp, cache, args, seq_len, batch_size, method, restore):
    compute_method = (
        "Full KV Sparse Compute"
        if method in ["ALISA", "SolidAttention"]
        else method
    )
    per_layer = original_compute_per_layer(
        comp,
        cache,
        args,
        seq_len,
        batch_size,
        compute_method,
        restore,
    )
    if method == "ALISA":
        recompute_m = batch_size * alisa_recompute_tokens(args, seq_len)
        if recompute_m > 0:
            kv_hidden = (
                args.num_kv_heads * (args.hidden_size // args.num_heads)
            )
            per_layer["recompute_kv"] = run_gemm_cached(
                comp,
                cache,
                recompute_m,
                2 * kv_hidden,
                args.hidden_size,
            )
    return per_layer


def evaluate_point(
    args,
    comp,
    cache,
    seq_len,
    method,
    budget_gb,
    forced_batch_size=None,
):
    restore = restore_for(args, seq_len, method)
    per_batch_storage = storage_for(args, seq_len, method, restore, 1)
    per_batch_device_gb = per_batch_storage["total_device_bytes"] / 1e9

    if forced_batch_size is None:
        feasible = budget_gb > 0 and per_batch_device_gb <= budget_gb
    else:
        feasible = budget_gb > 0 and forced_batch_size > 0
    if not feasible:
        return {
            "seq_len": seq_len,
            "attention_budget": attention_budget_for_seq_len(args, seq_len),
            "memory_budget_GB": budget_gb,
            "method": method,
            "restore_hidden_per_request": restore,
            "per_batch_device_GB": per_batch_device_gb,
            "selected_batch_size": 0,
            "used_capacity_GB": 0.0,
            "decode_compute_ms": 0.0,
            "alisa_recompute_tokens_per_request": (
                alisa_recompute_tokens(args, seq_len)
                if method == "ALISA"
                else 0
            ),
            "backend_fetch_tokens_per_request": 0.0,
            "backend_transfer_GB": 0.0,
            "backend_fetch_ms": 0.0,
            "solidattention_miss_ms": 0.0,
            "decode_total_ms": 0.0,
            "throughput_tokens_per_s": 0.0,
            "status": "no_feasible_batch",
        }

    selected_batch = (
        int(forced_batch_size)
        if forced_batch_size is not None
        else int(math.floor(budget_gb / per_batch_device_gb))
    )
    storage = storage_for(args, seq_len, method, restore, selected_batch)
    per_layer = compute_per_layer(comp, cache, args, seq_len, selected_batch, method, restore)
    compute_ms = compute_ms_total(args, per_layer, 0.0)
    backend_fetch_tokens = 0.0
    backend_transfer_bytes = 0.0
    if method == "Offload":
        backend_transfer_bytes = storage["host_offloaded_kv_bytes"]
    elif method == "ALISA":
        backend_budget_tokens = (
            min(seq_len + 1, attention_budget_for_seq_len(args, seq_len))
            * (1.0 - args.alisa_dram_budget_fraction)
        )
        backend_fetch_tokens = max(
            0.0,
            backend_budget_tokens - alisa_recompute_tokens(args, seq_len),
        )
        backend_transfer_bytes = (
            selected_batch
            * backend_fetch_tokens
            * 2
            * args.hidden_size
            * args.bytes_per_element
            * args.num_layers
        )
    elif method == "SolidAttention":
        backend_fetch_tokens = (
            min(seq_len + 1, attention_budget_for_seq_len(args, seq_len))
            * args.solidattention_load_ratio
        )
        backend_transfer_bytes = (
            selected_batch
            * backend_fetch_tokens
            * 2
            * args.hidden_size
            * args.bytes_per_element
            * args.num_layers
        )
    backend_fetch_ms = (
        backend_transfer_bytes / (args.offload_bandwidth_gb_s * 1e9) * 1000
    )
    solidattention_miss_ms = 0.0
    if method == "SolidAttention":
        solidattention_miss_ms = (
            args.solidattention_miss_fetch_ratio * backend_fetch_ms
        )
        total_ms = (
            max(compute_ms, backend_fetch_ms)
            + solidattention_miss_ms
        )
    else:
        total_ms = compute_ms + backend_fetch_ms
    return {
        "seq_len": seq_len,
        "attention_budget": attention_budget_for_seq_len(args, seq_len),
        "memory_budget_GB": budget_gb,
        "method": method,
        "restore_hidden_per_request": restore,
        "per_batch_device_GB": per_batch_device_gb,
        "selected_batch_size": selected_batch,
        "used_capacity_GB": storage["total_device_bytes"] / 1e9,
        "decode_compute_ms": compute_ms,
        "alisa_recompute_tokens_per_request": (
            alisa_recompute_tokens(args, seq_len)
            if method == "ALISA"
            else 0
        ),
        "backend_fetch_tokens_per_request": backend_fetch_tokens,
        "backend_transfer_GB": backend_transfer_bytes / 1e9,
        "backend_fetch_ms": backend_fetch_ms,
        "solidattention_miss_ms": solidattention_miss_ms,
        "decode_total_ms": total_ms,
        "throughput_tokens_per_s": selected_batch / (total_ms / 1000),
        "status": (
            "ok_forced_ours_batch"
            if forced_batch_size is not None
            else "ok_capacity_batch"
        ),
    }
