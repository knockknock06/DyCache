"""Numeric functions from Focus simulator/utils/llm_hkv_decode_step_throughput.py."""

import math


OURS_RESTORE_SOURCE_BY_BUDGET_AND_DECODE_STEP = {
    1024: {
        512: 53.26,
        1024: 27.79,
        2048: 30.89,
        3072: 34.05,
        4096: 36.99,
        5120: 36.54,
        6144: 38.37,
    },
    2048: {
        512: 36.81,
        1024: 22.03,
        2048: 14.86,
        3072: 12.30,
        4096: 11.23,
        5120: 10.68,
        6144: 10.15,
    },
}


def total_kv_len(args, decode_step):
    return args.prompt_seq_len + decode_step


def alisa_recompute_tokens(args, decode_step):
    backend_budget_tokens = math.floor(
        min(total_kv_len(args, decode_step) + 1, args.attention_budget)
        * (1.0 - args.alisa_dram_budget_fraction)
    )
    requested_tokens = math.ceil(
        total_kv_len(args, decode_step) * args.alisa_recompute_ratio
    )
    return min(backend_budget_tokens, requested_tokens)


def restore_for(args, method, decode_step):
    if method == "Ours":
        source_value = (
            args.ours_restore_per_request
            if args.ours_restore_per_request is not None
            else OURS_RESTORE_SOURCE_BY_BUDGET_AND_DECODE_STEP[args.attention_budget][decode_step]
        )
        return int(round(source_value))
    if method == "w/o Ours":
        if args.without_ours_restore_per_request is not None:
            return args.without_ours_restore_per_request
        return round(args.attention_budget * (1.0 - args.kv_fraction))
    if method == "H-Cache":
        return args.attention_budget
    return 0


def full_kv_bytes(args, batch_size, decode_step):
    return (
        batch_size
        * total_kv_len(args, decode_step)
        * 2
        * args.hidden_size
        * args.bytes_per_element
        * args.num_layers
    )


def full_hidden_bytes(args, batch_size, decode_step):
    return (
        batch_size
        * total_kv_len(args, decode_step)
        * args.hidden_size
        * args.bytes_per_element
        * args.num_layers
    )


def restored_kv_bytes(args, batch_size, restore_per_request):
    # This is a transient one-layer KV buffer reused by subsequent layers.
    return batch_size * restore_per_request * 2 * args.hidden_size * args.bytes_per_element


def storage_for(args, method, decode_step, batch_size):
    full_kv = full_kv_bytes(args, batch_size, decode_step)
    full_hidden = full_hidden_bytes(args, batch_size, decode_step)
    restored = restored_kv_bytes(args, batch_size, restore_for(args, method, decode_step))

    host_transfer_bytes = 0.0
    if method in ["Full KV Sparse Compute", "Full KV Compute"]:
        base_kv = full_kv
        hidden = 0.0
        restored_kv = 0.0
        host = 0.0
    elif method in ["Ours", "w/o Ours"]:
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
    elif method == "Recompute":
        base_kv = (1.0 - args.recompute_ratio) * full_kv
        hidden = 0.0
        restored_kv = 0.0
        host = 0.0
    elif method == "ALISA":
        # ALISA-like Phase III used for this ablation: match Ours' persistent
        # byte budget, retain all per-layer hidden states, and spend the
        # remainder on resident KV. A fixed share of the backend budget is
        # restored with K/V projections from those hidden states.
        matched_persistent_budget = (
            args.kv_fraction * full_kv
            + args.hidden_fraction * full_hidden
        )
        hidden = full_hidden
        base_kv = min(full_kv, max(0.0, matched_persistent_budget - hidden))
        restored_kv = 0.0
        recompute_tokens = alisa_recompute_tokens(args, decode_step)
        recomputed_kv = (
            batch_size
            * recompute_tokens
            * 2
            * args.hidden_size
            * args.bytes_per_element
            * args.num_layers
        )
        host = max(0.0, full_kv - base_kv - recomputed_kv)
        backend_budget_tokens = (
            min(total_kv_len(args, decode_step) + 1, args.attention_budget)
            * (1.0 - args.alisa_dram_budget_fraction)
        )
        fetched_tokens = max(0.0, backend_budget_tokens - recompute_tokens)
        host_transfer_bytes = (
            batch_size
            * fetched_tokens
            * 2
            * args.hidden_size
            * args.bytes_per_element
            * args.num_layers
        )
    elif method == "SolidAttention":
        base_kv = 0.0
        hidden = 0.0
        restored_kv = 0.0
        host = full_kv
        prefetched_tokens = min(
            total_kv_len(args, decode_step) + 1,
            args.attention_budget,
        )
        host_transfer_bytes = (
            batch_size
            * prefetched_tokens
            * 2
            * args.hidden_size
            * args.bytes_per_element
            * args.num_layers
        )
    else:
        raise ValueError(method)

    if method == "Offload":
        host_transfer_bytes = host
    device = base_kv + hidden + restored_kv
    return {
        "base_kv_device_GB": base_kv / 1e9,
        "hidden_device_GB": hidden / 1e9,
        "restored_kv_device_GB": restored_kv / 1e9,
        "cache_device_GB": device / 1e9,
        "fixed_device_overhead_GB": args.fixed_device_overhead_gb,
        "used_device_GB": device / 1e9 + args.weight_gb + args.fixed_device_overhead_gb,
        "host_offloaded_GB": host / 1e9,
        "host_offloaded_bytes": host,
        "host_transfer_bytes": host_transfer_bytes,
    }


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


def compute_latency(args, comp, cache, frequency, decode_step, method, batch_size):
    hidden = args.hidden_size
    head_dim = hidden // args.num_heads
    kv_hidden = args.num_kv_heads * head_dim
    restore = restore_for(args, method, decode_step)
    restore_total = (
        0
        if method in [
            "Full KV Sparse Compute",
            "Full KV Compute",
            "Offload",
            "Recompute",
            "ALISA",
            "SolidAttention",
        ]
        else batch_size * restore
    )
    full_context_len = total_kv_len(args, decode_step) + 1
    sparse_context_len = min(full_context_len, args.attention_budget)
    context_len = full_context_len if method == "Full KV Compute" else sparse_context_len

    q_proj = run_gemm_cached(comp, cache, batch_size, hidden, hidden)
    kv_proj = run_gemm_cached(comp, cache, batch_size + restore_total, 2 * kv_hidden, hidden)
    attention = (
        run_gemm_cached(comp, cache, 1, context_len, head_dim)
        + run_gemm_cached(comp, cache, 1, head_dim, context_len)
    ) * batch_size * args.num_heads
    o_proj = run_gemm_cached(comp, cache, batch_size, hidden, hidden)
    gate_up = gate_up_cached(comp, cache, batch_size, hidden, args.intermediate_size)
    down = run_gemm_cached(comp, cache, batch_size, hidden, args.intermediate_size)

    recompute = 0
    if method == "ALISA":
        recompute_m = batch_size * alisa_recompute_tokens(args, decode_step)
        if recompute_m > 0:
            recompute = run_gemm_cached(
                comp,
                cache,
                recompute_m,
                2 * kv_hidden,
                hidden,
            )
    elif method == "Recompute":
        recompute_tokens = math.ceil(total_kv_len(args, decode_step) * args.recompute_ratio)
        recompute_m = batch_size * recompute_tokens
        recompute_qkv = run_gemm_cached(comp, cache, recompute_m, 3 * hidden, hidden)
        recompute_attention = (
            run_gemm_cached(comp, cache, 1, context_len, head_dim)
            + run_gemm_cached(comp, cache, 1, head_dim, context_len)
        ) * recompute_m * args.num_heads
        recompute_o = run_gemm_cached(comp, cache, recompute_m, hidden, hidden)
        recompute_gate_up = gate_up_cached(comp, cache, recompute_m, hidden, args.intermediate_size)
        recompute_down = run_gemm_cached(comp, cache, recompute_m, hidden, args.intermediate_size)
        recompute = recompute_qkv + recompute_attention + recompute_o + recompute_gate_up + recompute_down

    compute_ms = (
        (q_proj + kv_proj + attention + o_proj + gate_up + down + recompute)
        * args.num_layers
        / frequency
        * 1000
    )
    alisa_recompute_ms = (
        recompute * args.num_layers / frequency * 1000
        if method == "ALISA"
        else 0.0
    )
    storage = storage_for(args, method, decode_step, batch_size)
    offload_ms = (
        storage["host_transfer_bytes"]
        / (args.offload_bandwidth_gb_s * 1e9)
        * 1000
        if method in ["Offload", "ALISA", "SolidAttention"]
        else 0.0
    )
    return compute_ms, alisa_recompute_ms, offload_ms, context_len, restore
