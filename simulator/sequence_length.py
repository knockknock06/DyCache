"""Numeric functions from Focus simulator/utils/llm_hkv_seqlen_sweep_sa256.py."""

import math

import pandas as pd


STAGE_ORDER = [
    "qkv_proj_with_hkv",
    "attention_qk_attnv",
    "o_proj",
    "gate_up_proj_act",
    "down_proj",
    "recompute_kv",
    "offload_load_kv",
]


def parse_int_list(value):
    values = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start, end = item.split("-", 1)
            values.extend(range(int(start), int(end) + 1))
        else:
            values.append(int(item))
    return values


def ours_restore_for_seq_len(args, seq_len):
    seq_lens = parse_int_list(args.seq_lens)
    restore_values = [int(round(v)) for v in pd.Series(range(len(seq_lens))).map(
        lambda i: args.ours_restore_min
        if len(seq_lens) == 1
        else args.ours_restore_min + i * (args.ours_restore_max - args.ours_restore_min) / (len(seq_lens) - 1)
    )]
    return dict(zip(seq_lens, restore_values))[seq_len]


def attention_budget_for_seq_len(args, seq_len):
    if args.attention_budget_ratio > 0:
        return max(1, int(round(seq_len * args.attention_budget_ratio)))
    return args.attention_budget


def method_restore(args, seq_len, method):
    if method == "Ours":
        return ours_restore_for_seq_len(args, seq_len)
    if method == "w/o Ours":
        active_kv = min(seq_len + 1, attention_budget_for_seq_len(args, seq_len))
        return int(math.ceil(active_kv * (1.0 - args.kv_fraction)))
    if method == "H-Cache":
        return attention_budget_for_seq_len(args, seq_len)
    return 0


def full_kv_bytes(args, seq_len, batch_size):
    return batch_size * seq_len * 2 * args.hidden_size * args.bytes_per_element * args.num_layers


def full_hidden_bytes(args, seq_len, batch_size):
    return batch_size * seq_len * args.hidden_size * args.bytes_per_element * args.num_layers


def restored_kv_bytes(args, batch_size, restore_per_request):
    return batch_size * restore_per_request * 2 * args.hidden_size * args.bytes_per_element


def storage_for(args, seq_len, method, restore_per_request, batch_size):
    full_kv = full_kv_bytes(args, seq_len, batch_size)
    full_hidden = full_hidden_bytes(args, seq_len, batch_size)
    restored = restored_kv_bytes(args, batch_size, restore_per_request)

    if method in ["Full KV Sparse Compute", "Full KV Compute"]:
        base_kv = full_kv
        restored_bytes = 0.0
        hidden = 0.0
        host = 0.0
    elif method in ["Ours", "w/o Ours"]:
        base_kv = args.kv_fraction * full_kv
        restored_bytes = restored
        hidden = args.hidden_fraction * full_hidden
        host = 0.0
    elif method == "H-Cache":
        base_kv = 0.0
        restored_bytes = restored
        hidden = full_hidden
        host = 0.0
    elif method == "Recompute":
        base_kv = (1.0 - args.recompute_ratio) * full_kv
        restored_bytes = 0.0
        hidden = 0.0
        host = 0.0
    elif method == "Offload":
        base_kv = (1.0 - args.offload_ratio) * full_kv
        restored_bytes = 0.0
        hidden = 0.0
        host = args.offload_ratio * full_kv
    else:
        raise ValueError(method)

    total_device = base_kv + restored_bytes + hidden
    return {
        "base_kv_cache_bytes": base_kv,
        "restored_kv_cache_bytes": restored_bytes,
        "hidden_state_cache_bytes": hidden,
        "host_offloaded_kv_bytes": host,
        "total_device_bytes": total_device,
        "total_system_bytes": total_device + host,
    }


def run_gemm_cached(comp, cache, m_size, n_size, k_size):
    key = (int(m_size), int(n_size), int(k_size))
    if key not in cache:
        cache[key] = comp.run_gemm_dense(*key)
    return cache[key]


def run_gate_up_cached(comp, cache, m_size, hidden_size, intermediate_size):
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


def compute_per_layer(comp, cache, args, seq_len, batch_size, method, restore_per_request):
    hidden = args.hidden_size
    head_dim = hidden // args.num_heads
    kv_hidden = args.num_kv_heads * head_dim
    attention_budget = attention_budget_for_seq_len(args, seq_len)
    if method == "Full KV Compute":
        context_len = seq_len + 1
    else:
        context_len = min(seq_len + 1, attention_budget)
    restore_total = 0 if method in ["Full KV Sparse Compute", "Full KV Compute", "Offload", "Recompute"] else batch_size * restore_per_request

    q_proj = run_gemm_cached(comp, cache, batch_size, hidden, hidden)
    kv_proj = run_gemm_cached(comp, cache, batch_size + restore_total, 2 * kv_hidden, hidden)
    qkv = q_proj + kv_proj
    qk = run_gemm_cached(comp, cache, 1, context_len, head_dim) * batch_size * args.num_heads
    sv = run_gemm_cached(comp, cache, 1, head_dim, context_len) * batch_size * args.num_heads
    o_proj = run_gemm_cached(comp, cache, batch_size, hidden, hidden)
    gate_up = run_gate_up_cached(comp, cache, batch_size, hidden, args.intermediate_size)
    down = run_gemm_cached(comp, cache, batch_size, hidden, args.intermediate_size)

    recompute_cycles = 0
    if method == "Recompute":
        recompute_tokens_per_request = math.ceil(seq_len * args.recompute_ratio)
        recompute_m = batch_size * recompute_tokens_per_request
        recompute_qkv = run_gemm_cached(comp, cache, recompute_m, 3 * hidden, hidden)
        recompute_qk = run_gemm_cached(comp, cache, 1, context_len, head_dim) * recompute_m * args.num_heads
        recompute_sv = run_gemm_cached(comp, cache, 1, head_dim, context_len) * recompute_m * args.num_heads
        recompute_o = run_gemm_cached(comp, cache, recompute_m, hidden, hidden)
        recompute_gate_up = run_gate_up_cached(comp, cache, recompute_m, hidden, args.intermediate_size)
        recompute_down = run_gemm_cached(comp, cache, recompute_m, hidden, args.intermediate_size)
        recompute_cycles = (
            recompute_qkv
            + recompute_qk
            + recompute_sv
            + recompute_o
            + recompute_gate_up
            + recompute_down
        )

    return {
        "qkv_proj_with_hkv": qkv,
        "attention_qk_attnv": qk + sv,
        "o_proj": o_proj,
        "gate_up_proj_act": gate_up,
        "down_proj": down,
        "recompute_kv": recompute_cycles,
        "offload_load_kv": 0,
        "q_proj_cycles_per_layer": q_proj,
        "kv_proj_cycles_per_layer": kv_proj,
        "context_len": context_len,
        "head_dim": head_dim,
        "kv_hidden": kv_hidden,
    }


def compute_ms_total(args, per_layer, include_offload_ms=0.0):
    cycles = sum(per_layer[stage] for stage in STAGE_ORDER[:-1])
    return cycles * args.num_layers / args.frequency * 1000 + include_offload_ms
