"""Decode-step compute and the per-step restoration counts."""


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


def compute_ms(args, comp, cache, frequency, decode_step, method, batch_size):
    hidden = args.hidden_size
    head_dim = hidden // args.num_heads
    kv_hidden = args.num_kv_heads * head_dim
    restore = restore_for(args, method, decode_step)
    restore_total = batch_size * restore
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

    cycles = q_proj + kv_proj + attention + o_proj + gate_up + down
    return cycles * args.num_layers / frequency * 1000
