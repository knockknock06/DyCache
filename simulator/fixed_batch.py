"""Compute and Full Offload timing for the fixed-batch ITL study."""

from types import SimpleNamespace

from llm_hkv_model_sweep_throughput import (
    active_intermediate_size, gate_up_cached, kv_hidden, method_restore, run_gemm_cached,
)


FULL_OFFLOAD_METHOD = "Full Offload"


BUDGET_CONFIGS = {
    1024: (0.10, 0.90),
    2048: (0.20, 0.80),
}


def make_args(cli_args, attention_budget):
    if attention_budget not in BUDGET_CONFIGS:
        raise ValueError(
            f"No KV/Hidden configuration for budget={attention_budget}; "
            f"available budgets: {sorted(BUDGET_CONFIGS)}"
        )
    kv_fraction, _ = BUDGET_CONFIGS[attention_budget]
    return SimpleNamespace(
        seq_len=cli_args.seq_len,
        attention_budget=attention_budget,
        array_height=cli_args.array_height,
        array_width=cli_args.array_width,
        frequency_mhz=cli_args.frequency_mhz,
        frequency=cli_args.frequency_mhz * 1e6,
        bytes_per_element=cli_args.bytes_per_element,
        kv_fraction=kv_fraction,
        offload_bandwidth_gb_s=cli_args.ssd_bandwidth_gb_s,
        ours_restore_per_request=cli_args.ours_restore_per_request,
        without_ours_restore_per_request=None,
    )


def compute_components_ms(args, comp, cache, model, batch_size, method):
    hidden = model.hidden_size
    head_dim = hidden // model.num_heads
    model_kv_hidden = kv_hidden(model)
    intermediate = active_intermediate_size(model)
    layers = model.num_layers
    to_ms = layers / args.frequency * 1000.0

    q_proj = run_gemm_cached(comp, cache, batch_size, hidden, hidden)
    kv_current = run_gemm_cached(
        comp,
        cache,
        batch_size,
        2 * model_kv_hidden,
        hidden,
    )
    o_proj = run_gemm_cached(comp, cache, batch_size, hidden, hidden)
    projection_cycles = q_proj + kv_current + o_proj

    context_len = (
        args.seq_len + 1
        if method == "Full KV Compute"
        else min(args.seq_len + 1, args.attention_budget)
    )
    attention_cycles = (
        run_gemm_cached(comp, cache, 1, context_len, head_dim)
        + run_gemm_cached(comp, cache, 1, head_dim, context_len)
    ) * batch_size * model.num_heads

    mlp_cycles = (
        gate_up_cached(comp, cache, batch_size, hidden, intermediate)
        + run_gemm_cached(comp, cache, batch_size, hidden, intermediate)
    )

    restore_cycles = 0.0
    restore_per_request = method_restore(args, method)
    if restore_per_request:
        restore_total = batch_size * restore_per_request
        kv_with_restore = run_gemm_cached(
            comp,
            cache,
            batch_size + restore_total,
            2 * model_kv_hidden,
            hidden,
        )
        restore_cycles = max(0.0, kv_with_restore - kv_current)

    fetch_ms = 0.0
    if method == FULL_OFFLOAD_METHOD:
        active = min(args.seq_len + 1, args.attention_budget)
        transferred = batch_size * active * 2 * model_kv_hidden * args.bytes_per_element * layers
        fetch_ms = transferred / (args.offload_bandwidth_gb_s * 1e9) * 1000.0

    return {
        "Projections": projection_cycles * to_ms,
        "Attention": attention_cycles * to_ms,
        "MLP": mlp_cycles * to_ms,
        "H→KV restore": restore_cycles * to_ms,
        "Offload / Others": fetch_ms,
    }
