"""Numeric functions from Focus simulator/utils/plot_fixed_bs_latency_breakdown.py."""

from types import SimpleNamespace

from llm_hkv_model_sweep_throughput import (
    active_intermediate_size, alisa_recompute_tokens, capacity_device_bytes, gate_up_cached,
    kv_hidden, method_restore, run_gemm_cached, storage_for,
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
    kv_fraction, hidden_fraction = BUDGET_CONFIGS[attention_budget]
    return SimpleNamespace(
        seq_len=cli_args.seq_len,
        attention_budget=attention_budget,
        array_height=cli_args.array_height,
        array_width=cli_args.array_width,
        frequency_mhz=cli_args.frequency_mhz,
        frequency=cli_args.frequency_mhz * 1e6,
        bytes_per_element=cli_args.bytes_per_element,
        weight_bytes_per_param=cli_args.weight_bytes_per_param,
        include_weight_memory=True,
        memory_budget_gb=cli_args.memory_budget_gb,
        kv_fraction=kv_fraction,
        hidden_fraction=hidden_fraction,
        kv_allocation_overhead=cli_args.kv_allocation_overhead,
        offload_ratio=0.10,
        recompute_ratio=0.10,
        offload_bandwidth_gb_s=cli_args.ssd_bandwidth_gb_s,
        alisa_dram_budget_fraction=cli_args.alisa_dram_budget_fraction,
        alisa_recompute_ratio=cli_args.alisa_recompute_ratio,
        solidattention_load_ratio=1.0,
        solidattention_miss_overhead_ratio=0.10,
        solidattention_latency_model="compute_plus_miss_fetch",
        solidattention_miss_fetch_ratio=cli_args.solidattention_miss_fetch_ratio,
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

    alisa_cycles = 0.0
    if method == "ALISA":
        recompute_tokens = alisa_recompute_tokens(args)
        if recompute_tokens:
            alisa_cycles = run_gemm_cached(
                comp,
                cache,
                batch_size * recompute_tokens,
                2 * model_kv_hidden,
                hidden,
            )

    # Full Offload uses SolidAttention's all-KV-on-host, one-layer staging
    # layout, but its transfer time is fully additive rather than overlapped.
    storage_method = (
        "SolidAttention" if method == FULL_OFFLOAD_METHOD else method
    )
    storage = storage_for(
        args,
        model,
        storage_method,
        restore_per_request,
        batch_size,
    )
    full_ssd_fetch_ms = 0.0
    added_ssd_ms = 0.0
    if method in ("ALISA", "SolidAttention", FULL_OFFLOAD_METHOD):
        full_ssd_fetch_ms = (
            storage["host_transfer_bytes"]
            / (args.offload_bandwidth_gb_s * 1e9)
            * 1000.0
        )
        if method in ("ALISA", FULL_OFFLOAD_METHOD):
            added_ssd_ms = full_ssd_fetch_ms
        else:
            compute_ms = (
                projection_cycles
                + attention_cycles
                + mlp_cycles
            ) * to_ms
            added_ssd_ms = (
                max(0.0, full_ssd_fetch_ms - compute_ms)
                +
                args.solidattention_miss_fetch_ratio * full_ssd_fetch_ms
            )

    components = {
        "Projections": projection_cycles * to_ms,
        "Attention": attention_cycles * to_ms,
        "MLP": mlp_cycles * to_ms,
        "H→KV restore": restore_cycles * to_ms,
        "ALISA recompute": alisa_cycles * to_ms,
        "SSD fetch": added_ssd_ms,
    }
    device_bytes = capacity_device_bytes(args, model, storage)
    return components, {
        "restore_hidden_per_request": restore_per_request,
        "alisa_recompute_tokens_per_request": (
            alisa_recompute_tokens(args) if method == "ALISA" else 0
        ),
        "solidattention_full_prefetch_ms": (
            full_ssd_fetch_ms if method == "SolidAttention" else 0.0
        ),
        "used_device_GB": device_bytes / 1e9,
        "fits_memory_budget": device_bytes <= args.memory_budget_gb * 1e9,
    }
