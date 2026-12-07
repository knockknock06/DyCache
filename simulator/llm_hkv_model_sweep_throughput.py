"""Numeric functions from Focus simulator/utils/llm_hkv_model_sweep_throughput.py."""

import math
from dataclasses import dataclass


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


MHA_UNDER20_MODEL_SHAPES = [
    ModelShape("OPT-6.7B", 4096, 32, 32, 32, 16384, 6.70),
    ModelShape("Llama2-7B", 4096, 32, 32, 32, 11008, 6.74),
    ModelShape("Qwen1.5-7B", 4096, 32, 32, 32, 11008, 7.00),
    ModelShape("Llama2-13B", 5120, 40, 40, 40, 13824, 13.02),
    ModelShape("Qwen-14B", 5120, 40, 40, 40, 27392, 14.00),
    ModelShape("Qwen1.5-14B", 5120, 40, 40, 40, 13696, 14.20),
]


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
