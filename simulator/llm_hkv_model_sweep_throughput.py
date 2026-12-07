"""MHA model shapes and per-layer decode compute."""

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
    restore_total = batch_size * restore_per_request
    q_proj = run_gemm_cached(comp, gemm_cache, batch_size, hidden, hidden)
    kv_proj = run_gemm_cached(comp, gemm_cache, batch_size + restore_total, 2 * model_kv_hidden, hidden)
    attention = (
        run_gemm_cached(comp, gemm_cache, 1, context_len, head_dim)
        + run_gemm_cached(comp, gemm_cache, 1, head_dim, context_len)
    ) * batch_size * model.num_heads
    o_proj = run_gemm_cached(comp, gemm_cache, batch_size, hidden, hidden)
    gate_up = gate_up_cached(comp, gemm_cache, batch_size, hidden, mlp_intermediate)
    down = run_gemm_cached(comp, gemm_cache, batch_size, hidden, mlp_intermediate)

    return q_proj + kv_proj + attention + o_proj + gate_up + down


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
