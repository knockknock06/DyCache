"""Capacity-constrained GQA baselines with CSKV latent packed restoration.

ALISA is an explicit GQA adaptation: retain the panel's KV residency plus
full hidden activations, assume 50% of sparse selections hit resident KV,
and reconstruct 1% of sequence tokens from hidden. Its byte budget is checked
independently, because matching the much larger Ours batch would exceed memory.
"""

import math

from core.simulator_cskv import CSKVShape, SimulatorCSKV

METHODS = ["ALISA", "Full KV Compute", "H-Cache", "w/o Ours",
           "Full KV Sparse Compute", "SolidAttention", "Ours"]
LATENT_METHODS = {"w/o Ours", "Ours"}


class GQAModelSweep:
    def __init__(self, args, model, comp, gemm_cache=None):
        self.args, self.model, self.comp = args, model, comp
        self.shape = CSKVShape(model.hidden_size, model.num_heads, model.num_kv_heads)
        self.cskv = SimulatorCSKV(comp, self.shape, gemm_cache)

    def restore_count(self, method):
        a = self.args
        if method == "Ours":
            return a.ours_restore_per_request
        if method == "w/o Ours":
            return round(a.attention_budget * (1 - a.kv_fraction))
        if method == "H-Cache":
            return min(a.attention_budget, a.seq_len + 1)
        return 0

    def alisa_recompute_tokens(self):
        a = self.args
        return min(math.ceil(a.seq_len * a.alisa_recompute_ratio),
                   math.floor(min(a.attention_budget, a.seq_len + 1) *
                              (1 - a.alisa_dram_budget_fraction)))

    def storage(self, method, batch):
        a, m, s = self.args, self.model, self.shape
        full_kv = batch * a.seq_len * 2 * s.kv_dim * a.bytes_per_element * m.num_layers
        full_latent = s.latent_cache_bytes(batch, a.seq_len, m.num_layers, a.bytes_per_element)
        full_hidden = batch * a.seq_len * m.hidden_size * a.bytes_per_element * m.num_layers
        token_kv = batch * 2 * s.kv_dim * a.bytes_per_element
        budget = min(a.attention_budget, a.seq_len + 1)
        native = latent = hidden = host = fetch = staging = 0
        if method in {"Full KV Compute", "Full KV Sparse Compute"}:
            native = full_kv
        elif method in {"Ours", "w/o Ours"}:
            native, latent = a.kv_fraction * full_kv, (1 - a.kv_fraction) * full_latent
        elif method == "H-Cache":
            # Preserve the original baseline: cache all historical hidden
            # states and retain the native, unfactorized Wk/Wv weights.
            hidden = full_hidden
        elif method == "SolidAttention":
            host = full_kv
            staging = token_kv * budget
            fetch = staging * m.num_layers
        elif method == "ALISA":
            # Keep the panel's native KV-residency fraction; retain full hidden
            # activations for native KV reconstruction, not CSKV latents.
            native, hidden = a.kv_fraction * full_kv, full_hidden
            backend = budget * (1 - a.alisa_dram_budget_fraction)
            recomputed = self.alisa_recompute_tokens()
            host = max(0, full_kv - native - token_kv * recomputed * m.num_layers)
            staging = token_kv * backend
            fetch = token_kv * (backend - recomputed) * m.num_layers
        else:
            raise ValueError(f"Unknown method: {method}")
        restore = self.restore_count(method)
        workspace = token_kv * restore
        allocation = 0 if method == "ALISA" else native * a.kv_allocation_overhead
        parameters = round(m.param_count_b * 1e9)
        if method in LATENT_METHODS:
            parameters += m.num_layers * (s.factor_parameters_per_layer - 2 * m.hidden_size * s.kv_dim)
        weights = parameters * a.weight_bytes_per_param
        cache = native + latent + hidden + workspace + staging + allocation
        return {"weight_bytes": weights, "resident_kv_bytes": native,
                "latent_cache_bytes": latent, "hidden_cache_bytes": hidden,
                "restore_workspace_bytes": workspace, "staging_bytes": staging,
                "kv_allocation_overhead_bytes": allocation, "host_offloaded_bytes": host,
                "host_transfer_bytes": fetch, "cache_device_bytes": cache,
                "device_bytes": weights + cache}

    def evaluate(self, method, batch):
        a, m, s = self.args, self.model, self.shape
        g = self.cskv.gemm
        restore = self.restore_count(method)
        projection = {"down_cycles": 0, "current_up_cycles": 0, "packed_up_cycles": 0,
                      "restore_cycles": 0, "down_tokens": 0, "up_tokens": 0}
        hidden_restore_cycles = hidden_packed_cycles = hidden_packed_tokens = 0
        if method in LATENT_METHODS:
            projection.update(self.cskv.run_decode_projection(
                batch, restore, getattr(a, "latent_restore_mapping", "packed")))
            kv_current = projection["current_projection_cycles"]
        else:
            kv_current = g(batch, 2 * s.kv_dim, m.hidden_size)
            if method == "H-Cache":
                # Match the original H-Cache fused current+historical KV GEMM.
                # Report the historical increment separately to avoid counting
                # the current-token projection twice.
                hidden_packed_tokens = batch * (1 + restore)
                hidden_packed_cycles = g(hidden_packed_tokens, 2 * s.kv_dim, m.hidden_size)
                hidden_restore_cycles = max(0, hidden_packed_cycles - kv_current)
        projection_cycles = 2 * g(batch, m.hidden_size, m.hidden_size) + kv_current
        context = a.seq_len + 1 if method == "Full KV Compute" else min(a.seq_len + 1, a.attention_budget)
        attention_cycles = (g(1, context, s.head_dim) + g(1, s.head_dim, context)) * batch * m.num_heads
        gate_up = max(g(batch, 2 * m.intermediate_size, m.hidden_size),
                      math.ceil(batch * m.intermediate_size / self.comp.accelerator.systolic_config["array_width"]))
        mlp_cycles = gate_up + g(batch, m.hidden_size, m.intermediate_size)
        recomputed = self.alisa_recompute_tokens() if method == "ALISA" else 0
        recompute_cycles = g(batch * recomputed, 2 * s.kv_dim, m.hidden_size) if recomputed else 0
        factor = m.num_layers / a.frequency * 1000
        components = {"Projections_ms": projection_cycles * factor,
                      "Attention_ms": attention_cycles * factor,
                      "MLP_ms": mlp_cycles * factor,
                      "Latent_to_KV_restore_ms": projection["restore_cycles"] * factor,
                      "Hidden_to_KV_restore_ms": hidden_restore_cycles * factor,
                      "ALISA_recompute_ms": recompute_cycles * factor}
        compute_ms = sum(components.values())
        storage = self.storage(method, batch)
        fetch_ms = storage["host_transfer_bytes"] / (a.offload_bandwidth_gb_s * 1e9) * 1000
        extra_fetch_ms = fetch_ms if method == "ALISA" else a.solidattention_miss_fetch_ratio * fetch_ms
        total_ms = compute_ms + extra_fetch_ms
        return {"model": m.name, "attention_budget": a.attention_budget,
                "kv_fraction": a.kv_fraction, "method": method, "selected_batch_size": batch,
                "used_device_GB": storage["device_bytes"] / 1e9,
                "cache_device_GB": storage["cache_device_bytes"] / 1e9,
                **storage, **components,
                "compute_ms": compute_ms, "full_fetch_ms": fetch_ms,
                "added_fetch_ms": extra_fetch_ms, "decode_total_ms": total_ms,
                "throughput_tokens_per_s": batch * 1000 / total_ms,
                "restore_tokens_per_request": restore,
                "restore_latent_per_request": restore if method in LATENT_METHODS else 0,
                "restore_hidden_per_request": restore if method == "H-Cache" else 0,
                "alisa_recompute_tokens_per_request": recomputed,
                "alisa_fetched_tokens_per_request": (
                    min(a.attention_budget, a.seq_len + 1) * (1 - a.alisa_dram_budget_fraction) - recomputed
                    if method == "ALISA" else 0),
                "down_M": projection["down_tokens"], "packed_up_M": projection["up_tokens"],
                "down_ms": projection["down_cycles"] * factor,
                "current_up_ms": projection["current_up_cycles"] * factor,
                "packed_up_ms": projection["packed_up_cycles"] * factor,
                "packed_hidden_to_kv_M": hidden_packed_tokens,
                "packed_hidden_to_kv_ms": hidden_packed_cycles * factor,
                "status": "ok" if storage["device_bytes"] <= a.memory_budget_gb * 1e9 else "OOM"}

    def select(self, method, forced_batch=None):
        # All cache/workspace terms are linear in batch; weights are constant.
        unit = self.storage(method, 1)
        limit = math.floor((self.args.memory_budget_gb * 1e9 - unit["weight_bytes"]) /
                           unit["cache_device_bytes"])
        limit = min(limit, self.args.max_batch_size)
        batches = [forced_batch] if forced_batch is not None else range(1, limit + 1)
        candidates = [self.evaluate(method, b) for b in batches if 0 < b <= limit]
        if not candidates:
            result = self.evaluate(method, forced_batch or 1)
            result.update(status="OOM", throughput_tokens_per_s=0)
            return result, [result]
        best = max(candidates, key=lambda r: (r["throughput_tokens_per_s"], -r["selected_batch_size"]))
        return best.copy(), candidates
