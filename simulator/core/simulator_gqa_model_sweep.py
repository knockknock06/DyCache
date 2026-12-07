"""GQA decode compute with CSKV latent restoration."""

import math

from core.simulator_cskv import CSKVShape, SimulatorCSKV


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

    def compute_ms(self, method, batch):
        a, m, s = self.args, self.model, self.shape
        g = self.cskv.gemm
        restore = self.restore_count(method)
        latent_restore = hidden_restore = 0
        if method in LATENT_METHODS:
            projection = self.cskv.run_decode_projection(
                batch, restore, getattr(a, "latent_restore_mapping", "packed")
            )
            kv_current = projection["current_projection_cycles"]
            latent_restore = projection["restore_cycles"]
        else:
            kv_current = g(batch, 2 * s.kv_dim, m.hidden_size)
            if method == "H-Cache":
                kv_packed = g(batch * (1 + restore), 2 * s.kv_dim, m.hidden_size)
                hidden_restore = max(0, kv_packed - kv_current)

        projection = 2 * g(batch, m.hidden_size, m.hidden_size) + kv_current
        context = a.seq_len + 1 if method == "Full KV Compute" else min(a.seq_len + 1, a.attention_budget)
        attention = (g(1, context, s.head_dim) + g(1, s.head_dim, context)) * batch * m.num_heads
        gate_up = max(g(batch, 2 * m.intermediate_size, m.hidden_size),
                      math.ceil(batch * m.intermediate_size / self.comp.accelerator.systolic_config["array_width"]))
        mlp = gate_up + g(batch, m.hidden_size, m.intermediate_size)
        factor = m.num_layers / a.frequency * 1000
        return sum(cycles * factor for cycles in (projection, attention, mlp, latent_restore, hidden_restore))
