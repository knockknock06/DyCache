"""CSKV channel dimensions and pure-latent packed KV restoration.

CSKV decomposes K and V independently, with dense up matrices across all
KV heads. No original-KV parallel branch, recent-token window, or quantization
is included here. Matrices below use PyTorch's [out_features, in_features]
weight convention. This models operation shapes/timing, not trained accuracy.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class CSKVShape:
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    k_density: float = 0.5
    v_density: float = 0.5

    def __post_init__(self):
        if min(self.hidden_size, self.num_heads, self.num_kv_heads) <= 0:
            raise ValueError("Model dimensions must be positive")
        if self.hidden_size % self.num_heads or self.num_heads % self.num_kv_heads:
            raise ValueError("Invalid attention head dimensions")
        for density in (self.k_density, self.v_density):
            if not 0 < density <= 1 or int(self.head_dim * density) == 0:
                raise ValueError("Density must yield at least one channel per KV head")

    @property
    def head_dim(self):
        return self.hidden_size // self.num_heads

    @property
    def kv_dim(self):
        return self.num_kv_heads * self.head_dim

    @property
    def k_rank(self):
        return self.num_kv_heads * int(self.head_dim * self.k_density)

    @property
    def v_rank(self):
        return self.num_kv_heads * int(self.head_dim * self.v_density)

    @property
    def latent_dim(self):
        return self.k_rank + self.v_rank

    @property
    def weight_shapes(self):
        return {
            "k_down": (self.k_rank, self.hidden_size),
            "v_down": (self.v_rank, self.hidden_size),
            "k_up": (self.kv_dim, self.k_rank),
            "v_up": (self.kv_dim, self.v_rank),
        }

    @property
    def factor_parameters_per_layer(self):
        return (self.hidden_size + self.kv_dim) * self.latent_dim

    def latent_cache_bytes(self, batch_size, seq_len, num_layers, bytes_per_element=2):
        return batch_size * seq_len * num_layers * self.latent_dim * bytes_per_element


class SimulatorCSKV:
    def __init__(self, comp, shape, gemm_cache=None):
        self.comp = comp
        self.shape = shape
        self.gemm_cache = {} if gemm_cache is None else gemm_cache

    def gemm(self, m, n, k):
        key = (m, n, k)
        if key not in self.gemm_cache:
            self.gemm_cache[key] = self.comp.run_gemm_dense(*key)
        return self.gemm_cache[key]

    def run_down(self, current_tokens):
        # K/V down projections share hidden inputs and can concatenate outputs.
        # This is scheduling fusion, not a joint K/V low-rank factorization.
        return self.gemm(current_tokens, self.shape.latent_dim, self.shape.hidden_size)

    def run_up(self, packed_tokens):
        # Distinct K and V latents: preserve two GEMMs, avoid multiplying the
        # zeros in a synthetic block-diagonal joint up matrix.
        return (
            self.gemm(packed_tokens, self.shape.kv_dim, self.shape.k_rank)
            + self.gemm(packed_tokens, self.shape.kv_dim, self.shape.v_rank)
        )

    def run_decode_projection(self, batch_size, restore_per_request, restore_mapping="packed"):
        """Project current hidden once; restore historical latent with shared ups.

        Packed scheduling joins current and historical latent rows in each
        K/V up GEMM. Separate scheduling executes current ups and historical
        batched ups sequentially. Both preserve independent K and V factors.
        """
        if batch_size <= 0 or restore_per_request < 0:
            raise ValueError("Invalid batch size or restore count")
        if restore_mapping not in {"packed", "separate"}:
            raise ValueError(f"Unknown latent restore mapping: {restore_mapping}")
        down = self.run_down(batch_size)
        current_up = self.run_up(batch_size)
        packed_up = self.run_up(batch_size * (1 + restore_per_request))
        if restore_mapping == "separate":
            historical_up = self.run_up(batch_size * restore_per_request) if restore_per_request else 0
            total_up = current_up + historical_up
        else:
            total_up = packed_up
        restore_cycles = max(0, total_up - current_up)
        return {
            "down_cycles": down,
            "current_up_cycles": current_up,
            "packed_up_cycles": packed_up,
            "current_projection_cycles": down + current_up,
            "restore_cycles": restore_cycles,
            "total_up_cycles": total_up,
            "total_projection_cycles": down + total_up,
            "restore_mapping": restore_mapping,
            "down_tokens": batch_size,
            "up_tokens": batch_size * (1 + restore_per_request),
        }

    def run_restore_ablation(self, batch_size, restore_per_request):
        """Restore-only 2x2 control: representation x token scheduling.

        Serial controls process every historical token independently. Packed
        controls report incremental cost over the current-token projection.
        Hidden controls use this GQA model's native KV output dimensions;
        they are compute-kernel references, not complete cache schemes.
        """
        projection = self.run_decode_projection(batch_size, restore_per_request)
        tokens = batch_size * restore_per_request
        hidden_current = self.gemm(batch_size, 2 * self.shape.kv_dim, self.shape.hidden_size)
        hidden_packed = self.gemm(batch_size + tokens, 2 * self.shape.kv_dim, self.shape.hidden_size)
        return {
            "latent_packed_cycles": projection["restore_cycles"],
            "latent_serial_cycles": tokens * self.run_up(1),
            "hidden_packed_cycles": max(0, hidden_packed - hidden_current),
            "hidden_serial_cycles": tokens * self.gemm(1, 2 * self.shape.kv_dim, self.shape.hidden_size),
        }
