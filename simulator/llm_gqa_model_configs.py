"""Shared model dimensions for the CSKV GQA sweep and its ablations."""

from dataclasses import asdict, dataclass

from core.simulator_cskv import CSKVShape
from llm_hkv_model_sweep_throughput import ModelShape


@dataclass(frozen=True)
class GQAModelConfig:
    name: str
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    num_layers: int
    intermediate_size: int
    vocab_size: int
    qkv_bias: bool = False

    @property
    def cskv_shape(self):
        return CSKVShape(self.hidden_size, self.num_heads, self.num_kv_heads)

    @property
    def parameter_count(self):
        # Untied embeddings and LM head, SwiGLU MLP, two block RMSNorms,
        # and the final RMSNorm. Qwen2.5 additionally has Q/K/V biases.
        d, kv = self.hidden_size, self.cskv_shape.kv_dim
        block = 2 * d * d + 2 * d * kv + 3 * d * self.intermediate_size + 2 * d
        if self.qkv_bias:
            block += d + 2 * kv
        return 2 * self.vocab_size * d + self.num_layers * block + d

    def model_shape(self):
        return ModelShape(self.name, self.hidden_size, self.num_heads, self.num_kv_heads,
                          self.num_layers, self.intermediate_size, self.parameter_count / 1e9)

    def manifest(self):
        shape = self.cskv_shape
        return {**asdict(self), "head_dim": shape.head_dim,
                "native_parameter_count": self.parameter_count,
                "native_weight_bytes": self.parameter_count * 2,
                "k_rank": shape.k_rank, "v_rank": shape.v_rank,
                "latent_dim": shape.latent_dim, "cskv_weight_shapes": shape.weight_shapes}


GQA_MODEL_CONFIGS = (
    GQAModelConfig("Llama-3.1-8B-Instruct", 4096, 32, 8, 32, 14336, 128256),
    GQAModelConfig("Mistral-7B-Instruct-v0.2", 4096, 32, 8, 32, 14336, 32000),
    GQAModelConfig("Qwen2.5-14B-Instruct", 5120, 40, 8, 48, 13824, 152064, qkv_bias=True),
)
GQA_MODEL_BY_NAME = {config.name: config for config in GQA_MODEL_CONFIGS}
