"""Restore LongChat prompt K/V for the Table II accuracy check."""
from typing import NamedTuple

from torch import Tensor
from transformers.models.llama.modeling_llama import rotate_half


class PromptHidden(NamedTuple):
    hidden_states: Tensor
    position_ids: Tensor


def restore_prompt_kv(layer, prompt):
    batch, length, _ = prompt.hidden_states.shape
    shape = (batch, length, layer.num_key_value_heads, layer.head_dim)
    key = layer.k_proj(prompt.hidden_states).view(shape).transpose(1, 2)
    value = layer.v_proj(prompt.hidden_states).view(shape).transpose(1, 2)
    cos, sin = layer.rotary_emb(value, prompt.position_ids)
    key = (key * cos.unsqueeze(1)) + (rotate_half(key) * sin.unsqueeze(1))
    return key, value


def with_prompt_restore(layer, quest_forward):
    def forward(hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                output_attentions=False, use_cache=False, **kwargs):
        prefill = past_key_value is None
        if isinstance(past_key_value, PromptHidden):
            past_key_value = restore_prompt_kv(layer, past_key_value)
        output, weights, cache = quest_forward(hidden_states, attention_mask, position_ids,
                                               past_key_value, output_attentions, use_cache, **kwargs)
        if prefill and use_cache:
            cache = PromptHidden(hidden_states, position_ids)
        return output, weights, cache

    return forward
