"""LongChat MHA path extracted from the Quest trace generator."""

import math


def quest_selection_pages(num_pages, token_budget, page_size, selection_ratio=None):
    if num_pages < 1 or page_size < 1:
        raise ValueError("Page counts and page size must be positive")
    if selection_ratio is None:
        return min(max(3, token_budget // page_size), num_pages)
    if not 0 < selection_ratio <= 1:
        raise ValueError("Selection ratio must be in (0, 1]")
    return min(num_pages, max(1, math.ceil(selection_ratio * num_pages)))


def install_quest(model, recorder, token_budget, page_size, first_layer, selection_ratio=None):
    import torch
    import torch.nn.functional as F
    from transformers.models.llama.modeling_llama import LlamaAttention, apply_rotary_pos_emb

    heads = model.config.num_attention_heads
    if heads != model.config.num_key_value_heads:
        raise ValueError("This artifact requires multi-head attention")
    patched = 0
    for module in model.modules():
        if not isinstance(module, LlamaAttention) or module.layer_idx < first_layer:
            continue
        original = module.forward
        layer = module.layer_idx

        def forward(hidden_states, position_embeddings, attention_mask=None,
                    past_key_values=None, cache_position=None, _module=module,
                    _original=original, _layer=layer, **kwargs):
            if hidden_states.shape[1] != 1:
                return _original(hidden_states, position_embeddings, attention_mask,
                                 past_key_values=past_key_values,
                                 cache_position=cache_position, **kwargs)
            batch = hidden_states.shape[0]
            if batch != 1:
                raise ValueError("The Quest trace generator requires batch size one")
            q = _module.q_proj(hidden_states).view(batch, 1, heads, _module.head_dim).transpose(1, 2)
            k = _module.k_proj(hidden_states).view(batch, 1, heads, _module.head_dim).transpose(1, 2)
            v = _module.v_proj(hidden_states).view(batch, 1, heads, _module.head_dim).transpose(1, 2)
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if past_key_values is not None:
                k, v = past_key_values.update(k, v, _module.layer_idx,
                    {"sin": sin, "cos": cos, "cache_position": cache_position})
            seq = k.shape[-2]
            pages = (seq + page_size - 1) // page_size
            pad = pages * page_size - seq
            # The signed key maximum is the upper bound used by Quest for each page.
            sign = torch.where(q >= 0, 1.0, -1.0)
            signed_key = k * sign
            if pad:
                signed_key = F.pad(signed_key, (0, 0, 0, pad), value=torch.finfo(signed_key.dtype).min)
            maxima = signed_key.reshape(1, heads, pages, page_size, _module.head_dim).amax(dim=-2)
            scores = (q.abs().float() * maxima.float()).sum(dim=-1)
            choose = quest_selection_pages(pages, token_budget, page_size, selection_ratio)
            # Keep the original topk selection and separate stable ranking, including tie behavior.
            ids = scores.topk(choose, dim=-1).indices
            selected = torch.zeros_like(scores, dtype=torch.bool)
            selected.scatter_(-1, ids, True)
            rankings = torch.argsort(scores[0], dim=-1, descending=True, stable=True)

            page_ids = torch.arange(seq, device=q.device) // page_size
            selected_tokens = selected[:, :, page_ids].unsqueeze(2)
            logits = torch.matmul(q, k.transpose(-2, -1)) * _module.scaling
            if attention_mask is not None:
                logits = logits + attention_mask
            logits = logits.masked_fill(~selected_tokens, torch.finfo(logits.dtype).min)
            probs = F.softmax(logits.float(), dim=-1).to(q.dtype)
            out = torch.matmul(probs, v).transpose(1, 2).reshape(batch, 1, -1)
            out = _module.o_proj(out)

            step = recorder.per_head.get((_layer, 0), {}).get("steps", 0)
            if step < recorder.steps:
                recorder.observe(_layer, rankings.cpu().numpy(), selected[0].cpu().numpy(), pages, step)
            return out, None

        module.forward = forward
        patched += 1
    return patched
