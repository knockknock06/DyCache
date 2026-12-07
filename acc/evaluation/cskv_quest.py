"""Quest decode masks inside native Mistral/CSKV SDPA attention.

Projections, RoPE, compressed cache updates and exact prefill stay native.
Selection uses the same sign bounds and page selector as the existing Quest.
"""
import ast
import copy
import inspect
import textwrap
import types
from functools import lru_cache

import torch
import torch.nn.functional as F

from evaluation.commonkv_quest import mask_logits


def quest_sdpa(attention, query, key, value, **kwargs):
    budget = attention.quest_token_budget
    if query.shape[-2] != 1 or attention.layer_idx < 2 or budget is None:
        return F.scaled_dot_product_attention(query, key, value, **kwargs)
    if budget >= key.shape[-2]:
        if getattr(attention, 'quest_audit', False):
            attention.quest_last_keep = torch.ones(query.shape[:-1] + (key.shape[-2],),
                                                   dtype=torch.bool, device=query.device)
        return F.scaled_dot_product_attention(query, key, value, **kwargs)
    assert not kwargs.get('is_causal', False), 'Single-token decode must not use a relative causal mask.'
    bias = kwargs.get('attn_mask')
    if bias is not None and bias.dtype == torch.bool:
        bias = torch.zeros_like(bias, dtype=query.dtype).masked_fill(~bias, torch.finfo(query.dtype).min)
    logits = torch.zeros(query.shape[:-1] + (key.shape[-2],), dtype=query.dtype, device=query.device)
    if bias is not None:
        logits = logits + bias[..., :key.shape[-2]]
    kwargs['attn_mask'] = mask_logits(attention, query, key, logits, bias, None)
    return F.scaled_dot_product_attention(query, key, value, **kwargs)


@lru_cache(maxsize=4)
def patched_forward(native):
    module = inspect.getmodule(native)
    tree = ast.parse(textwrap.dedent(inspect.getsource(native)))
    f = copy.deepcopy(tree.body[0])
    count = 0

    class Replace(ast.NodeTransformer):
        def visit_Call(self, node):
            nonlocal count
            node = self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'scaled_dot_product_attention':
                count += 1
                node.func = ast.Name(id='quest_native_sdpa', ctx=ast.Load())
                node.args.insert(0, ast.Name(id='self', ctx=ast.Load()))
            return node

    f = Replace().visit(f)
    assert count == 1, (native.__qualname__, count)
    namespace = dict(module.__dict__, quest_native_sdpa=quest_sdpa)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[f], type_ignores=[])),
                 inspect.getsourcefile(native), 'exec'), namespace)
    return namespace['forward']


def install(model, budget, chunk_size=16):
    assert model.config.num_attention_heads == 32 and model.config.num_key_value_heads == 8
    for layer in model.model.layers:
        attention = layer.self_attn
        attention.quest_token_budget = budget
        attention.quest_chunk_size = chunk_size
        if not hasattr(attention, 'quest_native_forward'):
            attention.quest_native_forward = attention.forward
            attention.forward = types.MethodType(patched_forward(attention.forward.__func__), attention)
    return model


def set_budget(model, budget):
    for layer in model.model.layers:
        layer.self_attn.quest_token_budget = budget
