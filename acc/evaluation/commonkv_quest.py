"""Apply the same GQA-aware Quest page selection to exact and CommonKV keys.

Only the decoded attention logits are masked. Native projections, cache layout,
RoPE, prefill, and CommonKV merging remain in their original model forward.
"""
import ast
import copy
import inspect
from functools import lru_cache
from pathlib import Path
import types

import torch

from evaluation.quest_attention import local_heavy_hitter_mask

ROOT = Path(__file__).resolve().parents[1]
QUEST_SOURCE = ROOT / 'evaluation/quest_attention.py'


@lru_cache(maxsize=1)
def _score_function():
    # Compile the existing Quest sign-bound/page-score statements unchanged.
    tree = ast.parse(QUEST_SOURCE.read_text())
    source = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    start = next(i for i, n in enumerate(source.body) if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'sign' for t in n.targets))
    end = next(i for i, n in enumerate(source.body) if isinstance(n, ast.If)
               and ast.unparse(n.test).startswith('attn_weights.size()'))
    body = copy.deepcopy(source.body[start:end])
    f = ast.parse('def scores(self, query_states, key_states):\n    pass').body[0]
    f.body = body + [ast.Return(value=ast.Name(id='quantized_weight', ctx=ast.Load()))]
    namespace = dict(torch=torch)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[f], type_ignores=[])), str(QUEST_SOURCE), 'exec'), namespace)
    return namespace['scores']


def mask_logits(attention, query, key, logits, attention_mask, position_ids):
    budget = attention.quest_token_budget
    if budget is None or query.shape[-2] != 1 or attention.layer_idx < 2:
        return logits
    assert query.shape[1] == key.shape[1] == attention.num_heads == 32
    scores = _score_function()(types.SimpleNamespace(chunk_size=attention.quest_chunk_size), query, key)
    if attention_mask is not None:
        scores = scores + attention_mask[..., :key.shape[-2]]
        scores = torch.max(scores, torch.tensor(torch.finfo(scores.dtype).min, device=scores.device))
    keep = local_heavy_hitter_mask(scores, budget, attention.quest_chunk_size)
    diagonal = position_ids[0, 0].item() if position_ids is not None else key.shape[-2] - 1
    keep = torch.tril(keep, diagonal=diagonal)
    if getattr(attention, 'quest_audit', False):
        attention.quest_last_keep = keep.detach()
    return logits.masked_fill(~keep, torch.finfo(logits.dtype).min)


def install(model, budget, chunk_size=16):
    for layer in model.model.layers:
        attention = layer.self_attn
        attention.quest_token_budget = budget
        attention.quest_chunk_size = chunk_size
        if hasattr(attention, 'quest_native_forward'):
            continue
        native = attention.forward
        module = inspect.getmodule(native)
        source = inspect.getsourcefile(native)
        tree = ast.parse(Path(source).read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == attention.__class__.__name__)
        f = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward'))
        index = next(i for i, n in enumerate(f.body) if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'attn_weights' for t in n.targets))
        assert 'torch.matmul(query_states' in ast.unparse(f.body[index])
        f.body[index+1:index+1] = ast.parse('attn_weights = quest_mask_logits(self, query_states, key_states, attn_weights, attention_mask, position_ids)').body
        namespace = dict(module.__dict__, quest_mask_logits=mask_logits)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[f], type_ignores=[])), source, 'exec'), namespace)
        attention.quest_native_forward = native
        attention.forward = types.MethodType(namespace['forward'], attention)
    return model


def set_budget(model, budget):
    for layer in model.model.layers:
        layer.self_attn.quest_token_budget = budget
