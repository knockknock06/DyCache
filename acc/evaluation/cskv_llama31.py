"""Llama-3.1 compatibility for CSKV's pinned Transformers 4.38 implementation.

Use the exact official 4.44 Llama-3.1 RoPE functions, preserve FP32 frequencies,
and avoid allocating an unused 128k-square causal mask or full prompt logits.
The CSKV projection, training loss and native latent-cache code stay unchanged.
"""
import ast
import copy
import json
import math
from pathlib import Path
import types
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import LlamaConfig, AutoModelForCausalLM
from transformers.configuration_utils import PretrainedConfig

ROOT = Path(__file__).resolve().parents[1]
ROPE_SOURCE = ROOT / 'vendor/transformers_4_44_rope.py'


def rope_functions():
    names = {'_compute_default_rope_parameters','_compute_llama3_parameters'}
    functions = [n for n in ast.parse(ROPE_SOURCE.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(functions) == 2
    ns = dict(torch=torch,math=math,Optional=Optional,Tuple=Tuple,PretrainedConfig=PretrainedConfig)
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(ROPE_SOURCE),'exec'),ns)
    return ns['_compute_llama3_parameters']


class Llama31RotaryEmbedding(torch.nn.Module):
    def __init__(self,config,device=None):
        super().__init__()
        self.rope_config = copy.copy(config)
        self.rope_config.rope_scaling = copy.deepcopy(config.llama31_rope_scaling)
        # HF initializes these frequencies on CPU, then copies them to GPU.
        # GPU pow differs by a few FP32 ulps and can change BF16 long-context
        # sin/cos and greedy decode; reproduce the original CPU arithmetic.
        inv, self.attention_scaling = rope_functions()(self.rope_config,torch.device('cpu'))
        self.register_buffer('inv_freq',inv.to(device=device),persistent=False)

    def _apply(self,fn):
        super()._apply(fn)
        # Recompute from the original config, not from a rounded BF16 buffer.
        device = self.inv_freq.device
        inv, self.attention_scaling = rope_functions()(self.rope_config,torch.device('cpu'))
        self.inv_freq = inv.to(device=device)
        return self

    @torch.no_grad()
    def forward(self,x,position_ids):
        inv = self.inv_freq[None,:,None].float().expand(position_ids.shape[0],-1,1)
        positions = position_ids[:,None,:].float()
        device_type = x.device.type if x.device.type != 'mps' else 'cpu'
        with torch.autocast(device_type=device_type,enabled=False):
            freqs = (inv.float() @ positions.float()).transpose(1,2)
            emb = torch.cat((freqs,freqs),dim=-1)
            cos = emb.cos()*self.attention_scaling
            sin = emb.sin()*self.attention_scaling
        return cos.to(x.dtype),sin.to(x.dtype)


def config_for(path):
    data = json.loads((Path(path)/'config.json').read_text())
    scaling = data.pop('rope_scaling')
    assert scaling['rope_type'] == 'llama3'
    # Older Transformers otherwise allocates a 131072 x 131072 causal buffer.
    data['max_position_embeddings'] = 32
    cfg = LlamaConfig(**data,rope_scaling=None)
    cfg.llama31_rope_scaling = scaling
    cfg.original_context_limit = 131072
    return cfg


def causal_mask(self,attention_mask,input_tensor):
    # Our generation uses one unpadded example, a full prefill, then one token.
    # Native eager training needs the explicit triangular mask; SDPA can use
    # is_causal for prefill and no mask for single-token cached decoding.
    if attention_mask is not None:
        assert attention_mask.ndim == 2 and bool(torch.all(attention_mask == 1))
    if self.config._attn_implementation == 'sdpa':
        return None
    n = input_tensor.shape[1]
    mask = torch.full((n,n),torch.finfo(input_tensor.dtype).min,device=input_tensor.device,dtype=input_tensor.dtype)
    return torch.triu(mask,diagonal=1)[None,None]


def native_cskv_sdpa(query,key,value,**kwargs):
    if kwargs.get('attn_mask') is None:
        kwargs['is_causal'] = query.shape[-2] > 1
    return F.scaled_dot_product_attention(query,key,value,**kwargs)


def patch_cskv_classes():
    from cskv_src.modeling import modeling_llama as module
    def init(self):
        self.rotary_emb = Llama31RotaryEmbedding(self.config)
    module.LlamaAttentionForCSKV._init_rope = init
    module.LlamaAttentionForCSKVTrain._init_rope = init


def causal_quest_sdpa(attention,query,key,value,**kwargs):
    from evaluation.cskv_quest import quest_sdpa
    if kwargs.get('attn_mask') is None:
        kwargs['is_causal'] = query.shape[-2] > 1
    return quest_sdpa(attention,query,key,value,**kwargs)


def install_quest(model,budget):
    from evaluation.cskv_quest import install
    install(model,budget)
    for layer in model.model.layers:
        layer.self_attn.forward.__func__.__globals__['quest_native_sdpa'] = causal_quest_sdpa
    return model


def load(path,dtype=torch.bfloat16,training=False):
    cfg = config_for(path)
    model = AutoModelForCausalLM.from_pretrained(path,config=cfg,torch_dtype=dtype,
                   device_map='cuda:0',attn_implementation='eager' if training else 'sdpa',local_files_only=True)
    model.config.max_position_embeddings = 32768
    model.model._update_causal_mask = types.MethodType(causal_mask,model.model)
    for layer in model.model.layers:
        device = layer.self_attn.q_proj.weight.device
        layer.self_attn.rotary_emb = Llama31RotaryEmbedding(cfg,device)
        assert layer.self_attn.rotary_emb.inv_freq.dtype == torch.float32
    if not training:
        model.lm_head.register_forward_pre_hook(lambda _m,args:(args[0][:,-1:,:],))
        install_quest(model,None)
    return model.eval()
