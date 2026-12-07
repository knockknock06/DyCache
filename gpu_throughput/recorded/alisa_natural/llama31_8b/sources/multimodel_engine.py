"""Complete model-shaped GPU decoder for the requested cache mechanisms.

Controlled static residency and misses, real weights/prefill/attention/MLP.
This validates mechanisms and latency, not natural policy or model quality.
"""
import ast
from contextlib import contextmanager
import gc
import hashlib
import math
from pathlib import Path
import time
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
from transformers import AutoModelForCausalLM,AutoTokenizer
import triton
from multimodel_registry import ROOT,MODELS,FACTOR_NAME,model_path
from multimodel_quest import Quest,library
from multimodel_kernels import Attention,rotate,metadata_from_k,gather,write,finish,solid_scatter


class Cache:
    def __init__(self,e,method,b):
        self.e,self.method=e,method;self.pages=math.ceil((e.context+e.max_steps+16)/16)
        self.history=e.context//16;self.hot_count=math.ceil(.1*self.history);self.future=self.pages-self.history
        self.R=round(e.budget*.9) if method=='without_rp' else e.restore
        self.F=math.ceil(self.R/16);self.top=e.budget//16-1-self.F
        opt={'device':'cuda','dtype':torch.float16}
        self.metadata=torch.zeros(e.L,math.ceil(self.pages/16),2,16,e.KH,128,**opt)
        gen=torch.Generator(device='cuda').manual_seed(20261010+b)
        self.hot=(torch.randperm(self.history,device='cuda',generator=gen)[:self.hot_count].sort().values
                  if method=='without_rp' else torch.arange(self.hot_count,device='cuda')*self.history//self.hot_count)
        mask=torch.ones(self.history,device='cuda',dtype=torch.bool);mask[self.hot]=False;self.cold_ids=torch.where(mask)[0]
        self.cold_map=torch.full((self.history,),-1,device='cuda',dtype=torch.long);self.cold_map[self.cold_ids]=torch.arange(len(self.cold_ids),device='cuda')
        self.mask=torch.zeros(self.pages,device='cuda',dtype=torch.bool);self.mask[self.hot]=True;self.mask[self.history:]=True
        self.forced=[];self.positions=[];self.indices=[];self.maps=[]
        for l in range(e.L):
            ids=(self.cold_ids[torch.randperm(len(self.cold_ids),device='cuda',generator=gen)[:self.F]] if method=='without_rp'
                 else self.cold_ids[(torch.arange(self.F,device='cuda')+l*17)%len(self.cold_ids)])
            pos=(ids[:,None]*16+torch.arange(16,device='cuda')).flatten()[:self.R]
            self.forced.append(ids.int());self.positions.append(pos);self.indices.append(self.cold_map[pos//16]*16+pos%16)
        self.metrics={'restored_rows':[]}
        if method=='sparse_fullkv':self.full=torch.empty(e.L,self.pages,2,16,e.KH,128,**opt);return
        if method=='hcache':
            self.hidden=torch.empty(e.L,self.pages*16,e.H,**opt)
            self.last_slot=self.hot_count+self.F+self.future
            self.pool=torch.empty(self.last_slot+1,2,16,e.KH,128,**opt)
            self.mapping=torch.empty(self.pages,device='cuda',dtype=torch.int32);return
        self.scratch=e.L*self.hot_count;self.future_base=self.scratch+self.F
        self.pool=torch.empty(self.future_base+e.L*self.future,2,16,e.KH,128,**opt)
        self.tail=torch.empty(e.L,2,self.F*16-self.R,e.KH,128,**opt)
        for l in range(e.L):
            m=torch.full((self.pages,),-1,device='cuda',dtype=torch.int32)
            m[self.hot]=torch.arange(self.hot_count,device='cuda',dtype=torch.int32)+l*self.hot_count
            m[self.forced[l].long()]=torch.arange(self.F,device='cuda',dtype=torch.int32)+self.scratch
            m[self.history:]=torch.arange(self.future,device='cuda',dtype=torch.int32)+self.future_base+l*self.future
            self.maps.append(m)
        if method in ('ours','without_rp'):
            self.cold=torch.empty(e.L,len(self.cold_ids)*16,e.state_dim,**opt)
        elif method=='alisa':
            tokens=(self.cold_ids[:,None]*16+torch.arange(16,device='cuda')).flatten()
            self.host_tokens=tokens[tokens>=e.prefix]
            self.host_map=torch.full((e.context,),-1,dtype=torch.long);self.host_map[self.host_tokens.cpu()]=torch.arange(len(self.host_tokens))
            self.cpu=torch.empty(e.L,len(self.host_tokens),2,e.D,dtype=torch.float16)

    def initialize(self,l,h,k,v,state):
        e=self.e;metadata_from_k(k,self.metadata[l]);kp=k.reshape(-1,16,e.KH,128);vp=v.reshape_as(kp)
        if hasattr(self,'full'):self.full[l,:self.history,0].copy_(kp);self.full[l,:self.history,1].copy_(vp)
        elif self.method=='hcache':self.hidden[l,:e.context].copy_(h)
        else:
            j=l*self.hot_count;self.pool[j:j+self.hot_count,0].copy_(kp[self.hot]);self.pool[j:j+self.hot_count,1].copy_(vp[self.hot])
            if self.method in ('ours','without_rp'):
                self.cold[l].copy_(state.reshape(-1,16,e.state_dim)[self.cold_ids].reshape(-1,e.state_dim))
            else:
                self.cpu[l,:,0].copy_(k.reshape(-1,e.D).index_select(0,self.host_tokens))
                self.cpu[l,:,1].copy_(v.reshape(-1,e.D).index_select(0,self.host_tokens))
            off=self.R%16;page=self.forced[l][-1].long()
            self.tail[l,0].copy_(kp[page,off:]);self.tail[l,1].copy_(vp[page,off:])


class Engine:
    def __init__(self,key,context=15360,budget=1024,max_steps=96):
        self.key,self.context,self.budget,self.max_steps=key,context,budget,max_steps
        self.model=AutoModelForCausalLM.from_pretrained(str(model_path(key)),local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map='cuda').eval()
        self.tokenizer=AutoTokenizer.from_pretrained(str(model_path(key)),local_files_only=True,use_fast=True)
        self.layers=self.model.model.layers;c=self.model.config
        self.H,self.L,self.QH,self.KH=c.hidden_size,len(self.layers),c.num_attention_heads,c.num_key_value_heads
        assert self.H==self.QH*128 and self.QH%self.KH==0
        self.D=self.KH*128;self.gqa=self.KH<self.QH;self.state_dim=self.D if self.gqa else self.H
        self.restore=30 if self.gqa else 60;self.ratio=.0625 if self.gqa else .12
        self.positions=torch.arange(context+max_steps+16,device='cuda')
        rotary=getattr(self.model.model,'rotary_emb',None) or self.layers[0].self_attn.rotary_emb
        self.cos,self.sin=rotary(torch.empty(1,device='cuda',dtype=torch.float16),self.positions[None]);self.cos,self.sin=self.cos[0],self.sin[0]
        self.factor_cpu={};self.factor_provenance={};self.factors={};self.variant='original';self.profile=False;self.caches=[];self.audit=False
        self.prefix=0;self.policy=None;self.initialize_policy()

    def prepare_factors(self):
        if not self.gqa or self.factor_cpu:return
        spec=MODELS[self.key]
        if 'factors' in spec:
            for kind in ['k','v']:
                p=Path(spec['factors'])/FACTOR_NAME.format(kind);x=torch.load(p,map_location='cpu',weights_only=True)
                self.factor_cpu[kind]=[(a['weight'].half().contiguous(),b['weight'].half().contiguous()) for a,b in x]
                self.factor_provenance[kind]={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'method':'trained CSKV-50% checkpoint, no exact recent window'}
        else:
            src=Path('/home/bz132/Quest/third_party/CSKV/cskv_src/utils/training_utils.py');tree=ast.parse(src.read_text())
            fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='init_svd')
            ns={'torch':torch,'svd':torch.linalg.svd};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(src),'exec'),ns)
            folder=ROOT/'results/multimodel_baselines/factors'/self.key;folder.mkdir(parents=True,exist_ok=True)
            for kind in ['k','v']:
                p=folder/f'cskv50_init_{kind}.pt'
                if p.exists():rows=torch.load(p,map_location='cpu',weights_only=True)
                else:
                    rows=[]
                    for l,layer in enumerate(self.layers):
                        down,up=ns['init_svd'](getattr(layer.self_attn,kind+'_proj').weight,64,self.KH)
                        rows.append((down.half().cpu().contiguous(),up.half().cpu().contiguous()))
                        print('CSKV_SVD',self.key,kind,l+1,'/',self.L,flush=True)
                    torch.save(rows,p)
                self.factor_cpu[kind]=rows
                self.factor_provenance[kind]={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'method':'official CSKV init_svd at 50% rank; initialization only, not trained/accuracy validated','initializer_source':str(src),'initializer_sha256':hashlib.sha256(src.read_bytes()).hexdigest()}
        for rows in self.factor_cpu.values():
            assert len(rows)==self.L and all(tuple(a.shape)==(self.D//2,self.H) and tuple(b.shape)==(self.D,self.D//2) for a,b in rows)

    def activate(self,method):
        self.release();compressed=self.gqa and method in ('ours','without_rp')
        if compressed:self.prepare_factors()
        self.factors={};self.biases={}
        for layer in self.layers:
            layer.self_attn.k_proj.to('cpu' if compressed else 'cuda');layer.self_attn.v_proj.to('cpu' if compressed else 'cuda')
        if compressed:
            self.factors={k:[(a.cuda(),b.cuda()) for a,b in rows] for k,rows in self.factor_cpu.items()}
            self.biases={kind:[None if getattr(layer.self_attn,kind+'_proj').bias is None else
                               getattr(layer.self_attn,kind+'_proj').bias.half().cuda()
                               for layer in self.layers] for kind in ['k','v']}
        self.variant='cskv50' if compressed else 'original';gc.collect();torch.cuda.empty_cache()

    def initialize_policy(self):
        c=Cache(self,'alisa',0);values=sorted(int(v) for p in c.positions for v in p.cpu().tolist())
        target=round(self.ratio*len(values));cutoff=values[target-1]+1
        counts=[int((p<cutoff).sum()) for p in c.positions]
        self.prefix=cutoff;self.policy={'requested_ratio':self.ratio,'actual_ratio':target/len(values),'cold_demand_rows_per_sequence_step':len(values),'recomputed_rows_per_sequence_step':target,'rows_by_layer':counts,'deleted_prefix_tokens':cutoff,'full_preceding_layers_replayed':max(i for i,n in enumerate(counts) if n),'gpu_hot_kv_ratio':.1,'fixed_cold_demand_rows_per_sequence_layer':self.restore}
        del c;gc.collect();torch.cuda.empty_cache()

    def release(self):
        if torch.cuda.is_initialized():torch.cuda.synchronize()
        for n in ['caches','fast','packed','selector','attention','dense_pool','cpu_history','host_selected','fetch_gpu','restored','replay_tokens','replayed','audit_truth','solid_host','solid_corrections','solid_gpu','solid_correct','solid_ptrs','solid_ids','solid_bases','solid_positions','last_indices','selected','logical','bases','transfer_ready','transfer_free','phase_events','phase_event_pool','last_logits']:
            setattr(self,n,[] if n in ['caches','phase_events','phase_event_pool'] else None)
        gc.collect();torch.cuda.empty_cache()

    def prompts(self,text,batch):
        if not hasattr(self,'ids'):
            prefix=text[:4500000];prefix=prefix[:prefix.rfind(' ')]
            self.ids=torch.tensor(self.tokenizer(prefix,add_special_tokens=False,return_attention_mask=False)['input_ids'],dtype=torch.long)
        assert len(self.ids)>=self.context*batch,{'need':self.context*batch,'have':len(self.ids)}
        return self.ids[:self.context*batch].view(batch,self.context).clone()

    def allocate(self,method,batch,audit=False):
        self.method,self.B,self.audit=method,batch,audit;self.audit_rows=[];self.profile=False;opt={'device':'cuda','dtype':torch.float16}
        if method=='dense_fullkv':
            self.dense_pool=torch.empty(self.L,2,batch,self.context+self.max_steps+16,self.KH,128,**opt);return
        if method=='solidattention':
            self.allocate_solid();return
        self.caches=[Cache(self,method,b) for b in range(batch)];c=self.caches[0]
        self.R,self.F,self.top=c.R,c.F,c.top;ptr={'device':'cuda','dtype':torch.int64}
        mapped=method in ('ours','without_rp','alisa');self.mapped=mapped
        self.fast={}
        for name,fn in [('meta',lambda c,l:c.metadata[l]),('pool',lambda c,l:c.full[l] if hasattr(c,'full') else c.pool),('map',lambda c,l:c.maps[l] if mapped else None),('tail',lambda c,l:c.tail[l] if mapped else None),('cold',lambda c,l:c.cold[l] if method in ('ours','without_rp') else None)]:
            self.fast[name]=torch.tensor([[fn(c,l).data_ptr() if fn(c,l) is not None else 0 for c in self.caches] for l in range(self.L)],**ptr)
        self.fast['forced']=torch.stack([torch.stack([c.forced[l] for c in self.caches]) for l in range(self.L)])
        self.fast['positions']=torch.stack([torch.stack([c.positions[l] for c in self.caches]) for l in range(self.L)])
        self.fast['indices']=torch.stack([torch.stack([c.indices[l] for c in self.caches]) for l in range(self.L)])
        if mapped:self.fast['bases']=torch.tensor([[c.future_base+l*c.future-c.history for c in self.caches] for l in range(self.L)],**ptr)
        self.selector=Quest(self.fast['meta'],torch.stack([c.mask for c in self.caches]),self.QH,self.KH,self.top)
        self.selected=torch.empty(batch,self.QH,self.budget//16-1,device='cuda',dtype=torch.int32);self.logical=torch.empty_like(self.selected)
        self.attention=Attention(batch,self.QH,self.KH,c.pages);self.bases=torch.empty(batch,device='cuda',dtype=torch.int64)
        if method in ('ours','without_rp'):
            self.packed=[torch.empty(batch*(self.R+1),self.state_dim,**opt) for _ in range(2)]
            self.gather_stream=torch.cuda.Stream();self.gather_ready=[torch.cuda.Event() for _ in range(2)];self.gather_free=[torch.cuda.Event() for _ in range(2)]
            for e in self.gather_free:e.record()
        if method=='alisa':
            self.transfer_stream=torch.cuda.Stream();self.fetch_gpu=torch.empty(2,batch,self.R,2,self.D,**opt)
            self.restored=torch.empty(batch,self.R,2,self.D,**opt)
            self.transfer_ready=[torch.cuda.Event() for _ in range(2)];self.transfer_free=[torch.cuda.Event() for _ in range(2)]
            for e in self.transfer_free:e.record()
            self.deleted_rows=[];self.fetch_rows=[];self.host_selected=[]
            for l in range(self.L):
                pos=c.positions[l];inside=torch.where(pos<self.prefix)[0];outside=torch.where(pos>=self.prefix)[0]
                self.deleted_rows.append(inside);self.fetch_rows.append(outside)
                self.host_selected.append(torch.empty(batch,len(outside),2,self.D,dtype=torch.float16,pin_memory=True))

    @contextmanager
    def phase(self,name):
        if not self.profile:yield;return
        a,z=self.phase_event_pool[len(self.phase_events)];a.record();yield;z.record();self.phase_events.append((name,a,z))

    def kv(self,l,h):
        a=self.layers[l].self_attn
        if self.variant=='original':return a.k_proj(h).half(),a.v_proj(h).half(),h.half()
        zk,zv=[F.linear(h.half(),self.factors[k][l][0]) for k in ['k','v']]
        k,v=[F.linear(z,self.factors[kind][l][1]) for z,kind in [(zk,'k'),(zv,'v')]]
        for z,kind in [(k,'k'),(v,'v')]:
            bias=self.biases[kind][l]
            if bias is not None:z.add_(bias)
        return k,v,torch.cat([zk,zv],-1)

    def up(self,l,packed):
        a=self.layers[l].self_attn
        if not self.gqa:return a.k_proj(packed.bfloat16()).half(),a.v_proj(packed.bfloat16()).half()
        rank=self.D//2;k,v=F.linear(packed[:,:rank],self.factors['k'][l][1]),F.linear(packed[:,rank:],self.factors['v'][l][1])
        for z,kind in [(k,'k'),(v,'v')]:
            bias=self.biases[kind][l]
            if bias is not None:z.add_(bias)
        return k,v

    @torch.inference_mode()
    def prefill(self,prompts):
        start=time.perf_counter();tokens=[]
        if self.audit:self.audit_truth=[torch.empty(self.L,self.context+self.max_steps+16,2,self.KH,128,dtype=torch.float16) for _ in range(self.B)]
        for b in range(self.B):
            x=self.model.model.embed_tokens(prompts[b].cuda())
            for l,layer in enumerate(self.layers):
                h=layer.input_layernorm(x);q=rotate(layer.self_attn.q_proj(h).half(),self.positions[:self.context],self.cos,self.sin,self.QH)
                k,v,state=self.kv(l,h);k=rotate(k,self.positions[:self.context],self.cos,self.sin,self.KH);v=v.reshape(-1,self.KH,128)
                if self.audit:
                    self.audit_truth[b][l,:self.context,0].copy_(k);self.audit_truth[b][l,:self.context,1].copy_(v)
                if self.method=='dense_fullkv':self.dense_pool[l,0,b,:self.context].copy_(k);self.dense_pool[l,1,b,:self.context].copy_(v)
                elif self.method=='solidattention':self.cpu_history[b][l,:,0].copy_(k.reshape(-1,self.D));self.cpu_history[b][l,:,1].copy_(v.reshape(-1,self.D))
                else:self.caches[b].initialize(l,h,k,v,state)
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                    out=F.scaled_dot_product_attention(q.transpose(0,1)[None],k.transpose(0,1)[None],v.transpose(0,1)[None],is_causal=True,enable_gqa=self.gqa)
                x=x+layer.self_attn.o_proj(out[0].transpose(0,1).reshape(-1,self.H).bfloat16())
                for j in range(0,len(x),512):part=x[j:j+512];part.add_(layer.mlp(layer.post_attention_layernorm(part)))
            logits=self.model.lm_head(self.model.model.norm(x[-1:]));assert torch.isfinite(logits).all();tokens.append(logits.argmax(-1))
            print('PREFILL',self.key,self.method,b+1,'/',self.B,flush=True)
        if self.method=='alisa':
            self.replay_tokens=prompts[:,:self.prefix].cuda()
            for l,dst in enumerate(self.host_selected):
                for b,c in enumerate(self.caches):pos=c.positions[l][self.fetch_rows[l]].cpu();ix=c.host_map[pos];assert (ix>=0).all();dst[b].copy_(c.cpu[l].index_select(0,ix))
        if self.method=='solidattention':self.pack_solid()
        torch.cuda.synchronize();self.prefill_seconds=time.perf_counter()-start
        return torch.cat(tokens)

    def prefetch(self,l):
        slot=l%2
        with torch.cuda.stream(self.gather_stream):
            self.gather_stream.wait_event(self.gather_free[slot])
            gather[(self.R,self.B,triton.cdiv(self.state_dim,512))](self.fast['cold'][l],self.fast['indices'][l],self.packed[slot],self.B,self.R,self.state_dim,512)
            self.gather_ready[slot].record()

    def fetch(self,l):
        slot=l%2;n=len(self.fetch_rows[l])
        with torch.cuda.stream(self.transfer_stream):
            self.transfer_stream.wait_event(self.transfer_free[slot])
            if n:self.fetch_gpu[slot,:,:n].copy_(self.host_selected[l],non_blocking=True)
            self.transfer_ready[slot].record()

    def replay(self):
        self.replayed={};last=self.policy['full_preceding_layers_replayed'];B,N=self.replay_tokens.shape
        x=self.model.model.embed_tokens(self.replay_tokens);pos=self.positions[:N].repeat(B)
        for l in range(last+1):
            layer=self.layers[l];a=layer.self_attn;h=layer.input_layernorm(x)
            ids=self.caches[0].positions[l][self.deleted_rows[l]]
            if l==last:
                z=h.index_select(1,ids);k=rotate(a.k_proj(z).half(),ids.repeat(B),self.cos,self.sin,self.KH).reshape(B,-1,self.D)
                self.replayed[l]=torch.stack([k,a.v_proj(z).half()],2);break
            k=rotate(a.k_proj(h).half(),pos,self.cos,self.sin,self.KH).reshape(B,N,self.KH,128);v=a.v_proj(h).half().reshape_as(k)
            if len(ids):self.replayed[l]=torch.stack([k.index_select(1,ids).reshape(B,-1,self.D),v.index_select(1,ids).reshape(B,-1,self.D)],2)
            q=rotate(a.q_proj(h).half(),pos,self.cos,self.sin,self.QH).reshape(B,N,self.QH,128)
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):out=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),is_causal=True,enable_gqa=self.gqa)
            x=x+a.o_proj(out.transpose(1,2).reshape(B,N,self.H).bfloat16());flat=x.reshape(-1,self.H)
            for j in range(0,len(flat),512):part=flat[j:j+512];part.add_(layer.mlp(layer.post_attention_layernorm(part)))

    def prepare_hcache(self,l,position,h):
        packed,positions,page_lists=[],[],[]
        for b,c in enumerate(self.caches):
            c.hidden[l,position].copy_(h[b]);pages=torch.unique(self.logical[b].flatten().long(),sorted=True)
            pos=torch.cat([(pages[:,None]*16+torch.arange(16,device='cuda')).flatten(),torch.arange(position//16*16,position,device='cuda')])
            c.mapping[pages]=torch.arange(len(pages),device='cuda',dtype=torch.int32)
            self.selected[b].copy_(c.mapping[self.logical[b].long()]);packed.append(c.hidden[l].index_select(0,pos));positions.append(pos);page_lists.append(pages)
            c.metrics['restored_rows'].append(len(pos))
        return torch.cat(packed),torch.cat(positions),page_lists,[len(p) for p in positions]

    def audit_attention(self,l,q,out,position):
        assert self.B==1;ids=self.logical[0].long();pos=(ids[:,:,None]*16+torch.arange(16,device='cuda')).reshape(self.QH,-1)
        extra=torch.arange(position//16*16,position+1,device='cuda')[None].expand(self.QH,-1);pos=torch.cat([pos,extra],1).cpu()
        kh=torch.arange(self.QH)//(self.QH//self.KH)
        k=self.audit_truth[0][l,pos,0,kh[:,None]].cuda();v=self.audit_truth[0][l,pos,1,kh[:,None]].cuda()
        ref=F.scaled_dot_product_attention(q.transpose(0,1)[:,None],k[:,None],v[:,None]).reshape(-1).float()
        rel=((out.float().reshape(-1)-ref).norm()/ref.norm().clamp_min(1e-8)).item()
        assert rel<.025,{'model':self.key,'method':self.method,'layer':l,'attention_relative_l2':rel}
        self.audit_rows.append({'layer':l,'attention_relative_l2':rel,'historical_operands_from_independent_full_prefill':True})

    @torch.inference_mode()
    def decode(self,tokens,step):
        position=self.context+step;page=position//16;packed_method=self.method in ('ours','without_rp');alisa=self.method=='alisa'
        with self.phase('embedding_initial_prefetch'):
            if packed_method:self.prefetch(0)
            if alisa:self.fetch(0)
            if self.method=='solidattention':self.solid_fetch(0,step)
            x=self.model.model.embed_tokens(tokens)
        with self.phase('token_recompute'):
            if alisa:self.replay()
        for l,layer in enumerate(self.layers):
            a=layer.self_attn
            with self.phase('q_norm_rope'):
                h=layer.input_layernorm(x);q=rotate(a.q_proj(h).half(),self.positions[position:position+1].expand(self.B),self.cos,self.sin,self.QH).reshape(self.B,self.QH,128)
            if self.method=='dense_fullkv':
                with self.phase('kv_projection'):
                    k,v,_=self.kv(l,h);k=rotate(k,self.positions[position:position+1].expand(self.B),self.cos,self.sin,self.KH);v=v.reshape(self.B,self.KH,128)
                    self.dense_pool[l,0,:,position].copy_(k);self.dense_pool[l,1,:,position].copy_(v)
                with self.phase('attention'):
                    with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):out=F.scaled_dot_product_attention(q[:,:,None,:],self.dense_pool[l,0,:,:position+1].transpose(1,2),self.dense_pool[l,1,:,:position+1].transpose(1,2),enable_gqa=self.gqa).reshape(self.B,self.H)
                if self.audit:
                    refs=[]
                    for b in range(self.B):
                        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                            refs.append(F.scaled_dot_product_attention(q[b:b+1,:,None,:],self.dense_pool[l,0,b:b+1,:position+1].transpose(1,2),self.dense_pool[l,1,b:b+1,:position+1].transpose(1,2),enable_gqa=self.gqa).reshape(1,self.H))
                    ref=torch.cat(refs);rel=((out.float()-ref.float()).norm()/ref.float().norm().clamp_min(1e-8)).item()
                    assert rel<.002;self.audit_rows.append({'layer':l,'batched_dense_attention_relative_l2':rel})
            elif self.method=='solidattention':
                out=self.solid_layer(l,h,q,position,step)
            else:
                with self.phase('quest_select'):
                    ids=self.selector.select(q,l,page)
                    finish[(self.B*self.QH,)](ids,self.fast['forced'][l],self.fast['map'][l],self.selected,self.logical,self.QH,self.top,self.F,self.mapped,triton.next_power_of_2(self.top+self.F))
                if packed_method:
                    with self.phase('down_projection'):
                        if self.gqa:current=torch.cat([F.linear(h.half(),self.factors[k][l][0]) for k in ['k','v']],-1)
                        else:current=h.half()
                    with self.phase('prefetch_wait_pack'):
                        torch.cuda.current_stream().wait_event(self.gather_ready[l%2]);packed=self.packed[l%2];packed[:self.B].copy_(current)
                    with self.phase('kv_projection'):k,v=self.up(l,packed)
                    with self.phase('prefetch_submit'):
                        self.gather_free[l%2].record()
                        if l+1<self.L:self.prefetch(l+1)
                else:
                    with self.phase('kv_projection'):k,v,_=self.kv(l,h)
                    if alisa:
                        with self.phase('prefetch_wait_pack'):
                            torch.cuda.current_stream().wait_event(self.transfer_ready[l%2]);self.restored[:,self.fetch_rows[l]]=self.fetch_gpu[l%2,:,:len(self.fetch_rows[l])]
                            if len(self.deleted_rows[l]):self.restored[:,self.deleted_rows[l]]=self.replayed[l]
                            k=torch.cat([k,self.restored[:,:,0].reshape(-1,self.D)]);v=torch.cat([v,self.restored[:,:,1].reshape(-1,self.D)]);self.transfer_free[l%2].record()
                if self.method=='hcache':
                    with self.phase('prefetch_wait_pack'):hp,hpos,hpages,hlens=self.prepare_hcache(l,position,h)
                    with self.phase('standalone_restoration'):hk,hv=a.k_proj(hp.bfloat16()).half(),a.v_proj(hp.bfloat16()).half()
                    with self.phase('kv_rope_cache_write'):
                        hk=rotate(hk,hpos,self.cos,self.sin,self.KH);hv=hv.reshape(-1,self.KH,128);j=0
                        for b,c in enumerate(self.caches):
                            n=len(hpages[b])*16;c.pool[:len(hpages[b]),0].copy_(hk[j:j+n].reshape(-1,16,self.KH,128));c.pool[:len(hpages[b]),1].copy_(hv[j:j+n].reshape(-1,16,self.KH,128))
                            if hlens[b]>n:c.pool[c.last_slot,0,:position%16].copy_(hk[j+n:j+hlens[b]]);c.pool[c.last_slot,1,:position%16].copy_(hv[j+n:j+hlens[b]])
                            self.bases[b]=c.last_slot;j+=hlens[b]
                        base=self.bases-page
                        write[(1,self.B,triton.cdiv(self.D,512))](k,v,self.cos,self.sin,self.fast['pool'][l],self.fast['meta'][l],base,self.fast['tail'][l],self.fast['positions'][l],position,self.B,0,self.D,0,False,False,512)
                else:
                    with self.phase('kv_rope_cache_write'):
                        if self.mapped:self.bases.copy_(self.fast['bases'][l]+page);base=self.fast['bases'][l]
                        else:self.bases.fill_(page);base=torch.zeros_like(self.bases)
                        nr=self.F*16+1 if self.mapped else 1
                        write[(nr,self.B,triton.cdiv(self.D,512))](k,v,self.cos,self.sin,self.fast['pool'][l],self.fast['meta'][l],base,self.fast['tail'][l],self.fast['positions'][l],position,self.B,self.R if self.mapped else 0,self.D,self.caches[0].scratch if self.mapped else 0,self.mapped,alisa,512)
                with self.phase('prefetch_submit_after_write'):
                    if alisa and l+1<self.L:self.fetch(l+1)
                with self.phase('attention'):out=self.attention(q,self.fast['pool'][l],self.selected,self.bases,position%16+1)
                if self.method in ('ours','without_rp'):
                    for c in self.caches:c.metrics['restored_rows'].append(self.R)
                if self.audit:
                    ck,cv,_=self.kv(l,h);ck=rotate(ck,self.positions[position:position+1].expand(self.B),self.cos,self.sin,self.KH)
                    self.audit_truth[0][l,position,0].copy_(ck[0]);self.audit_truth[0][l,position,1].copy_(cv[0].reshape(self.KH,128));self.audit_attention(l,q,out,position)
            with self.phase('output_projection_mlp'):
                x=x+a.o_proj(out.bfloat16());x=x+layer.mlp(layer.post_attention_layernorm(x))
        with self.phase('lm_head'):self.last_logits=self.model.lm_head(self.model.model.norm(x)).float()
        return self.last_logits.argmax(-1)

    def allocate_solid(self):
        assert self.budget==1024
        self.cpu_history=[torch.empty(self.L,self.context,2,self.D,dtype=torch.float16) for _ in range(self.B)]
        static=torch.cat([torch.arange(256),torch.arange(self.context-256,self.context)])
        core=torch.arange(512,921)
        self.solid_positions=torch.stack([torch.cat([static,core,torch.arange(921+s*102,1023+s*102),torch.tensor([1600 if s<3 else 1601])]) for s in range(5)])
        assert self.solid_positions.shape==(5,1024) and all(len(torch.unique(p))==1024 for p in self.solid_positions)
        self.solid_host=[torch.empty(5,self.B,64,2,16,self.KH,128,dtype=torch.float16,pin_memory=True) for _ in range(self.L)]
        self.solid_corrections=[torch.empty(5,self.B,2,103,self.D,dtype=torch.float16,pin_memory=True) for _ in range(self.L)]
        self.solid_gpu=torch.empty(2,self.B,65,2,16,self.KH,128,device='cuda',dtype=torch.float16)
        self.solid_correct=torch.empty(2,self.B,2,103,self.D,device='cuda',dtype=torch.float16)
        self.solid_ptrs=torch.tensor([[self.solid_gpu[s,b].data_ptr() for b in range(self.B)] for s in range(2)],device='cuda',dtype=torch.int64)
        self.solid_ids=torch.arange(64,device='cuda',dtype=torch.int32)[None,None].expand(self.B,self.QH,-1).contiguous()
        self.solid_bases=torch.full((self.B,),64,device='cuda',dtype=torch.int64)
        self.attention=Attention(self.B,self.QH,self.KH,65);self.transfer_stream=torch.cuda.Stream()
        self.solid_ready=[torch.cuda.Event() for _ in range(2)];self.solid_free=[torch.cuda.Event() for _ in range(2)]
        self.solid_qready=[torch.cuda.Event() for _ in range(self.L)];self.solid_correct_ready=[torch.cuda.Event() for _ in range(2)]
        self.solid_gate=[torch.cuda.Event() for _ in range(self.L)]
        for e in self.solid_free:e.record()
        self.solid_library,self.solid_library_path=library()

    def pack_solid(self):
        for l in range(self.L):
            for state,pos in enumerate(self.solid_positions):
                for b in range(self.B):
                    z=self.cpu_history[b][l].index_select(0,pos)
                    self.solid_host[l][state,b].copy_(z.reshape(64,16,2,self.KH,128).permute(0,2,1,3,4))
                    self.solid_corrections[l][state,b].copy_(z[-103:].permute(1,0,2))

    def solid_fetch(self,l,step):
        slot=l%2;pred=(step+l-1)%5;self.solid_gate[l].record()
        host=self.solid_host[l][pred];width=host[0].numel()*2;pitch=self.solid_gpu[slot,0].numel()*2
        with torch.cuda.stream(self.transfer_stream):
            self.transfer_stream.wait_event(self.solid_free[slot]);self.transfer_stream.wait_event(self.solid_gate[l])
            status=self.solid_library.generic_copy_rows(host.data_ptr(),self.solid_gpu[slot].data_ptr(),width,self.B,pitch,width,self.transfer_stream.cuda_stream)
            if status:raise RuntimeError(f'CPU prediction DMA failed {status}')
            self.solid_ready[slot].record()

    def solid_layer(self,l,h,q,position,step):
        slot=l%2;state=(step+l)%5
        with self.phase('kv_projection'):
            k,v,_=self.kv(l,h);k=rotate(k,self.positions[position:position+1].expand(self.B),self.cos,self.sin,self.KH).reshape(self.B,self.D)
        with self.phase('prefetch_wait_pack'):
            self.solid_qready[l].record()
            with torch.cuda.stream(self.transfer_stream):
                self.transfer_stream.wait_event(self.solid_qready[l])
                self.solid_correct[slot].copy_(self.solid_corrections[l][state],non_blocking=True);self.solid_correct_ready[slot].record()
            torch.cuda.current_stream().wait_event(self.solid_ready[slot]);torch.cuda.current_stream().wait_event(self.solid_correct_ready[slot])
        with self.phase('kv_rope_cache_write'):
            solid_scatter[(104,self.B,triton.cdiv(self.D,512))](k,v,self.solid_correct[slot],self.solid_gpu[slot],self.B,self.D,1024,512)
        with self.phase('attention'):out=self.attention(q,self.solid_ptrs[slot],self.solid_ids,self.solid_bases,1)
        if self.audit:
            assert self.B==1 and torch.equal(self.solid_gpu[slot,0,:64],self.solid_host[l][state,0].cuda())
            pos=self.solid_positions[state];z=self.cpu_history[0][l].index_select(0,pos).cuda().reshape(1024,2,self.KH,128)
            kk=torch.cat([z[:,0],k.reshape(self.B,self.KH,128)],0).permute(1,0,2).repeat_interleave(self.QH//self.KH,0)
            vv=torch.cat([z[:,1],v.reshape(self.B,self.KH,128)],0).permute(1,0,2).repeat_interleave(self.QH//self.KH,0)
            ref=F.scaled_dot_product_attention(q[0,:,None,:],kk,vv).reshape(1,self.H)
            rel=((out.float()-ref.float()).norm()/ref.float().norm()).item();assert rel<.002
            self.audit_rows.append({'layer':l,'prefetch_correction_bit_exact':True,'attention_relative_l2':rel})
        with self.phase('prefetch_submit_after_write'):
            self.solid_free[slot].record()
            if l+1<self.L:self.solid_fetch(l+1,step)
        return out
