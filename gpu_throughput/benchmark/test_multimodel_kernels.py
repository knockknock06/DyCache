"""Independent multi-sequence numerical checks, not performance measurements."""
import argparse
import importlib.metadata
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
import triton
from multimodel_kernels import Attention, rotate, gather, write, finish, solid_scatter
from multimodel_quest import Quest, library
from multimodel_engine import Engine
from gpu_monitor import watch_gpu
from athena_runtime import check_exclusive, choose_local_cpu
from run_multimodel_baselines import measurement_lock

B = 3
OPT = {'device': 'cuda', 'dtype': torch.float16}


def pointers(xs):
    return torch.tensor([x.data_ptr() for x in xs], device='cuda', dtype=torch.int64)


def attention_check(qh, kh):
    pool = [torch.randn(128, 2, 16, kh, 128, **OPT)*.2+b*.03 for b in range(B)]
    q = torch.randn(B, qh, 128, **OPT)*.3
    bases = torch.tensor([127, 126, 125], device='cuda', dtype=torch.int64)
    ids = torch.stack([torch.stack([torch.randperm(120, device='cuda')[:63] for _ in range(qh)]) for _ in range(B)]).int()
    out = Attention(B, qh, kh, 128)(q, pointers(pool), ids, bases, 7)
    refs = []
    for b in range(B):
        kk, vv = [], []
        for h in range(qh):
            g=h//(qh//kh);p=ids[b,h].long();base=int(bases[b])
            kk.append(torch.cat([pool[b][p,0,:,g].reshape(-1,128),pool[b][base,0,:7,g]],0))
            vv.append(torch.cat([pool[b][p,1,:,g].reshape(-1,128),pool[b][base,1,:7,g]],0))
        refs.append(F.scaled_dot_product_attention(q[b,:,None],torch.stack(kk),torch.stack(vv)).reshape(1,-1))
    ref=torch.cat(refs).float();rel=((out.float()-ref).norm()/ref.norm()).item()
    assert rel<.002,(qh,kh,rel)
    return {'query_heads':qh,'kv_heads':kh,'batch':B,'relative_l2':rel}


def gather_check(dim, rows):
    cold=[torch.randn(2048,dim,**OPT)+b for b in range(B)]
    indices=torch.stack([torch.randperm(2048,device='cuda')[:rows] for _ in range(B)])
    packed=torch.empty(B*(rows+1),dim,**OPT);packed[:B].fill_(7)
    gather[(rows,B,triton.cdiv(dim,512))](pointers(cold),indices,packed,B,rows,dim,512)
    expected=torch.stack([cold[b][indices[b]] for b in range(B)])
    assert torch.equal(packed[B:].reshape(B,rows,dim),expected) and (packed[:B]==7).all()
    return {'state_dim':dim,'rows_per_sequence':rows,'batch':B,'bit_exact':True}


def write_check(kh, rows, already_rotated=False):
    D=kh*128;Fpages=math.ceil(rows/16);nt=Fpages*16-rows;position=15367;scratch=16
    pool=[torch.zeros(180,2,16,kh,128,**OPT) for _ in range(B)]
    meta=[torch.randn(61,2,16,kh,128,**OPT)*.2 for _ in range(B)]
    expected_meta=[x.clone() for x in meta]
    tail=[torch.randn(2,nt,kh,128,**OPT)*.2 for _ in range(B)]
    slot=torch.tensor([128,132,136],device='cuda',dtype=torch.int64)
    bases=slot-position//16;positions=torch.stack([torch.arange(rows,device='cuda')+200+b*1024 for b in range(B)])
    angles=torch.arange(15400,device='cuda')[:,None]/(10000**(torch.arange(64,device='cuda')/64))[None]
    cos=torch.cat([angles.cos(),angles.cos()],1).half();sin=torch.cat([angles.sin(),angles.sin()],1).half()
    k=torch.randn(B*(rows+1),D,**OPT)*.2;v=torch.randn_like(k)*.2
    write[(Fpages*16+1,B,triton.cdiv(D,512))](k,v,cos,sin,pointers(pool),pointers(meta),bases,pointers(tail),positions,
                                         position,B,rows,D,scratch,rows>0,already_rotated,512)
    # Compare RoPE to FP32 arithmetic; fused FP16 GPU arithmetic need not
    # reproduce PyTorch's separately rounded half-precision products bitwise.
    current=rotate(k[:B].float(),torch.full((B,),position,device='cuda',dtype=torch.long),cos.float(),sin.float(),kh)
    errors=[]
    for b in range(B):
        s=int(slot[b]);off=position%16
        actual=pool[b][s,0,off]
        errors.append(((actual.float()-current[b]).norm()/current[b].norm()).item())
        torch.testing.assert_close(actual.float(),current[b],rtol=.001,atol=.001)
        assert errors[-1]<.001 and torch.equal(pool[b][s,1,off],v[b].reshape(kh,128))
        group,page=position//16//16,position//16%16
        expected_meta[b][group,0,page]=torch.maximum(expected_meta[b][group,0,page],actual)
        expected_meta[b][group,1,page]=torch.minimum(expected_meta[b][group,1,page],actual)
        assert torch.equal(meta[b],expected_meta[b])
        if rows:
            rest=k[B+b*rows:B+(b+1)*rows]
            rk=rest.reshape(rows,kh,128) if already_rotated else rotate(rest.float(),positions[b],cos.float(),sin.float(),kh)
            rv=v[B+b*rows:B+(b+1)*rows].reshape(rows,kh,128)
            targetk=torch.cat([rk,tail[b][0]],0);targetv=torch.cat([rv,tail[b][1]],0)
            stored=pool[b][scratch:scratch+Fpages,0].reshape(-1,kh,128)
            if already_rotated:assert torch.equal(stored,targetk)
            else:
                errors.append(((stored[:rows].float()-rk).norm()/rk.norm()).item());assert errors[-1]<.001
                torch.testing.assert_close(stored[:rows].float(),rk,rtol=.001,atol=.001)
            assert torch.equal(stored[rows:],tail[b][0])
            assert torch.equal(pool[b][scratch:scratch+Fpages,1].reshape(-1,kh,128),targetv)
    return {'kv_heads':kh,'rows_per_sequence':rows,'batch':B,'restoration_already_rotated':already_rotated,
            'values_tails_metadata_and_rotated_restoration_bit_exact':True,'max_rope_relative_l2_vs_fp32':max(errors)}


def quest_check(qh,kh):
    pages=967;active=964;forced_count=2 if kh<qh else 4;k=63-forced_count
    lo=[torch.randn(math.ceil(pages/16),2,16,kh,128,**OPT)*.2+b*.03 for b in range(B)]
    # Ordered page bounds; separate buffers exercise the pointer indirection.
    for x in lo:
        a,b=x[:,0].clone(),x[:,1].clone();x[:,0]=torch.maximum(a,b);x[:,1]=torch.minimum(a,b)
    mask=torch.stack([torch.arange(pages,device='cuda')%10==b for b in range(B)])
    ptrs=pointers(lo)[None];selector=Quest(ptrs,mask,qh,kh,k);q=torch.randn(B,qh,128,**OPT)*.2
    ids=selector.select(q,0,active);scores=selector.scores[:B*qh*active].view(B,qh,active)
    p=torch.arange(active,device='cuda');head=torch.arange(qh,device='cuda')//(qh//kh)
    mx=torch.stack([x[p//16,0,p%16] for x in lo])[:, :, head].permute(0,2,1,3).float()
    mn=torch.stack([x[p//16,1,p%16] for x in lo])[:, :, head].permute(0,2,1,3).float()
    reference=torch.maximum(q.float()[:,:,None]*mx,q.float()[:,:,None]*mn).sum(-1).half()
    reference.masked_fill_(~mask[:,:active,None].transpose(1,2),-float('inf'))
    assert torch.equal(torch.isinf(scores),torch.isinf(reference))
    finite=torch.isfinite(scores);error=(scores[finite].float()-reference[finite].float()).abs().max().item()
    assert error<.008,(qh,kh,error)
    picked=scores.gather(-1,ids.long());assert torch.equal(picked.sort(-1,descending=True).values,scores.topk(k,-1).values)
    assert all(len(torch.unique(row))==k for row in ids.reshape(-1,k))
    maps=torch.stack([torch.randperm(pages,device='cuda').int() for _ in range(B)])
    map_ptrs=torch.tensor([row.data_ptr() for row in maps],device='cuda',dtype=torch.int64)
    forced=torch.stack([torch.arange(forced_count,device='cuda',dtype=torch.int32)+123+b*10 for b in range(B)])
    physical=torch.empty(B,qh,k+forced_count,device='cuda',dtype=torch.int32);logical=torch.empty_like(physical)
    finish[(B*qh,)](ids,forced,map_ptrs,physical,logical,qh,k,forced_count,True,triton.next_power_of_2(k+forced_count))
    expected=torch.cat([ids,forced[:,None].expand(-1,qh,-1)],-1)
    assert torch.equal(logical,expected) and torch.equal(physical,torch.stack([maps[b][expected[b].long()] for b in range(B)]))
    return {'query_heads':qh,'kv_heads':kh,'batch':B,'metadata_pages':pages,'active_pages':active,'topk':k,
            'max_fp16_score_absolute_error':error,'topk_and_physical_mapping_exact':True}


def solid_check(kh):
    lib,path=library();D=kh*128;N=1024
    host=torch.empty(B,64,2,16,kh,128,dtype=torch.float16,pin_memory=True);host.normal_(0,.2)
    correction=torch.empty(B,2,103,D,dtype=torch.float16,pin_memory=True);correction.normal_(0,.2)
    pool=torch.zeros(B,65,2,16,kh,128,**OPT);gpu_correction=torch.empty(B,2,103,D,**OPT)
    stream=torch.cuda.current_stream();width=host[0].numel()*2;pitch=pool[0].numel()*2
    assert lib.generic_copy_rows(host.data_ptr(),pool.data_ptr(),width,B,pitch,width,stream.cuda_stream)==0
    gpu_correction.copy_(correction,non_blocking=True);k=torch.randn(B,D,**OPT);v=torch.randn_like(k)
    solid_scatter[(104,B,triton.cdiv(D,512))](k,v,gpu_correction,pool,B,D,N,512)
    expected=host.reshape(B,64,2,16,D).permute(0,1,3,2,4).reshape(B,N,2,D)
    expected[:,-103:,0]=correction[:,0];expected[:,-103:,1]=correction[:,1]
    expected=expected.reshape(B,64,16,2,kh,128).permute(0,1,3,2,4,5)
    assert torch.equal(pool[:,:64].cpu(),expected)
    assert torch.equal(pool[:,64,0,0].reshape(B,D),k) and torch.equal(pool[:,64,1,0].reshape(B,D),v)
    return {'kv_heads':kh,'batch':B,'cuda_2d_dma_and_correction_bit_exact':True,'native_library_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def hcache_pack_check():
    position=200;dim=64
    logical=torch.tensor([[[0,1,2]]*4,[[0,1,2],[2,3,4],[1,4,5],[3,5,0]],
                          [[0,2,4],[1,3,5],[6,7,8],[8,9,10]]],device='cuda',dtype=torch.int32)
    caches=[SimpleNamespace(hidden=torch.randn(1,208,dim,**OPT),mapping=torch.empty(13,device='cuda',dtype=torch.int32),
                            metrics={'restored_rows':[]}) for _ in range(B)]
    original=[c.hidden.clone() for c in caches];h=torch.randn(B,dim,**OPT)
    e=SimpleNamespace(B=B,caches=caches,logical=logical,selected=torch.empty_like(logical))
    packed,positions,pages,lengths=Engine.prepare_hcache(e,0,position,h)
    expected=[];expected_positions=[]
    for b in range(B):
        union=sorted(set(logical[b].cpu().flatten().tolist()))
        pos=[p*16+i for p in union for i in range(16)]+list(range(192,position))
        expected_positions.extend(pos);expected.append(original[b][0,pos])
        physical=torch.tensor([[union.index(p) for p in row] for row in logical[b].cpu().tolist()],device='cuda',dtype=torch.int32)
        assert torch.equal(e.selected[b],physical) and torch.equal(caches[b].hidden[0,position],h[b])
        assert lengths[b]==len(pos)==caches[b].metrics['restored_rows'][0]
    assert len(set(lengths))==B and torch.equal(packed,torch.cat(expected))
    assert positions.cpu().tolist()==expected_positions
    return {'batch':B,'different_union_lengths':lengths,'packed_hidden_and_mappings_bit_exact':True}


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert not a.out.exists();check_exclusive();watch_gpu(a.out.parent);affinity=choose_local_cpu();torch.set_num_threads(1);torch.manual_seed(20261010)
    report={'passed':True,'batch':B,'gpu_name':torch.cuda.get_device_name(0),'gpu_uuid':os.environ['CUDA_VISIBLE_DEVICES'],
            'cpu_affinity':affinity,'torch':torch.__version__,'cuda':torch.version.cuda,'triton':triton.__version__,'transformers':importlib.metadata.version('transformers'),'scope':'Synthetic numerical test vectors only; no throughput or model-quality claims.',
            'attention':[],'gather':[],'write':[],'quest':[],'solid_cpu_transport':[]}
    with measurement_lock(True):
        for qh,kh in [(32,32),(40,40),(32,8),(40,8)]:
            report['attention'].append(attention_check(qh,kh));report['quest'].append(quest_check(qh,kh))
            print('ATTENTION_AND_QUEST_PASS',qh,kh,flush=True)
        for dim,r in [(4096,60),(5120,60),(1024,30),(4096,922),(1024,922)]:report['gather'].append(gather_check(dim,r))
        for kh,r,rot in [(32,60,False),(40,60,False),(8,30,False),(32,60,True),(8,30,True),(32,922,False),(8,922,False),(40,0,False)]:
            report['write'].append(write_check(kh,r,rot));print('WRITE_PASS',kh,r,rot,flush=True)
        for kh in [32,40,8]:report['solid_cpu_transport'].append(solid_check(kh))
        report['hcache_pack']=hcache_pack_check()
    torch.cuda.synchronize();check_exclusive()
    root=Path(__file__).resolve().parent
    report['source_hashes']={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
                              ['test_multimodel_kernels.py','multimodel_kernels.py','multimodel_quest.py','multimodel_quest.cu','multimodel_engine.py']}
    a.out.write_text(json.dumps(report,indent=2)+'\n');print('ALL_BATCHED_KERNEL_CHECKS_PASS',flush=True)


if __name__=='__main__':main()
