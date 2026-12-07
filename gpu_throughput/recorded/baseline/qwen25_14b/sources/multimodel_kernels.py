"""Model-shaped paged attention, async restoration gather and fused KV writes."""
import torch
import triton
import triton.language as tl

def rotate(x,positions,cos,sin,heads):
    x=x.reshape(-1,heads,128)
    a,b=x.chunk(2,-1)
    return x*cos[positions,None]+torch.cat([-b,a],-1)*sin[positions,None]

def metadata_from_k(k,metadata):
    kp=k.reshape(-1,16,k.shape[-2],128);p=torch.arange(len(kp),device=k.device)
    metadata[p//16,0,p%16]=kp.amax(1);metadata[p//16,1,p%16]=kp.amin(1)

@triton.jit
def gather(Ptrs,Indices,Packed,B:tl.constexpr,R:tl.constexpr,D:tl.constexpr,BLOCK:tl.constexpr):
    row,b,block=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    d=block*BLOCK+tl.arange(0,BLOCK)
    src=tl.load(Ptrs+b).to(tl.pointer_type(tl.float16));ix=tl.load(Indices+b*R+row)
    z=tl.load(src+ix*D+d,d<D,other=0)
    tl.store(Packed+(B+b*R+row)*D+d,z,d<D)

@triton.jit(do_not_specialize=['position'])
def write(K,V,Cos,Sin,Pools,Metas,Bases,Tails,Positions,position,
          B:tl.constexpr,R:tl.constexpr,D:tl.constexpr,SCRATCH:tl.constexpr,
          RESTORE:tl.constexpr,ROTATED:tl.constexpr,BLOCK:tl.constexpr):
    row,b,block=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    d=block*BLOCK+tl.arange(0,BLOCK);valid=d<D;projected=row<R+1
    pool=tl.load(Pools+b).to(tl.pointer_type(tl.float16))
    ix=tl.where(row==0,b,B+b*R+row-1)
    pos=position
    if RESTORE:
        pos=tl.where(row==0,position,tl.load(Positions+b*R+row-1,(row>0)&projected,other=0))
    k=tl.load(K+ix*D+d,valid&projected,other=0).to(tl.float32)
    v=tl.load(V+ix*D+d,valid&projected,other=0)
    hd=d%128;other=d-hd+(hd+64)%128
    z=tl.load(K+ix*D+other,valid&projected,other=0).to(tl.float32)*tl.where(hd<64,-1.,1.)
    c=tl.load(Cos+pos*128+hd).to(tl.float32);s=tl.load(Sin+pos*128+hd).to(tl.float32)
    rotated=((k*c).to(tl.float16).to(tl.float32)+(z*s).to(tl.float16).to(tl.float32)).to(tl.float16).to(tl.float32)
    if ROTATED:k=tl.where(row==0,rotated,k)
    else:k=rotated
    if R>0:
        nt=tl.cdiv(R,16)*16-R;j=row-(R+1)
        tail=tl.load(Tails+b).to(tl.pointer_type(tl.float16))
        tk=tl.load(tail+j*D+d,valid&~projected,other=0).to(tl.float32)
        tv=tl.load(tail+(nt+j)*D+d,valid&~projected,other=0)
        k=tl.where(projected,k,tk);v=tl.where(projected,v,tv)
    page=position//16;current_off=position%16
    slot=tl.where(row==0,tl.load(Bases+b)+page,SCRATCH+(row-1)//16).to(tl.int64)
    off=tl.where(row==0,current_off,(row-1)%16)
    if row==0:
        meta=tl.load(Metas+b).to(tl.pointer_type(tl.float16));a=((page//16)*32+page%16)*D+d
        oldmax=tl.load(meta+a,valid&(current_off!=0),other=0).to(tl.float32)
        oldmin=tl.load(meta+a+16*D,valid&(current_off!=0),other=0).to(tl.float32)
        mx=tl.where(current_off==0,k,tl.maximum(oldmax,k));mn=tl.where(current_off==0,k,tl.minimum(oldmin,k))
        tl.store(meta+a,mx,valid);tl.store(meta+a+16*D,mn,valid)
    a=slot*(2*16*D)+off*D+d
    tl.store(pool+a,k,valid);tl.store(pool+a+16*D,v,valid)

@triton.jit
def finish(Selected,Forced,Maps,Output,Logical,QH:tl.constexpr,N:tl.constexpr,F:tl.constexpr,MAP:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);b=row//QH;x=tl.arange(0,BLOCK)
    sid=tl.load(Selected+row*N+x,x<N,other=0)
    fid=tl.load(Forced+b*F+x-N,(x>=N)&(x<N+F),other=0)
    logical=tl.where(x<N,sid,fid);tl.store(Logical+row*(N+F)+x,logical,x<N+F)
    if MAP:
        ptr=tl.load(Maps+b).to(tl.pointer_type(tl.int32))
        logical=tl.load(ptr+logical,x<N+F,other=0)
    tl.store(Output+row*(N+F)+x,logical,x<N+F)

@triton.jit(do_not_specialize=['last_length','NP'])
def attention(Q,Pools,Selected,Bases,Partial,Maxima,Sums,last_length,NP,
              QH:tl.constexpr,KH:tl.constexpr,SPLITS:tl.constexpr,BLOCK:tl.constexpr):
    b,h,split=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    t=split*BLOCK+tl.arange(0,BLOCK);d=tl.arange(0,128);D=KH*128
    ptr=tl.load(Pools+b).to(tl.pointer_type(tl.float16))
    page=tl.load(Selected+(b*QH+h)*NP+t//16,t<NP*16,other=0)
    page=tl.where(t<NP*16,page,tl.load(Bases+b));valid=t<NP*16+last_length
    a=page[:,None]*(2*16*D)+(t%16)[:,None]*D+(h//(QH//KH))*128+d[None,:]
    k=tl.load(ptr+a,valid[:,None],other=0).to(tl.float32)
    v=tl.load(ptr+a+16*D,valid[:,None],other=0).to(tl.float32)
    q=tl.load(Q+b*QH*128+h*128+d).to(tl.float32)
    scores=tl.where(valid,tl.sum(k*q[None,:],1)*0.08838834764831845,-float('inf'))
    mx=tl.max(scores,0);safe=tl.where(mx==-float('inf'),0.,mx)
    prob=tl.exp(scores-safe);acc=tl.sum(prob[:,None]*v,0);ix=(b*QH+h)*SPLITS+split
    tl.store(Partial+ix*128+d,acc);tl.store(Maxima+ix,mx);tl.store(Sums+ix,tl.sum(prob,0))

@triton.jit
def reduce(Partial,Maxima,Sums,Out,SPLITS:tl.constexpr,NS:tl.constexpr):
    row=tl.program_id(0);s,d=tl.arange(0,NS),tl.arange(0,128)
    mx=tl.load(Maxima+row*SPLITS+s,s<SPLITS,other=-float('inf'));scale=tl.exp(mx-tl.max(mx,0))
    denom=tl.sum(scale*tl.load(Sums+row*SPLITS+s,s<SPLITS,other=0),0)
    val=tl.load(Partial+(row*SPLITS+s[:,None])*128+d[None,:],s[:,None]<SPLITS,other=0)
    tl.store(Out+row*128+d,tl.sum(val*scale[:,None],0)/denom)

class Attention:
    def __init__(self,batch,query_heads,kv_heads,max_pages):
        self.B,self.QH,self.KH=batch,query_heads,kv_heads
        ns=triton.cdiv((max_pages+1)*16,256)
        self.partial=torch.empty(batch*query_heads*ns*128,device='cuda',dtype=torch.float32)
        self.maxima=torch.empty(batch*query_heads*ns,device='cuda',dtype=torch.float32)
        self.sums=torch.empty_like(self.maxima);self.out=torch.empty(batch,query_heads*128,device='cuda',dtype=torch.float16)
    def __call__(self,q,pools,selected,bases,last_length):
        n=selected.shape[-1];splits=triton.cdiv((n+1)*16,256)
        attention[(self.B,self.QH,splits)](q,pools,selected,bases,self.partial,self.maxima,self.sums,last_length,n,self.QH,self.KH,splits,256,num_warps=8)
        reduce[(self.B*self.QH,)](self.partial,self.maxima,self.sums,self.out,splits,triton.next_power_of_2(splits),num_warps=4)
        return self.out

@triton.jit
def solid_scatter(K,V,Correction,Pool,B:tl.constexpr,D:tl.constexpr,N:tl.constexpr,BLOCK:tl.constexpr):
    row,b,block=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    d=block*BLOCK+tl.arange(0,BLOCK);valid=d<D
    if row<103:
        k=tl.load(Correction+((b*2)*103+row)*D+d,valid,other=0)
        v=tl.load(Correction+((b*2+1)*103+row)*D+d,valid,other=0);token=N-103+row
    else:
        k=tl.load(K+b*D+d,valid,other=0);v=tl.load(V+b*D+d,valid,other=0);token=N
    page,off=token//16,token%16
    address=(b*(N//16+1)+page)*(2*16*D)+off*D+d
    tl.store(Pool+address,k,valid);tl.store(Pool+address+16*D,v,valid)
