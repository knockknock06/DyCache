"""Executable BF16 data, real scatter gathers and dependent host transfers."""
import hashlib,json,math
from pathlib import Path
import numpy as np

def generate(path,w,seed=1):
    path=Path(path);path.mkdir(parents=True,exist_ok=False);base=0x81000000
    blob=bytearray();regions=[];maps=[];entries=[];host=[];operand_hash=hashlib.sha256();fp32_only=0
    def add(data,kind):
        blob.extend(bytes((-len(blob))%64));address=base+len(blob)
        raw=data if isinstance(data,bytes) else data.tobytes();blob.extend(raw)
        regions.append(dict(name=kind,base=address,bytes=len(raw)));return address
    for layer in range(w['layers']):
        tensors=[];kv=[];kv_offset=0
        for op in w['ops']:
            token=f"{seed}:{layer}:{op['name']}:{op['head']}:{op['request']}".encode()
            rng=np.random.default_rng(int.from_bytes(hashlib.sha256(token).digest()[:8],'little'))
            wrng=np.random.default_rng(int.from_bytes(hashlib.sha256(token+b':weights').digest()[:8],'little'))
            m,n,k=[op[x] for x in ['m','n','k']];trans=op['name']=='qk'
            af=rng.integers(-8,9,(m,k)).astype(np.float32)/16
            bf=wrng.integers(-8,9,(n,k) if trans else (k,n)).astype(np.float32)/16
            a=(af.view(np.uint32)>>16).astype('<u2');b=(bf.view(np.uint32)>>16).astype('<u2')
            oracle=(af.astype(np.float64)@(bf.T if trans else bf).astype(np.float64)).astype('<f4')
            fp32_only+=int(np.count_nonzero(oracle.view(np.uint32)&65535))
            operand_hash.update(token);operand_hash.update(a.tobytes());operand_hash.update(b.tobytes())
            offset=-1
            if op['name'] in ['qk','av']:offset=kv_offset;kv.append(b.tobytes());kv_offset+=b.nbytes
            tensors.append((op,a,b,oracle,rng,offset))
        kv_data=b''.join(kv);kv_base=add(kv_data,'kv');hbytes=w['host_bytes']
        assert 0<=hbytes<=len(kv_data) and hbytes%64==0
        host_source=miss_source=0
        if hbytes:
            prefix=kv_data[:hbytes]
            early=bytearray(prefix)
            if w['host_mode']==2:
                # The speculative prefix is wrong; the on-demand miss transfer
                # must replace it before attention can use its BF16 values.
                early[:w['miss_bytes']]=bytes(w['miss_bytes'])
                miss_source=add(kv_data[:w['miss_bytes']],'backup')
            host_source=add(bytes(early),'backup')
            start=kv_base-base;blob[start:start+hbytes]=bytes(hbytes)
        host.append(dict(mode=w['host_mode'],source=host_source,dest=kv_base,bytes=hbytes,
            miss_source=miss_source,miss_bytes=w['miss_bytes']))
        for op,a,b,oracle,rng,offset in tensors:
            m,n,k=[op[x] for x in ['m','n','k']];a_ptr=add(a,'work')
            b_ptr=kv_base+offset if offset>=0 else add(b,'weights')
            c_ptr=add(bytes(m*n*4),'work');expected=add(oracle,'oracle')
            rows=cols=row_offset=dest=0;map_start=len(maps)
            src=None;kind=''
            if op['name'] in ['kv_proj','alisa_restore']:
                row_offset=w['batch'] if op['name']=='kv_proj' else 0
                if a.shape[0]>row_offset:src=a[row_offset:];dest=a_ptr+row_offset*k*2;kind='hidden'
            elif offset>=0 and w['method']!='Full KV Compute':
                hosted=max(0,min(b.nbytes,hbytes-offset))
                assert hosted%(b.shape[1]*2)==0
                row_offset=hosted//(b.shape[1]*2)
                if b.shape[0]>row_offset:src=b[row_offset:];dest=b_ptr+hosted;kind='kv'
            if src is not None:
                rows,cols=src.shape;pages=math.ceil(rows/2);frames=max(pages,math.ceil(w['context']/2))
                permutation=rng.permutation(frames)[:pages]
                physical=np.zeros((frames,2,cols),dtype='<u2')
                for r in range(rows):physical[permutation[r//2],r%2]=src[r]
                pool=add(physical,kind)
                maps.extend(pool+int(frame)*2*cols*2 for frame in permutation)
                start=dest-base;blob[start:start+src.nbytes]=bytes(src.nbytes)
            entries.append(dict(**op,layer=layer,a=a_ptr,b=b_ptr,c=c_ptr,expected=expected,
                transpose=int(op['name']=='qk'),rows=rows,cols=cols,dst=dest,map_start=map_start))
    assert base+len(blob)<0x8e000000,'Payload overlaps hardware control aperture'
    header=f'#define NOPS {len(entries)}\n#define LAYERS {w["layers"]}\n'
    header+='static const uintptr_t page_sources[] = {'+','.join(hex(p)+'UL' for p in maps or [0])+'};\n'
    keys=['m','n','k','transpose','layer','ordinal','map_start','rows','cols','a','b','c','expected','dst']
    header+='static const struct Op ops[NOPS] = {\n'+',\n'.join('{'+','.join(str(e[k])+('UL' if k in keys[9:] else '') for k in keys)+'}' for e in entries)+'\n};\n'
    keys=['mode','source','dest','bytes','miss_source','miss_bytes']
    header+='static const struct Host hosts[LAYERS] = {\n'+',\n'.join('{'+','.join(str(h[k])+'UL' for k in keys)+'}' for h in host)+'\n};\n'
    (path/'all_workload.h').write_text(header);(path/'payload.bin').write_bytes(blob)
    result=dict(**w,payload_base=base,payload_file=str(path/'payload.bin'),payload_sha256=hashlib.sha256(blob).hexdigest(),
        operand_sha256=operand_hash.hexdigest(),regions=regions,entries=entries,hosts=host,seed=seed,
        expected_checks=sum(e['m']*e['n'] for e in entries),fp32_only_outputs=fp32_only,
        dependency_scope='source shape-only operator replay; host bytes are real BF16 attention inputs; host readiness is enforced',
        host_placement='synthetic contiguous prefix of selected KV; reference provides byte counts, not host page identities')
    (path/'workload.json').write_text(json.dumps(result,indent=2)+'\n');return result
