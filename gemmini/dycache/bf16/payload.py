"""BF16 inputs and independent FP32 oracle for the source operator replay.

No trained-model accuracy claim. Page/token counts follow the source workload;
physical byte counts include two-byte operands and four-byte outputs.
"""
import hashlib
import json
import math
from pathlib import Path
import numpy as np


def generate(path, w, seed=1, scatter=True, refill=False):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    base = 0x81000000
    blob = bytearray()
    regions = []
    def add(array, kind):
        blob.extend(bytes((-len(blob)) % 64))
        address = base + len(blob)
        raw = array if isinstance(array, bytes) else array.tobytes()
        blob.extend(raw)
        regions.append(dict(name=kind, base=address, bytes=len(raw)))
        return address
    entries = []
    row_maps = []
    input_hash = hashlib.sha256()
    max_activation = max(op['activation'] for op in w['ops'])
    for layer in range(w['layers']):
        for op in w['ops']:
            # Per-semantic-operator streams keep controls paired even if the
            # preceding operator has a different restoration/context shape.
            token = f"{seed}:{layer}:{op['name']}:{op.get('head',-1)}".encode()
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(token).digest()[:8],'little'))
            m,n,k = (op[x] for x in ('m','n','k'))
            a_float = rng.integers(-8,9,(m,k)).astype(np.float32)/16
            a = (a_float.view(np.uint32)>>16).astype('<u2')
            transpose = op['name']=='qk'
            b_float = rng.integers(-8,9,(n,k) if transpose else (k,n)).astype(np.float32)/16
            b = (b_float.view(np.uint32)>>16).astype('<u2')
            expected = (a_float.astype(np.float64) @ (b_float.T if transpose else b_float).astype(np.float64)).astype(np.float32)
            # Products are multiples of 1/256 and sums in these workloads are
            # exactly representable in FP32, so the independent oracle is exact.
            input_hash.update(token)
            input_hash.update(a.tobytes()); input_hash.update(b.tobytes())
            kind = 'kv' if op['name'] in ('qk','av') else 'weights'
            a_ptr = add(a,'work')
            b_ptr = add(b,kind)
            out_ptr = add(bytes(m*n*4),'work')
            expected_ptr = add(expected.astype('<f4'),'oracle')
            map_start = len(row_maps)
            rows = cols = dst = 0
            if scatter and (op['name']=='kv_proj' and m>1 or kind=='kv' and w['method']!='Full KV Compute'):
                src = a if op['name']=='kv_proj' else b
                rows,cols = src.shape
                dst = a_ptr if op['name']=='kv_proj' else b_ptr
                # A scaled BF16 page has two rows. Give each logical page a
                # reproducibly scattered physical slot in a context-sized pool.
                page_count = math.ceil(rows/2)
                frames = max(page_count, math.ceil(w['context']/2))
                permutation = rng.permutation(frames)[:page_count]
                physical = np.zeros((frames,2,cols),dtype=np.uint16)
                for r in range(rows):
                    physical[permutation[r//2],r%2] = src[r]
                pool = add(physical,'hidden' if op['name']=='kv_proj' else 'kv')
                for p in range(page_count):
                    row_maps.append(pool+int(permutation[p])*2*cols*2)
                # Force the RTL DMA gather to supply the contiguous operand.
                offset = dst-base
                blob[offset:offset+src.nbytes] = bytes(src.nbytes)
            # Optional explicit sensitivity scenario: one demotion per restored
            # token. The source scripts do NOT specify this policy or its trace.
            refill_src = refill_dst = refill_bytes = 0
            if refill and op['name']=='kv_proj' and w['restore']:
                refill_bytes = (w['restore']*w['hidden']+63)//64*64
                refill_src = add(bytes(rng.integers(0,256,refill_bytes,dtype=np.uint8)),'backup')
                refill_dst = add(bytes(refill_bytes),'staging')
            entries.append(dict(**op, layer=layer, a=a_ptr,b=b_ptr,c=out_ptr,
                expected=expected_ptr,transpose=int(transpose),map_start=map_start,
                rows=rows,cols=cols,dst=dst,refill_src=refill_src,refill_dst=refill_dst,
                refill_bytes=refill_bytes))
    header = '#define NOPS %d\n' % len(entries)
    header += '#define LAYERS %d\n#define RESTORE_TOKENS %d\n' % (w['layers'],w['restore'])
    header += 'static const uintptr_t page_sources[] = {'+','.join(hex(x)+'UL' for x in row_maps or [0])+'};\n'
    header += 'static const struct Op ops[NOPS] = {\n'
    keys = ['m','n','k','activation','transpose','layer','ordinal','map_start','rows','cols',
            'a','b','c','expected','dst','refill_src','refill_dst','refill_bytes']
    header += ',\n'.join('{'+','.join(str(e[k])+('UL' if k in keys[10:] else '') for k in keys)+'}' for e in entries)+'\n};\n'
    (path/'focus_workload.h').write_text(header)
    (path/'payload.bin').write_bytes(blob)
    assert base+len(blob)<0x8f000000, 'Payload overlaps control mailbox'
    result = dict(**w, seed=seed, scatter=scatter, refill_sensitivity=refill,
        refill_assumption='one demotion per restored token' if refill else 'no refills specified by source',
        payload_base=base,payload_file=str(path/'payload.bin'),regions=regions,
        payload_sha256=hashlib.sha256(blob).hexdigest(),operand_sha256=input_hash.hexdigest(),
        entries=entries,expected_checks=sum(e['m']*e['n']+e['refill_bytes'] for e in entries),
        operand_kind='generated dense BF16 operands, exactly representable FP32 sums checked with NumPy float64',
        dependency_scope='operator replay; inter-operator tensors are independent, matching shape-only source timing')
    (path/'workload.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
