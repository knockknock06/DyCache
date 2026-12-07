"""Preserve operand values and addresses across gather and host controls."""
import hashlib,json,re,sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from all_payload import generate as original_generate

def generate(path,w,layout='scatter',cold_host_mode=0):
    work=dict(w)
    if cold_host_mode:work.update(host_bytes=0,host_mode=0,miss_bytes=0)
    m=original_generate(path,work)
    path=Path(path);blob=bytearray((path/'payload.bin').read_bytes());base=m['payload_base']
    old=(path/'all_workload.h').read_text()
    maps=[int(x,16) for x in re.findall(r'0x([0-9a-f]+)UL',old.split('page_sources[] = {')[1].split('};')[0])]
    def materialize(e):
        raw=bytearray()
        for row in range(e['rows']):
            start=maps[e['map_start']+row//2]-base+(row%2)*e['cols']*2
            raw.extend(blob[start:start+e['cols']*2])
        return raw
    originals={i:materialize(e) for i,e in enumerate(m['entries']) if e['rows']}
    for i,e in enumerate(m['entries']):
        if not e['rows']:continue
        raw=originals[i]
        if cold_host_mode and e['name']=='kv_proj':
            blob.extend(bytes((-len(blob))%64));source=base+len(blob);blob.extend(raw)
            assert len(raw)%64==0 and raw
            m['regions'].append(dict(name='backup',base=source,bytes=len(raw)))
            m['hosts'][e['layer']]=dict(mode=cold_host_mode,source=source,dest=e['dst'],bytes=len(raw),miss_source=0,miss_bytes=0)
            e['rows']=0
        elif layout=='contiguous':
            start=e['dst']-base;blob[start:start+len(raw)]=raw;e['rows']=0
        elif layout=='linear_pages':
            first=maps[e['map_start']]
            pool=next(r for r in m['regions'] if r['base']<=first<r['base']+r['bytes'])
            for row in range(e['rows']):
                start=pool['base']-base+row*e['cols']*2
                blob[start:start+e['cols']*2]=raw[row*e['cols']*2:(row+1)*e['cols']*2]
            for page in range((e['rows']+1)//2):maps[e['map_start']+page]=pool['base']+page*2*e['cols']*2
    header=f'#define NOPS {len(m["entries"])}\n#define LAYERS {m["layers"]}\n#define HOST_CONSUMER_ORDINAL {1 if cold_host_mode else 2}\n'
    header+='static const uintptr_t page_sources[] = {'+','.join(hex(p)+'UL' for p in maps or [0])+'};\n'
    keys=['m','n','k','transpose','layer','ordinal','map_start','rows','cols','a','b','c','expected','dst']
    header+='static const struct Op ops[NOPS] = {\n'+',\n'.join('{'+','.join(str(e[k])+('UL' if k in keys[9:] else '') for k in keys)+'}' for e in m['entries'])+'\n};\n'
    keys=['mode','source','dest','bytes','miss_source','miss_bytes']
    header+='static const struct Host hosts[LAYERS] = {\n'+',\n'.join('{'+','.join(str(h[k])+'UL' for k in keys)+'}' for h in m['hosts'])+'\n};\n'
    (path/'all_workload.h').write_text(header);(path/'payload.bin').write_bytes(blob)
    m.update(layout=layout,cold_host_mode=cold_host_mode,payload_sha256=hashlib.sha256(blob).hexdigest())
    (path/'workload.json').write_text(json.dumps(m,indent=2)+'\n')
    return m
