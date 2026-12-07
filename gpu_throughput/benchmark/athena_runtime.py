"""GPU exclusivity and NUMA affinity from the original Athena runners."""
import os
import subprocess
import time
from pathlib import Path


def check_exclusive():
    device = os.environ['CUDA_VISIBLE_DEVICES']
    output = subprocess.check_output(['nvidia-smi', '-i', device,
        '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
    foreign = [int(s.strip()) for s in output.splitlines() if s.strip().isdigit() and int(s.strip()) != os.getpid()]
    if foreign:
        raise RuntimeError(f'Other processes appeared on {device}: {foreign}; stop our experiment.')


def choose_local_cpu():
    index=subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],
        '--query-gpu=index','--format=csv,noheader,nounits'],text=True).strip()
    topology=subprocess.check_output(['nvidia-smi','topo','-m'],text=True)
    row=next(line.split() for line in topology.splitlines() if line.startswith('GPU'+index+'\t'))
    affinity,numa=row[-3:-1]
    local=set()
    for part in affinity.split(','):
        endpoints=list(map(int,part.split('-')))
        local.update(range(endpoints[0],endpoints[-1]+1))
    candidates=sorted(local & set(os.sched_getaffinity(0)))
    assert candidates
    def snapshot():
        result={}
        for line in Path('/proc/stat').read_text().splitlines():
            key,*v=line.split()
            if key.startswith('cpu') and key[3:].isdigit():
                v=list(map(int,v));result[int(key[3:])]=(sum(v[:8]),v[3]+v[4])
        return result
    a=snapshot();time.sleep(.2);z=snapshot()
    busy={c:1-(z[c][1]-a[c][1])/max(1,z[c][0]-a[c][0]) for c in candidates}
    cpu=min(candidates,key=lambda c:(busy[c],-c))
    os.sched_setaffinity(0,{cpu})
    return {'cpu':cpu,'numa_node':int(numa),'sampled_busy_fraction':busy[cpu]}
