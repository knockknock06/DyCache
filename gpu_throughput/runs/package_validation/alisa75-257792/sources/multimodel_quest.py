"""Batched Quest CUDA wrapper with configurable query/KV heads."""
import ctypes
import fcntl
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import torch

from multimodel_registry import ASSETS, PACKAGE, ROOT


def native_path():
    src = ROOT/'multimodel_quest.cu'
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    filename = f'quest_{digest}.so'
    archived = ASSETS/'native'/filename
    if os.environ.get('DYCACHE_REBUILD_NATIVE') != '1' and archived.is_file():
        return archived

    build = PACKAGE/'build'/'multimodel_quest'
    build.mkdir(parents=True, exist_ok=True)
    target = build/filename
    with (build/'.compile.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_file():
            return target
        nvcc = os.environ.get('DYCACHE_NVCC') or shutil.which('nvcc') or '/usr/local/cuda/bin/nvcc'
        includes = [PACKAGE/'vendor'/name/'include'
                    for name in ('raft', 'flashinfer', 'rmm', 'fmt', 'spdlog')]
        temp = tempfile.NamedTemporaryFile(dir=build, suffix='.so', delete=False)
        temp.close()
        temp_path = Path(temp.name)
        try:
            cmd = [nvcc, str(src), '-o', str(temp_path), '-shared', '-Xcompiler', '-fPIC',
                   '-O3', '-std=c++17', '-arch=sm_89', '--expt-extended-lambda',
                   '--expt-relaxed-constexpr', '-DSPDLOG_FMT_EXTERNAL', '-DFMT_HEADER_ONLY',
                   '-DLIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE']
            cmd.extend(f'-I{directory}' for directory in includes)
            (build/'command.txt').write_text(' '.join(cmd)+'\n')
            subprocess.run(cmd, check=True)
            temp_path.replace(target)
        finally:
            temp_path.unlink(missing_ok=True)
    return target


@lru_cache(maxsize=1)
def library():
    target = native_path()
    lib=ctypes.CDLL(str(target));ptr=ctypes.c_void_p;i=ctypes.c_int
    lib.generic_quest_workspace.argtypes=[i,i];lib.generic_quest_workspace.restype=ctypes.c_size_t
    lib.generic_quest_select.argtypes=[ptr]*7+[i]*6+[ptr];lib.generic_quest_select.restype=i
    lib.generic_copy_rows.argtypes=[ctypes.c_uint64]*3+[i]+[ctypes.c_uint64]*2+[ptr];lib.generic_copy_rows.restype=i
    return lib,target

class Quest:
    def __init__(self,metadata,masks,query_heads,kv_heads,k):
        self.lib,self.path=library();self.metadata=metadata.contiguous();self.masks=masks.contiguous()
        self.B,self.pages=masks.shape;self.QH,self.KH,self.k=query_heads,kv_heads,k
        self.scores=torch.empty(self.B*query_heads*self.pages,device='cuda',dtype=torch.float16)
        self.values=torch.empty(self.B,query_heads,k,device='cuda',dtype=torch.float16)
        self.indices=torch.empty(self.B,query_heads,k,device='cuda',dtype=torch.int32)
        self.workspace=torch.empty(self.lib.generic_quest_workspace(self.B*query_heads,self.pages),device='cuda',dtype=torch.uint8)
        self.ptrs=[x.data_ptr() for x in self.metadata];self.buffers=[x.data_ptr() for x in [self.scores,self.values,self.indices,self.workspace]]
    def select(self,q,l,pages):
        assert tuple(q.shape)==(self.B,self.QH,128) and q.is_contiguous() and q.dtype==torch.float16
        status=self.lib.generic_quest_select(q.data_ptr(),self.ptrs[l],self.masks.data_ptr(),*self.buffers,self.B,pages,self.pages,self.k,self.QH,self.KH,torch.cuda.current_stream().cuda_stream)
        if status:raise RuntimeError(f'Quest launch: {status}')
        return self.indices
