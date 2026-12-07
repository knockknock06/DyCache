"""Read-only NVML exclusivity checks without spawning children during timing."""
import ctypes
import json
import os
from pathlib import Path
import signal
import threading
import time


class ProcessInfo(ctypes.Structure):
    # nvmlProcessInfo_v2_t: the ABI of GetComputeRunningProcesses_v2.
    _fields_=[('pid',ctypes.c_uint),('usedGpuMemory',ctypes.c_ulonglong),
              ('gpuInstanceId',ctypes.c_uint),('computeInstanceId',ctypes.c_uint)]


class Monitor:
    def __init__(self,uuid=None):
        self.lib=ctypes.CDLL('libnvidia-ml.so.1');self.handle=ctypes.c_void_p()
        self.lib.nvmlInit_v2.restype=ctypes.c_int
        self.lib.nvmlDeviceGetHandleByUUID.argtypes=[ctypes.c_char_p,ctypes.POINTER(ctypes.c_void_p)]
        self.lib.nvmlDeviceGetHandleByUUID.restype=ctypes.c_int
        self.lib.nvmlDeviceGetComputeRunningProcesses_v2.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint),ctypes.POINTER(ProcessInfo)]
        self.lib.nvmlDeviceGetComputeRunningProcesses_v2.restype=ctypes.c_int
        assert self.lib.nvmlInit_v2()==0
        assert self.lib.nvmlDeviceGetHandleByUUID((uuid or os.environ['CUDA_VISIBLE_DEVICES']).encode(),ctypes.byref(self.handle))==0

    def pids(self):
        capacity=128
        while True:
            count=ctypes.c_uint(capacity);rows=(ProcessInfo*capacity)()
            status=self.lib.nvmlDeviceGetComputeRunningProcesses_v2(self.handle,ctypes.byref(count),rows)
            if status==7:capacity=max(capacity*2,count.value);continue
            if status:raise RuntimeError(f'NVML process query failed: {status}')
            return [rows[i].pid for i in range(count.value)]


def watch_gpu(out):
    monitor=Monitor()
    def watch():
        while True:
            time.sleep(2)
            try:
                foreign=[p for p in monitor.pids() if p!=os.getpid()]
                if foreign:raise RuntimeError(f'Other processes appeared on selected GPU: {foreign}')
            except BaseException as exc:
                (Path(out)/'gpu_watchdog_stop.json').write_text(json.dumps({'reason':str(exc),'own_pid':os.getpid(),'monitor':'direct NVML v2'}))
                os.kill(os.getpid(),signal.SIGTERM);return
    threading.Thread(target=watch,daemon=True).start()
