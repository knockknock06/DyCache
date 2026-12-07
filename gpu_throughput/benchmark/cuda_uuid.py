"""Print the UUID of the single device visible to the CUDA driver."""
import ctypes
import uuid

cuda = ctypes.CDLL('libcuda.so.1')
count = ctypes.c_int()
device = ctypes.c_int()
raw = (ctypes.c_ubyte*16)()
if cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(count)) or count.value != 1:
    raise SystemExit('Select exactly one allocated NVIDIA GPU before running the benchmark.')
if cuda.cuDeviceGet(ctypes.byref(device),0) or cuda.cuDeviceGetUuid(ctypes.byref(raw),device.value):
    raise SystemExit('Could not resolve the allocated GPU UUID.')
print('GPU-'+str(uuid.UUID(bytes=bytes(raw))))
