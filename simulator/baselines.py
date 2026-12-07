"""ALISA and SolidAttention numerical models used in the figures."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import math
import shutil
import tempfile

from arch.accelerator import Accelerator
from core.simulator_comp import SimulatorComp
from llm_gqa_model_configs import GQA_MODEL_CONFIGS
from llm_hkv_model_sweep_throughput import MHA_UNDER20_MODEL_SHAPES, kv_hidden

SIMULATOR = Path(__file__).resolve().parent
METHODS = ("ALISA", "SolidAttention")
MODELS = {m.name: m for m in MHA_UNDER20_MODEL_SHAPES}
MODELS.update({config.name: config.model_shape() for config in GQA_MODEL_CONFIGS})
NPU_HZ = 700e6
DY_CACHE_BW = 4.0
GB = 1e9


def milliseconds(byte_count, bandwidth):
    return 1000 * byte_count / (bandwidth * GB)


class Timing:
    def __init__(self, comp):
        self.comp = comp
        self.gemm = lru_cache(maxsize=None)(comp.run_gemm_dense)

    def attention(self, point, budget):
        head_dim = point.model.hidden_size // point.model.num_heads
        cycles = self.gemm(1, budget, head_dim) + self.gemm(1, head_dim, budget)
        return cycles * point.model.num_heads * point.batch * self.factor(point)

    @staticmethod
    def factor(point):
        return 1000 * point.model.num_layers / NPU_HZ

    def compute(self, point, budget):
        return point.base_compute_ms + self.attention(point, budget) - self.attention(point, point.budget)

    def kv_projection(self, point, rows):
        if rows == 0:
            return 0.0
        return self.gemm(rows, 2 * kv_hidden(point.model), point.model.hidden_size) * self.factor(point)

@dataclass(frozen=True)
class Estimate:
    budget: int
    phase: str
    device_gb: float
    backend_gb: float
    resident_tokens: int
    primary_read_tokens: float
    correction_read_tokens: float
    write_tokens: float
    recompute_tokens: float
    read_gb: float
    write_gb: float
    compute_ms: float
    recompute_ms: float
    blocking_io_ms: float

    @property
    def total_ms(self):
        if self.phase == "OOM":
            return None
        return self.compute_ms + self.recompute_ms + self.blocking_io_ms


def alisa(point, timing, bandwidth, *, budget, kv_bytes_per_element, backend_capacity_gb):
    # Algorithm 1 evenly splits the retained tokens between recent and global.
    count = budget
    compute = timing.compute(point, count)
    local = count // 2
    fixed = (point.fixed_gb + point.weight_gb) * GB
    room = point.memory_gb * GB - fixed
    stored_kv = point.full_kv_bytes_per_token * kv_bytes_per_element / 2
    staging = point.full_kv_bytes_per_token * count / point.model.num_layers
    hidden_per_token = point.batch * point.model.hidden_size * 2 * point.model.num_layers
    if stored_kv * point.context + staging <= room:
        return Estimate(count, "I", (fixed + stored_kv * point.context + staging) / GB,
                        0, point.context, 0, 0, 0, 0, 0, 0, compute, 0, 0)

    choices = []
    cache_room = room - staging
    maximum_delete = min(point.context - local, math.floor(cache_room / hidden_per_token))
    candidates = {round(i * maximum_delete / 16) for i in range(17)} if maximum_delete >= 0 else set()
    selection_probability = (count - local) / (point.context - local)
    for deleted in sorted(candidates):
        backing = deleted * hidden_per_token
        resident = min(point.context - deleted, math.floor((cache_room - backing) / stored_kv))
        host = point.context - deleted - resident
        if stored_kv * host > backend_capacity_gb * GB:
            continue
        # Fill the local window first and assign the same selection probability to earlier tokens.
        local_reads = max(0, local - resident)
        read_tokens = local_reads + (host - local_reads) * selection_probability
        recompute = deleted * selection_probability
        read_bytes = stored_kv * read_tokens
        write_bytes = stored_kv if host else 0
        io_ms = milliseconds(read_bytes + write_bytes, bandwidth)
        recompute_ms = 0.0
        if deleted:
            # Interpolate two neighboring integer per-request profiles.
            low = math.floor(recompute)
            high = math.ceil(recompute)
            fraction = recompute - low
            recompute_ms = ((1 - fraction) * timing.kv_projection(point, point.batch * low)
                            + fraction * timing.kv_projection(point, point.batch * high))
        choices.append(Estimate(
            count, "III" if deleted else "II", (fixed + staging + backing + resident * stored_kv) / GB,
            stored_kv * host / GB, resident, read_tokens, 0, int(host > 0),
            recompute, read_bytes / GB, write_bytes / GB, compute, recompute_ms,
            io_ms,
        ))
    if choices:
        return min(choices, key=lambda c: c.total_ms)
    return Estimate(count, "OOM", (fixed + staging) / GB,
                    0, 0, 0, 0, 0, 0, 0, 0, compute, 0, 0)


def solid_stalls(compute, kv_proj, prefetch_ms, miss_ms):
    # The next prefetch can run from current attention to the end of the next
    # Q projection. Miss correction runs during the current K/V projection.
    return max(0, prefetch_ms - (compute - kv_proj)), max(0, miss_ms - kv_proj)


@contextmanager
def simulator_timings():
    with tempfile.TemporaryDirectory(prefix="baseline-scalesim-") as work:
        timings = {}
        for size in (128, 256):
            size_dir = Path(work) / str(size)
            size_dir.mkdir()
            for name in ("config.cfg", "gemm.csv"):
                shutil.copyfile(SIMULATOR / "core" / "scalesim_cfg" / name, size_dir / name)
            accelerator = Accelerator(array_height=size, array_width=size)
            comp = SimulatorComp(accelerator, scalesim_work_dir=size_dir)
            comp.call_scalesim = lru_cache(maxsize=None)(comp.call_scalesim)
            timings[size] = Timing(comp)
        yield timings
