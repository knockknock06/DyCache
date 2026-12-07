"""ALISA and SolidAttention numerical models used in the revised figures."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import csv
import math
import shutil
import tempfile

from arch.accelerator import Accelerator
from core.simulator_comp import SimulatorComp
from llm_gqa_model_configs import GQA_MODEL_CONFIGS
from llm_hkv_model_sweep_throughput import MHA_UNDER20_MODEL_SHAPES, ModelShape, kv_hidden

SIMULATOR = Path(__file__).resolve().parent
INPUTS = SIMULATOR.parent / "inputs"
BUNDLE = INPUTS / "results_performance_evaluation_700mhz_bundle"
FINAL = BUNDLE / "solidattention_bw4_miss25"
MHA = INPUTS / "results_llm_hkv_model_sweep_mha_under20_s15000_sa256_totalmem48gb"
GQA = INPUTS / "results_llm_gqa_cskv50_s15000_sa128_freq700_bw4"


METHODS = ("ALISA", "SolidAttention")


MODELS = {m.name: m for m in MHA_UNDER20_MODEL_SHAPES}
MODELS.update({config.name: config.model_shape() for config in GQA_MODEL_CONFIGS})


LLAMA = "Llama2-7B"


NPU_HZ = 700e6


DY_CACHE_BW = 4.0


GB = 1e9


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def milliseconds(byte_count, bandwidth):
    return 1000 * byte_count / (bandwidth * GB)


@dataclass(frozen=True)
class Point:
    figure: int
    method: str
    model: ModelShape
    array_size: int
    prompt: int
    context: int
    budget: int
    batch: int
    memory_gb: float
    fixed_gb: float
    weight_gb: float
    base_compute_ms: float
    current_recompute_ms: float
    current_recompute_tokens: int
    current_fetch_ms: float
    current_device_gb: float | None
    published_throughput: float
    source: str

    @property
    def full_kv_bytes_per_token(self):
        return 4 * kv_hidden(self.model) * self.model.num_layers * self.batch

    def current(self):
        if self.method == "ALISA":
            total = self.base_compute_ms + self.current_recompute_ms + self.current_fetch_ms
            formula = "C + recompute + F"
        elif self.figure == 8:
            total = max(self.base_compute_ms, self.current_fetch_ms) + .25 * self.current_fetch_ms
            formula = "max(C,F) + 0.25F"
        else:
            total = self.base_compute_ms + .25 * self.current_fetch_ms
            formula = "C + 0.25F"
        if not math.isclose(1000 * self.batch / total, self.published_throughput, rel_tol=1e-10):
            raise ValueError(f"Current-paper replay differs from the final CSV: {self}")
        return total, formula


def current_points():
    """Read actual plotted points and recover the components needed to replay them."""
    path = FINAL / "fixed_bs_normalized_total_latency_decode_palette_full_offload.csv"
    for r in read(path):
        if r["method"] not in METHODS or r["batch_size"] not in {"1", "2", "4", "8"}:
            continue
        yield Point(8, r["method"], MODELS[LLAMA], 128, 15000, 15000, int(r["attention_budget"]),
                    int(r["batch_size"]), 48, 0, 13.48,
                    sum(float(r[c]) for c in ("Projections_ms", "Attention_ms", "MLP_ms")),
                    float(r["ALISA recompute_ms"]), int(r["alisa_recompute_tokens_per_request"]),
                    float(r["solidattention_full_prefetch_ms"] if r["method"] == "SolidAttention" else r["SSD fetch_ms"]),
                    float(r["used_device_GB"]), float(r["throughput_tokens_per_s"]),
                    str(path.relative_to(INPUTS)))

    gqa_path = GQA / "gqa_model_sweep_capacity_throughput.csv"
    offload_path = BUNDLE / "model_decode_sweeps_full_offload_solid20_freq700mhz.csv"
    mha_full_offload = {(r["budget"], r["point"]): r for r in read(offload_path)
                        if r["sweep"] == "Model Sweep" and r["method"] == "Full Offload"
                        and r["point"] != "Geomean"}
    for budget in (1000, 2000):
        mha_path = MHA / f"freq700_work_budget{budget // 1000}k/model_sweep_capacity_throughput.csv"
        path, = FINAL.glob(f"*merged_budget{budget}.csv")
        published = {(r["model"], r["method"]): r for r in read(path)
                     if r["model"] != "Geomean" and r["method"] in METHODS}
        sources = {key: (r, mha_path) for r in read(mha_path)
                   if (key := (r["model"], r["method"])) in published}
        sources.update({key: (r, gqa_path) for r in read(gqa_path)
                        if int(r["attention_budget"]) == budget
                        and (key := (r["model"], r["method"])) in published})
        for (model, method), final_row in published.items():
            r, raw_path = sources[model, method]
            recompute = float(r.get("ALISA_recompute_ms", r.get("alisa_recompute_ms")))
            batch = int(r["selected_batch_size"])
            if batch != int(float(final_row["selected_batch_size"])):
                raise ValueError(f"Model-sweep batch differs for {model}, budget {budget}, {method}")
            if method == "ALISA" and raw_path == mha_path:
                # The final MHA ALISA bars are numerically the full-offload
                # rows, with the original model-sweep batch and no recompute.
                offload = mha_full_offload[f"{budget // 1000}K", model]
                if batch != int(float(offload["selected_batch_size"])):
                    raise ValueError(f"Full-offload batch differs for {model}, budget {budget}")
                yield Point(9, method, MODELS[model], 256, 15000, 15000, budget, batch, 48, 0,
                            float(r["weight_GB"]), float(offload["compute_ms"]), 0, 0,
                            float(offload["fetch_ms"]), None, float(final_row["throughput_tokens_per_s"]),
                            str(offload_path.relative_to(INPUTS)))
                continue
            yield Point(9, method, MODELS[model], 256, 15000, 15000, budget, batch, 48, 0,
                        float(r["weight_GB"]) if "weight_GB" in r else float(r["weight_bytes"]) / GB,
                        float(r["compute_ms"]) - recompute, recompute,
                        int(float(r["alisa_recompute_tokens_per_request"])),
                        float(r.get("offload_ms", r.get("full_fetch_ms"))),
                        float(r["used_device_GB"]), float(final_row["throughput_tokens_per_s"]),
                        str(raw_path.relative_to(INPUTS)))

    for path in sorted(FINAL.glob("decode_step_throughput_budget*_mem48*freq700mhz.csv")):
        for r in read(path):
            if r["method"] not in METHODS or r["decode_step"] == "Geomean":
                continue
            recompute = float(r["alisa_recompute_ms"])
            yield Point(10, r["method"], MODELS[LLAMA], 128, int(r["prompt_seq_len"]),
                        int(float(r["total_kv_len"])), int(r["budget"]), int(float(r["selected_batch_size"])),
                        float(r["memory_budget_GB"]), float(r["fixed_device_overhead_GB"]), float(r["weight_GB"]),
                        float(r["compute_ms"]) - recompute, recompute, int(float(r["alisa_recompute_tokens_per_request"])),
                        float(r["offload_ms"]), float(r["used_device_GB"]),
                        float(r["throughput_tokens_per_s"]), str(path.relative_to(INPUTS)))

    path = FINAL / "capacity_plotted_data.csv"
    for r in read(path):
        if r["method"] not in METHODS:
            continue
        recompute = int(r["alisa_recompute_tokens_per_request"])
        if recompute:
            raise ValueError("Need a compute decomposition for the Fig. 11 ALISA data")
        yield Point(11, r["method"], MODELS[LLAMA], 128, int(r["seq_len"]), int(r["seq_len"]),
                    int(r["attention_budget"]), int(r["selected_batch_size"]), 14 + float(r["memory_budget_GB"]),
                    0, 14, float(r["decode_compute_ms"]), 0, recompute, float(r["backend_fetch_ms"]),
                    14 + float(r["used_capacity_GB"]), float(r["throughput_tokens_per_s"]),
                    str(path.relative_to(INPUTS)))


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
        # Without the authors' SWA traces, each earlier token has the same
        # expected chance of being selected. The newest resident tokens fill
        # the deterministic local window first.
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
            accelerator = Accelerator("dense")
            accelerator.systolic_config.update(array_height=size, array_width=size)
            accelerator.frequency = NPU_HZ
            comp = SimulatorComp(accelerator, scalesim_work_dir=size_dir)
            comp.call_scalesim = lru_cache(maxsize=None)(comp.call_scalesim)
            timings[size] = Timing(comp)
        yield timings
