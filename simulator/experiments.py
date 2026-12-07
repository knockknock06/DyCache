"""Compute the numerical series shown in the revised Fig. 8–11."""

from dataclasses import replace
import math
from statistics import geometric_mean

from baselines import DY_CACHE_BW, GB, alisa, milliseconds, solid_stalls


SETTINGS = {"ALISA": "capacity_schedule", "SolidAttention": "layer_schedule_paper_overlap_with_write"}
COMPONENTS = ("Projections", "Attention", "MLP", "H→KV restore", "Offload / Others")
FIGURE_FILES = {
    8: "fig08_itl_breakdown.csv",
    9: "fig09_model_throughput.csv",
    10: "fig10_decode_step_throughput.csv",
    11: "fig11_capacity_throughput.csv",
}


def source_key(point):
    case = {8: point.context, 9: point.model.name, 10: point.context - point.prompt, 11: point.context}[point.figure]
    capacity = point.memory_gb - 14 if point.figure == 11 else None
    return point.figure, point.budget, case, point.method, capacity, point.batch


def run_baseline(point, original, timing):
    if point.batch != original.batch or not math.isclose(point.base_compute_ms, original.base_ms, rel_tol=1e-10):
        raise ValueError(f"Base compute or batch does not match for {original.key}")
    # Feed the fresh simulation, rather than the archived timing, to the policies.
    point = replace(point, base_compute_ms=original.base_ms)
    current_ms, current_formula = point.current()
    current_fit = None if point.current_device_gb is None else point.current_device_gb <= point.memory_gb
    if point.method == "ALISA":
        estimate = alisa(point, timing, DY_CACHE_BW, budget=point.budget,
                         kv_bytes_per_element=2, backend_capacity_gb=7680)
        waits = {
            "cache_state": estimate.phase, "device_used_GB": estimate.device_gb,
            "resident_history_tokens": estimate.resident_tokens,
            "read_tokens_per_request": estimate.primary_read_tokens,
            "correction_tokens_per_request": 0, "write_tokens_per_request": estimate.write_tokens,
            "recompute_tokens_per_request": estimate.recompute_tokens, "recompute_ms": estimate.recompute_ms,
            "blocking_io_ms": estimate.blocking_io_ms, "prefetch_wait_ms": None, "miss_wait_ms": None,
        }
        latency = estimate.total_ms
    else:
        # Within the fixed attention budget, a 0.81 overlap for the dynamic
        # half gives a 0.095 expected miss fraction over the complete budget.
        miss = .5 * (1 - .81)
        fetch = milliseconds(point.budget * point.full_kv_bytes_per_token, DY_CACHE_BW)
        write = milliseconds(point.full_kv_bytes_per_token, DY_CACHE_BW)
        if not math.isclose(fetch, point.current_fetch_ms, rel_tol=1e-10):
            raise ValueError(f"SolidAttention transfer budget mismatch for {original.key}")
        kv = timing.kv_projection(point, point.batch)
        prefetch_wait, miss_wait = solid_stalls(point.base_compute_ms, kv, fetch + write, miss * fetch)
        waits = {
            "cache_state": "", "device_used_GB": None, "resident_history_tokens": None,
            "read_tokens_per_request": point.budget, "correction_tokens_per_request": miss * point.budget,
            "write_tokens_per_request": 1, "recompute_tokens_per_request": 0, "recompute_ms": 0,
            "blocking_io_ms": prefetch_wait + miss_wait, "prefetch_wait_ms": prefetch_wait, "miss_wait_ms": miss_wait,
        }
        latency = point.base_compute_ms + waits["blocking_io_ms"]
    if latency is None or latency <= 0:
        raise ValueError(f"The requested baseline is infeasible for {original.key}")
    return {
        "figure": point.figure, "method": point.method, "model": point.model.name,
        "architecture": "MHA" if point.model.num_heads == point.model.num_kv_heads else "GQA",
        "array_size": point.array_size, "frequency_MHz": 700, "backend_bandwidth_GB_s": DY_CACHE_BW,
        "kv_bytes_per_element": 2, "prompt_tokens": point.prompt, "context_tokens": point.context,
        "decode_step": point.context - point.prompt, "attention_budget_tokens": point.budget,
        "batch": point.batch, "total_device_budget_GB": point.memory_gb,
        "fixed_device_overhead_GB": point.fixed_gb, "weight_GB": point.weight_gb,
        "base_compute_ms": point.base_compute_ms, "current_formula": current_formula,
        "current_latency_ms": current_ms, "current_device_fit": current_fit, "current_source": point.source,
        "setting": SETTINGS[point.method], **waits, "latency_ms": latency,
        "throughput_tokens_s": 1000 * point.batch / latency, "speedup_vs_current": current_ms / latency,
        "comparable": current_fit is not False,
    }


def itl_rows(points, revised):
    rows = []
    for point in points:
        parts = {name: point.components[name] for name in COMPONENTS[:-1]}
        if point.key in revised:
            row = revised[point.key]
            parts["Offload / Others"] = row["blocking_io_ms"] + row["recompute_ms"]
            expected = row["latency_ms"]
        else:
            parts["Offload / Others"] = point.components["ALISA recompute"] + point.components["SSD fetch"]
            expected = point.total_ms
        total = sum(parts.values())
        if not math.isclose(total, expected, rel_tol=1e-10):
            raise ValueError(f"ITL components do not sum to the total for {point.key}")
        rows.append({"attention_budget": point.budget, "group": f"BS={point.batch}", "method": point.method,
                     **{f"{name}_ms": value for name, value in parts.items()}, "total_ms": total,
                     "aggregate": "measured"})

    measured = rows.copy()
    columns = [f"{c}_ms" for c in COMPONENTS]
    for budget in sorted({p.budget for p in points}):
        groups = [r for r in measured if r["attention_budget"] == budget]
        summaries = {}
        for method in dict.fromkeys(r["method"] for r in groups):
            series = [r for r in groups if r["method"] == method]
            total = geometric_mean([r["total_ms"] for r in series])
            components = {c: geometric_mean([r[c] for r in series]) if all(r[c] > 0 for r in series) else 0.0
                          for c in columns}
            scale = total / sum(components.values())
            summaries[method] = {"attention_budget": budget, "group": "Geomean", "method": method,
                                 **{c: value * scale for c, value in components.items()}, "total_ms": total,
                                 "aggregate": "geometric_mean_bs1_2_4_8"}
        ideal = summaries["Full KV Sparse Compute"]
        for method in SETTINGS:
            row = summaries[method]
            for column in columns[:-1]:
                row[column] = ideal[column]
            row[columns[-1]] = row["total_ms"] - ideal["total_ms"]
        rows.extend(summaries.values())

    ideal = {(r["attention_budget"], r["group"]): r["total_ms"] for r in rows if r["method"] == "Full KV Sparse Compute"}
    for row in rows:
        reference = ideal[row["attention_budget"], row["group"]]
        for name in COMPONENTS:
            row[f"Normalized {name}"] = row[f"{name}_ms"] / reference
        row["normalized_total_latency"] = row["total_ms"] / reference
    return rows


def throughput(point, revised):
    if point.key in revised:
        return revised[point.key]["throughput_tokens_s"]
    return point.throughput


def normalized_rows(figure, points, revised):
    field = "model" if figure == 9 else "decode_step"
    rows = []
    for budget in sorted({p.budget for p in points}):
        panel = [p for p in points if p.budget == budget]
        references = {p.case: p.throughput for p in panel if p.method == "Ours"}
        samples = [{"attention_budget": budget, field: p.case, "method": p.method,
                    "selected_batch_size": p.batch, "throughput_tokens_per_s": throughput(p, revised),
                    "normalized_throughput": throughput(p, revised) / references[p.case]} for p in panel]
        rows.extend(samples)
        for method in dict.fromkeys(p.method for p in panel):
            series = [r for r in samples if r["method"] == method]
            rows.append({"attention_budget": budget, field: "Geomean", "method": method,
                         "selected_batch_size": None, "throughput_tokens_per_s": None if figure == 9 else
                         geometric_mean([r["throughput_tokens_per_s"] for r in series]),
                         "normalized_throughput": geometric_mean([r["normalized_throughput"] for r in series])})
    return rows


def figure_rows(figure, points, revised):
    if figure == 8:
        return itl_rows(points, revised)
    if figure in (9, 10):
        return normalized_rows(figure, points, revised)
    return [{"seq_len": p.case, "attention_budget": p.budget, "memory_budget_GB": p.capacity_gb,
             "total_device_budget_GB": p.capacity_gb + 14, "method": p.method, "selected_batch_size": p.batch,
             "throughput_tokens_per_s": throughput(p, revised)} for p in points]
