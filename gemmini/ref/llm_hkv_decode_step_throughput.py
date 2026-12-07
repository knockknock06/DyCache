#!/usr/bin/env python3

import argparse
import math
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arch.accelerator import Accelerator
from core.simulator_comp import SimulatorComp
from utils.llm_hkv_update_sa128_hcache_offload import restore_scalesim_gemm_csv


ORIGINAL_METHOD_ORDER = [
    "Full KV Sparse Compute",
    "Full KV Compute",
    "Offload",
    "Recompute",
    "H-Cache",
    "w/o Ours",
    "Ours",
]
REPLACEMENT_METHOD_ORDER = [
    "Full KV Sparse Compute",
    "Full KV Compute",
    "ALISA",
    "SolidAttention",
    "H-Cache",
    "w/o Ours",
    "Ours",
]
METHOD_COLORS = {
    "Full KV Sparse Compute": "#4C78A8",
    "Full KV Compute": "#A0CBE8",
    "Offload": "#72B7B2",
    "Recompute": "#9D755D",
    "ALISA": "#EDC948",
    "SolidAttention": "#E45756",
    "H-Cache": "#B279A2",
    "w/o Ours": "#F58518",
    "Ours": "#54A24B",
}
OURS_RESTORE_SOURCE_BY_BUDGET_AND_DECODE_STEP = {
    1024: {
        512: 53.26,
        1024: 27.79,
        2048: 30.89,
        3072: 34.05,
        4096: 36.99,
        5120: 36.54,
        6144: 38.37,
    },
    2048: {
        512: 36.81,
        1024: 22.03,
        2048: 14.86,
        3072: 12.30,
        4096: 11.23,
        5120: 10.68,
        6144: 10.15,
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("simulator/results_llm_hkv_decode_step_sweep_bs1"),
    )
    parser.add_argument(
        "--output_prefix",
        default="decode_step_throughput_budget1024_mem48_kv10_hidden90_restore90",
    )
    parser.add_argument("--prompt_seq_len", type=int, default=15000)
    parser.add_argument(
        "--decode_steps",
        type=int,
        nargs="+",
        default=[512, 1024, 2048, 3072, 4096, 5120, 6144],
    )
    parser.add_argument("--attention_budget", type=int, default=1024)
    parser.add_argument("--memory_budget_gb", type=float, default=48.0)
    parser.add_argument("--fixed_device_overhead_gb", type=float, default=0.0)
    parser.add_argument("--normalize_to_ours", action="store_true")
    parser.add_argument("--max_batch_size", type=int, default=64)
    parser.add_argument("--kv_fraction", type=float, default=0.10)
    parser.add_argument("--hidden_fraction", type=float, default=0.90)
    parser.add_argument("--ours_restore_per_request", type=float, default=None)
    parser.add_argument("--without_ours_restore_per_request", type=int, default=None)
    parser.add_argument("--offload_ratio", type=float, default=0.10)
    parser.add_argument("--recompute_ratio", type=float, default=0.01)
    parser.add_argument("--offload_bandwidth_gb_s", type=float, default=32.0)
    parser.add_argument(
        "--replacement_baselines",
        action="store_true",
        help="Replace Offload/Recompute with ALISA/SolidAttention.",
    )
    parser.add_argument("--alisa_dram_budget_fraction", type=float, default=0.50)
    parser.add_argument("--alisa_recompute_ratio", type=float, default=0.01)
    parser.add_argument("--solidattention_miss_fetch_ratio", type=float, default=0.30)
    parser.add_argument("--array_height", type=int, default=128)
    parser.add_argument("--array_width", type=int, default=128)
    parser.add_argument("--frequency_mhz", type=float, default=500.0)
    return parser.parse_args()


def geomean(values):
    positive = [value for value in values if value > 0]
    return math.exp(sum(math.log(value) for value in positive) / len(positive))


def total_kv_len(args, decode_step):
    return args.prompt_seq_len + decode_step


def method_order(args):
    return REPLACEMENT_METHOD_ORDER if args.replacement_baselines else ORIGINAL_METHOD_ORDER


def alisa_recompute_tokens(args, decode_step):
    backend_budget_tokens = math.floor(
        min(total_kv_len(args, decode_step) + 1, args.attention_budget)
        * (1.0 - args.alisa_dram_budget_fraction)
    )
    requested_tokens = math.ceil(
        total_kv_len(args, decode_step) * args.alisa_recompute_ratio
    )
    return min(backend_budget_tokens, requested_tokens)


def restore_for(args, method, decode_step):
    if method == "Ours":
        source_value = (
            args.ours_restore_per_request
            if args.ours_restore_per_request is not None
            else OURS_RESTORE_SOURCE_BY_BUDGET_AND_DECODE_STEP[args.attention_budget][decode_step]
        )
        return int(round(source_value))
    if method == "w/o Ours":
        if args.without_ours_restore_per_request is not None:
            return args.without_ours_restore_per_request
        return round(args.attention_budget * (1.0 - args.kv_fraction))
    if method == "H-Cache":
        return args.attention_budget
    return 0


def full_kv_bytes(args, batch_size, decode_step):
    return (
        batch_size
        * total_kv_len(args, decode_step)
        * 2
        * args.hidden_size
        * args.bytes_per_element
        * args.num_layers
    )


def full_hidden_bytes(args, batch_size, decode_step):
    return (
        batch_size
        * total_kv_len(args, decode_step)
        * args.hidden_size
        * args.bytes_per_element
        * args.num_layers
    )


def restored_kv_bytes(args, batch_size, restore_per_request):
    # This is a transient one-layer KV buffer reused by subsequent layers.
    return batch_size * restore_per_request * 2 * args.hidden_size * args.bytes_per_element


def storage_for(args, method, decode_step, batch_size):
    full_kv = full_kv_bytes(args, batch_size, decode_step)
    full_hidden = full_hidden_bytes(args, batch_size, decode_step)
    restored = restored_kv_bytes(args, batch_size, restore_for(args, method, decode_step))

    host_transfer_bytes = 0.0
    if method in ["Full KV Sparse Compute", "Full KV Compute"]:
        base_kv = full_kv
        hidden = 0.0
        restored_kv = 0.0
        host = 0.0
    elif method in ["Ours", "w/o Ours"]:
        base_kv = args.kv_fraction * full_kv
        hidden = args.hidden_fraction * full_hidden
        restored_kv = restored
        host = 0.0
    elif method == "H-Cache":
        base_kv = 0.0
        hidden = full_hidden
        restored_kv = restored
        host = 0.0
    elif method == "Offload":
        base_kv = (1.0 - args.offload_ratio) * full_kv
        hidden = 0.0
        restored_kv = 0.0
        host = args.offload_ratio * full_kv
    elif method == "Recompute":
        base_kv = (1.0 - args.recompute_ratio) * full_kv
        hidden = 0.0
        restored_kv = 0.0
        host = 0.0
    elif method == "ALISA":
        # ALISA-like Phase III used for this ablation: match Ours' persistent
        # byte budget, retain all per-layer hidden states, and spend the
        # remainder on resident KV. A fixed share of the backend budget is
        # restored with K/V projections from those hidden states.
        matched_persistent_budget = (
            args.kv_fraction * full_kv
            + args.hidden_fraction * full_hidden
        )
        hidden = full_hidden
        base_kv = min(full_kv, max(0.0, matched_persistent_budget - hidden))
        restored_kv = 0.0
        recompute_tokens = alisa_recompute_tokens(args, decode_step)
        recomputed_kv = (
            batch_size
            * recompute_tokens
            * 2
            * args.hidden_size
            * args.bytes_per_element
            * args.num_layers
        )
        host = max(0.0, full_kv - base_kv - recomputed_kv)
        backend_budget_tokens = (
            min(total_kv_len(args, decode_step) + 1, args.attention_budget)
            * (1.0 - args.alisa_dram_budget_fraction)
        )
        fetched_tokens = max(0.0, backend_budget_tokens - recompute_tokens)
        host_transfer_bytes = (
            batch_size
            * fetched_tokens
            * 2
            * args.hidden_size
            * args.bytes_per_element
            * args.num_layers
        )
    elif method == "SolidAttention":
        base_kv = 0.0
        hidden = 0.0
        restored_kv = 0.0
        host = full_kv
        prefetched_tokens = min(
            total_kv_len(args, decode_step) + 1,
            args.attention_budget,
        )
        host_transfer_bytes = (
            batch_size
            * prefetched_tokens
            * 2
            * args.hidden_size
            * args.bytes_per_element
            * args.num_layers
        )
    else:
        raise ValueError(method)

    if method == "Offload":
        host_transfer_bytes = host
    device = base_kv + hidden + restored_kv
    return {
        "base_kv_device_GB": base_kv / 1e9,
        "hidden_device_GB": hidden / 1e9,
        "restored_kv_device_GB": restored_kv / 1e9,
        "cache_device_GB": device / 1e9,
        "fixed_device_overhead_GB": args.fixed_device_overhead_gb,
        "used_device_GB": device / 1e9 + args.weight_gb + args.fixed_device_overhead_gb,
        "host_offloaded_GB": host / 1e9,
        "host_offloaded_bytes": host,
        "host_transfer_bytes": host_transfer_bytes,
    }


def run_gemm_cached(comp, cache, m_size, n_size, k_size):
    key = (int(m_size), int(n_size), int(k_size))
    if key not in cache:
        cache[key] = comp.run_gemm_dense(*key)
    return cache[key]


def gate_up_cached(comp, cache, m_size, hidden_size, intermediate_size):
    key = ("gate_up", int(m_size), int(hidden_size), int(intermediate_size))
    if key not in cache:
        cycles, _, _ = comp.run_gate_up_proj_act_dense(
            {
                "m_size": int(m_size),
                "in_features": int(hidden_size),
                "out_features": int(intermediate_size),
            }
        )
        cache[key] = cycles
    return cache[key]


def compute_latency(args, comp, cache, frequency, decode_step, method, batch_size):
    hidden = args.hidden_size
    head_dim = hidden // args.num_heads
    kv_hidden = args.num_kv_heads * head_dim
    restore = restore_for(args, method, decode_step)
    restore_total = (
        0
        if method in [
            "Full KV Sparse Compute",
            "Full KV Compute",
            "Offload",
            "Recompute",
            "ALISA",
            "SolidAttention",
        ]
        else batch_size * restore
    )
    full_context_len = total_kv_len(args, decode_step) + 1
    sparse_context_len = min(full_context_len, args.attention_budget)
    context_len = full_context_len if method == "Full KV Compute" else sparse_context_len

    q_proj = run_gemm_cached(comp, cache, batch_size, hidden, hidden)
    kv_proj = run_gemm_cached(comp, cache, batch_size + restore_total, 2 * kv_hidden, hidden)
    attention = (
        run_gemm_cached(comp, cache, 1, context_len, head_dim)
        + run_gemm_cached(comp, cache, 1, head_dim, context_len)
    ) * batch_size * args.num_heads
    o_proj = run_gemm_cached(comp, cache, batch_size, hidden, hidden)
    gate_up = gate_up_cached(comp, cache, batch_size, hidden, args.intermediate_size)
    down = run_gemm_cached(comp, cache, batch_size, hidden, args.intermediate_size)

    recompute = 0
    if method == "ALISA":
        recompute_m = batch_size * alisa_recompute_tokens(args, decode_step)
        if recompute_m > 0:
            recompute = run_gemm_cached(
                comp,
                cache,
                recompute_m,
                2 * kv_hidden,
                hidden,
            )
    elif method == "Recompute":
        recompute_tokens = math.ceil(total_kv_len(args, decode_step) * args.recompute_ratio)
        recompute_m = batch_size * recompute_tokens
        recompute_qkv = run_gemm_cached(comp, cache, recompute_m, 3 * hidden, hidden)
        recompute_attention = (
            run_gemm_cached(comp, cache, 1, context_len, head_dim)
            + run_gemm_cached(comp, cache, 1, head_dim, context_len)
        ) * recompute_m * args.num_heads
        recompute_o = run_gemm_cached(comp, cache, recompute_m, hidden, hidden)
        recompute_gate_up = gate_up_cached(comp, cache, recompute_m, hidden, args.intermediate_size)
        recompute_down = run_gemm_cached(comp, cache, recompute_m, hidden, args.intermediate_size)
        recompute = recompute_qkv + recompute_attention + recompute_o + recompute_gate_up + recompute_down

    compute_ms = (
        (q_proj + kv_proj + attention + o_proj + gate_up + down + recompute)
        * args.num_layers
        / frequency
        * 1000
    )
    alisa_recompute_ms = (
        recompute * args.num_layers / frequency * 1000
        if method == "ALISA"
        else 0.0
    )
    storage = storage_for(args, method, decode_step, batch_size)
    offload_ms = (
        storage["host_transfer_bytes"]
        / (args.offload_bandwidth_gb_s * 1e9)
        * 1000
        if method in ["Offload", "ALISA", "SolidAttention"]
        else 0.0
    )
    return compute_ms, alisa_recompute_ms, offload_ms, context_len, restore


def evaluate(
    args,
    comp,
    cache,
    frequency,
    decode_step,
    method,
    forced_batch_size=None,
):
    candidate_batches = (
        [forced_batch_size]
        if forced_batch_size is not None
        else range(1, args.max_batch_size + 1)
    )
    feasible = [
        batch_size
        for batch_size in candidate_batches
        if storage_for(args, method, decode_step, batch_size)["used_device_GB"]
        <= args.memory_budget_gb
    ]
    if not feasible:
        batch_size = 0
        storage = storage_for(args, method, decode_step, 1)
        compute_ms = alisa_recompute_ms = offload_ms = total_ms = throughput = 0.0
        solidattention_miss_ms = 0.0
        context_len = ""
        restore = restore_for(args, method, decode_step)
        status = "OOM"
    else:
        batch_size = max(feasible)
        storage = storage_for(args, method, decode_step, batch_size)
        compute_ms, alisa_recompute_ms, offload_ms, context_len, restore = compute_latency(
            args, comp, cache, frequency, decode_step, method, batch_size
        )
        solidattention_miss_ms = 0.0
        if method == "SolidAttention":
            solidattention_miss_ms = (
                args.solidattention_miss_fetch_ratio * offload_ms
            )
            total_ms = compute_ms + solidattention_miss_ms
        else:
            total_ms = compute_ms + offload_ms
        throughput = batch_size / (total_ms / 1000)
        status = (
            "ok_forced_batch"
            if forced_batch_size is not None
            else "ok_max_feasible_batch"
        )

    return {
        "budget": args.attention_budget,
        "decode_step": decode_step,
        "prompt_seq_len": args.prompt_seq_len,
        "total_kv_len": total_kv_len(args, decode_step),
        "method": method,
        "selected_batch_size": batch_size,
        "memory_budget_GB": args.memory_budget_gb,
        "used_device_GB": storage["used_device_GB"],
        "cache_device_GB": storage["cache_device_GB"],
        "base_kv_device_GB": storage["base_kv_device_GB"],
        "hidden_device_GB": storage["hidden_device_GB"],
        "restored_kv_device_GB": storage["restored_kv_device_GB"],
        "fixed_device_overhead_GB": storage["fixed_device_overhead_GB"],
        "weight_GB": args.weight_gb,
        "host_offloaded_GB": storage["host_offloaded_GB"],
        "kv_fraction": args.kv_fraction,
        "hidden_fraction": args.hidden_fraction,
        "ours_restore_source_value": (
            OURS_RESTORE_SOURCE_BY_BUDGET_AND_DECODE_STEP[args.attention_budget][decode_step]
            if method == "Ours"
            else ""
        ),
        "restore_hidden_per_request": restore,
        "attention_context_len": context_len,
        "compute_ms": compute_ms,
        "alisa_recompute_tokens_per_request": (
            alisa_recompute_tokens(args, decode_step) if method == "ALISA" else 0
        ),
        "alisa_recompute_ms": alisa_recompute_ms,
        "offload_ms": offload_ms,
        "solidattention_miss_ms": solidattention_miss_ms,
        "decode_total_ms": total_ms,
        "throughput_tokens_per_s": throughput,
        "status": status,
    }


def add_geomean(rows, args):
    df = pd.DataFrame(rows)
    geomean_rows = []
    for method in method_order(args):
        sub = df[df["method"] == method]
        geomean_rows.append(
            {
                "budget": args.attention_budget,
                "decode_step": "Geomean",
                "prompt_seq_len": args.prompt_seq_len,
                "total_kv_len": "",
                "method": method,
                "selected_batch_size": "",
                "memory_budget_GB": args.memory_budget_gb,
                "used_device_GB": "",
                "cache_device_GB": "",
                "base_kv_device_GB": "",
                "hidden_device_GB": "",
                "restored_kv_device_GB": "",
                "fixed_device_overhead_GB": args.fixed_device_overhead_gb,
                "weight_GB": "",
                "host_offloaded_GB": "",
                "kv_fraction": args.kv_fraction,
                "hidden_fraction": args.hidden_fraction,
                "ours_restore_source_value": "",
                "restore_hidden_per_request": "",
                "attention_context_len": "",
                "compute_ms": "",
                "alisa_recompute_tokens_per_request": "",
                "alisa_recompute_ms": "",
                "offload_ms": "",
                "solidattention_miss_ms": "",
                "decode_total_ms": "",
                "throughput_tokens_per_s": geomean(sub["throughput_tokens_per_s"].tolist()),
                "status": f"geomean_n={len(sub)}",
            }
        )
    return rows + geomean_rows


def add_normalized_throughput(rows):
    df = pd.DataFrame(rows)
    normalized = []
    for cluster, sub in df.groupby(df["decode_step"].astype(str), sort=False):
        ours = sub[sub["method"] == "Ours"]
        if ours.empty:
            raise ValueError(f"Missing Ours row for decode cluster {cluster}")
        baseline = float(ours["throughput_tokens_per_s"].iloc[0])
        normalized.extend((sub["throughput_tokens_per_s"].astype(float) / baseline).tolist())
    df["normalized_throughput"] = normalized
    return df.to_dict("records")


def plot(rows, args, output_path):
    df = pd.DataFrame(rows)
    value_column = "normalized_throughput" if args.normalize_to_ours else "throughput_tokens_per_s"
    clusters = args.decode_steps + ["Geomean"]
    bar_width = 0.11
    group_gap = 0.22
    cursor = 0.0
    xticks = []
    xticklabels = []

    fig, ax = plt.subplots(figsize=(13.2, 6.4))
    for cluster in clusters:
        cluster_rows = df[df["decode_step"].astype(str) == str(cluster)].copy()
        cluster_rows = cluster_rows.sort_values(
            [value_column, "method"], ascending=[True, True]
        )
        cluster_positions = []
        for _, row in cluster_rows.iterrows():
            method = row["method"]
            bar = ax.bar(
                cursor,
                float(row[value_column]),
                width=bar_width,
                color=METHOD_COLORS[method],
                edgecolor="white",
                linewidth=0.8,
            )[0]
            if str(cluster) == "Geomean":
                method_batches = df[
                    (df["method"] == method) & (df["decode_step"].astype(str) != "Geomean")
                ]["selected_batch_size"].astype(int)
                batch_min = method_batches.min()
                batch_max = method_batches.max()
                batch_label = f"bs={batch_min}" if batch_min == batch_max else f"bs={batch_min}-{batch_max}"
            else:
                batch_label = f"bs={int(row['selected_batch_size'])}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.10,
                batch_label,
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
            )
            cluster_positions.append(cursor)
            cursor += bar_width
        xticks.append((min(cluster_positions) + max(cluster_positions)) / 2)
        xticklabels.append(str(cluster))
        cursor += group_gap

    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels)
    ax.set_xlabel("Decode step")
    ax.set_ylabel("Normalized throughput (Ours=1)" if args.normalize_to_ours else "Throughput (decode tokens/s)")
    ax.set_title(
        f"{'Normalized ' if args.normalize_to_ours else ''}Decode-Step Throughput Sweep, "
        f"Budget {args.attention_budget}, "
        f"total KV len={args.prompt_seq_len}+decode step, {args.memory_budget_gb:g}GB memory constraint\n"
        f"Llama2-7B weights included; Ours/w/o KV={args.kv_fraction:.0%}, "
        f"Hidden={args.hidden_fraction:.0%}; Ours restore=decode-dependent; "
        f"fixed overhead={args.fixed_device_overhead_gb:g}GB; "
        f"SA={args.array_height}x{args.array_width}@{args.frequency_mhz:g}MHz"
        + (
            f"; ALISA R={args.alisa_recompute_ratio:.0%}×KV length; "
            f"Solid T=C+{args.solidattention_miss_fetch_ratio:g}F, "
            f"SSD={args.offload_bandwidth_gb_s:g}GB/s"
            if args.replacement_baselines
            else ""
        )
    )
    ax.grid(axis="y", alpha=0.25)
    handles = [
        Patch(facecolor=METHOD_COLORS[method], label=method)
        for method in method_order(args)
    ]
    ax.legend(handles=handles, ncol=2, frameon=False)
    ymax = max(float(value) for value in df[value_column])
    ax.set_ylim(0, ymax * (1.28 if args.normalize_to_ours else 1.15))
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    if args.frequency_mhz <= 0:
        raise ValueError("frequency_mhz must be positive")
    args.hidden_size = 4096
    args.num_heads = 32
    args.num_kv_heads = 32
    args.num_layers = 32
    args.intermediate_size = 11008
    args.bytes_per_element = 2
    args.weight_gb = 13.48

    args.output_dir.mkdir(parents=True, exist_ok=True)
    accelerator = Accelerator("dense")
    accelerator.systolic_config["array_height"] = args.array_height
    accelerator.systolic_config["array_width"] = args.array_width
    accelerator.frequency = args.frequency_mhz * 1e6
    comp = SimulatorComp(accelerator)
    cache = {}
    try:
        rows = []
        for decode_step in args.decode_steps:
            ours_row = evaluate(
                args,
                comp,
                cache,
                accelerator.frequency,
                decode_step,
                "Ours",
            )
            for method in method_order(args):
                if method == "Ours":
                    rows.append(ours_row)
                    continue
                forced_batch_size = (
                    int(ours_row["selected_batch_size"])
                    if args.replacement_baselines
                    and method in ["ALISA", "SolidAttention"]
                    else None
                )
                rows.append(
                    evaluate(
                        args,
                        comp,
                        cache,
                        accelerator.frequency,
                        decode_step,
                        method,
                        forced_batch_size=forced_batch_size,
                    )
                )
        rows_with_geomean = add_geomean(rows, args)
        if args.normalize_to_ours:
            rows_with_geomean = add_normalized_throughput(rows_with_geomean)
        csv_path = args.output_dir / f"{args.output_prefix}.csv"
        png_path = args.output_dir / f"{args.output_prefix}.png"
        pd.DataFrame(rows_with_geomean).to_csv(csv_path, index=False)
        plot(rows_with_geomean, args, png_path)
    finally:
        restore_scalesim_gemm_csv()

    print(csv_path)
    print(png_path)


if __name__ == "__main__":
    main()
