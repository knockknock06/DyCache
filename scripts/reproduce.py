#!/usr/bin/env python3
"""Recompute and verify numerical results for DyCache Fig. 8–11."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "simulator"), str(ROOT / "vendor" / "SCALE-Sim")]

from baselines import current_points, simulator_timings
from experiments import FIGURE_FILES, figure_rows, run_baseline, source_key
from source_simulator import simulate

ORIGINAL_POINTS = {8: 64, 9: 112, 10: 98, 11: 126}
BASELINE_POINTS = {8: 16, 9: 32, 10: 28, 11: 36}
CHECK_KEYS = {
    "source_simulator.csv": ["figure", "budget", "model", "case", "method", "batch"],
    "baseline_points.csv": ["figure", "attention_budget_tokens", "model", "context_tokens", "method", "total_device_budget_GB"],
    FIGURE_FILES[8]: ["attention_budget", "group", "method"],
    FIGURE_FILES[9]: ["attention_budget", "model", "method"],
    FIGURE_FILES[10]: ["attention_budget", "decode_step", "method"],
    FIGURE_FILES[11]: ["seq_len", "attention_budget", "memory_budget_GB", "method"],
}


def save_data(output, filename, rows):
    pd.DataFrame.from_records(rows).to_csv(output / filename, index=False)


def verify(output, figures):
    names = ["source_simulator.csv", "baseline_points.csv", *(FIGURE_FILES[f] for f in figures)]
    for name in names:
        expected = pd.read_csv(ROOT / "expected" / name)
        actual = pd.read_csv(output / name)
        if "figure" in expected:
            expected = expected[expected["figure"].isin(figures)]
        order = CHECK_KEYS[name]
        pd.testing.assert_frame_equal(
            actual.sort_values(order, kind="stable").reset_index(drop=True),
            expected.sort_values(order, kind="stable").reset_index(drop=True),
            check_dtype=False, rtol=1e-10, atol=1e-9, obj=name,
        )
        print(f"PASS {name}: {len(actual)} rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=int, choices=sorted(FIGURE_FILES), nargs="+", default=sorted(FIGURE_FILES))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--verify-only", action="store_true", help="check an existing output directory")
    args = parser.parse_args()
    figures = sorted(set(args.figures))
    output = args.output_dir.resolve()
    if any(output.is_relative_to(ROOT / directory) for directory in ("inputs", "expected")):
        parser.error("choose an output directory outside inputs/ and expected/")
    if args.verify_only:
        verify(output, figures)
        return

    start = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    manifest = list(current_points())
    source_rows, baseline_rows = [], []
    with simulator_timings() as timings:
        for figure in figures:
            timing = timings[256 if figure == 9 else 128]
            print(f"Fig. {figure}: computing original operating points and revised baselines", flush=True)
            originals = simulate(figure, timing)
            originals_by_key = {p.key: p for p in originals}
            if len(originals_by_key) != len(originals):
                raise ValueError(f"Missing or duplicate source points for Fig. {figure}")
            if len(originals) != ORIGINAL_POINTS[figure]:
                raise ValueError(f"Wrong source point count for Fig. {figure}")
            revised = {}
            for point in manifest:
                if point.figure != figure:
                    continue
                key = source_key(point)
                revised[key] = run_baseline(point, originals_by_key[key], timings[point.array_size])
            if len(revised) != BASELINE_POINTS[figure]:
                raise ValueError(f"Wrong baseline point count for Fig. {figure}")
            source_rows.extend(p.audit_row() for p in originals)
            baseline_rows.extend(revised.values())
            save_data(output, FIGURE_FILES[figure], figure_rows(figure, originals, revised))

    save_data(output, "source_simulator.csv", source_rows)
    save_data(output, "baseline_points.csv", baseline_rows)
    verify(output, figures)
    print(f"Completed in {perf_counter() - start:.1f} seconds. Results at {output}", flush=True)


if __name__ == "__main__":
    main()
