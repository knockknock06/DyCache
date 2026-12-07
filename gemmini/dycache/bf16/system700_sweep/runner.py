#!/usr/bin/env python3
"""Run the paper-shaped multi-model/decode sweep using the unchanged 700 MHz RTL."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'system700'))
import run as engine
sys.path.insert(0, str(HERE))
from planner import SOURCES, prepare_plan


def checked_execute(out, job, hashes):
    for path, digest in hashes.items():
        assert engine.sha(path) == digest, path
    result = engine.execute(out, job)
    for path, digest in hashes.items():
        assert engine.sha(path) == digest, path
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=24)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    assert 1 <= args.jobs <= 24
    cpus = engine.limit_resources()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=args.resume)
    stop = threading.Event()
    monitor = threading.Thread(target=engine.monitor, args=(out, stop, cpus), daemon=True)
    monitor.start()
    try:
        for path, digest in engine.load(engine.BUILD / 'provenance.json').items():
            assert engine.sha(path) == digest, path
        engine.write(out / 'clock.json', engine.load(engine.BUILD / 'clock.json'))
        hashes = {str(p): engine.sha(p) for p in SOURCES}
        if args.resume and (out / 'prepared.json').exists():
            jobs = engine.load(out / 'prepared.json')
            assert engine.load(out / 'source_plan.json')['source_hashes'] == hashes
        else:
            jobs = prepare_plan(out, engine)
            engine.prepare(out, jobs)
        engine.write(out / 'sweep_provenance.json', hashes)
        print('SWEEP_PLAN', len(engine.load(out / 'source_plan.json')['rows']),
              'logical configurations', len(jobs), 'unique RTL traces', flush=True)
        if args.prepare_only:
            return
        # Run expensive traces early to avoid a long tail. This does not affect
        # simulated timing: each trace is a separate deterministic SoC process.
        jobs = sorted(jobs, key=lambda j: j['work']['scalesim_compute_us'] * j['work']['batch'], reverse=True)
        started, completed, failures = time.monotonic(), 0, []
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            pending = {pool.submit(checked_execute, out, job, hashes): job['name'] for job in jobs}
            for future in as_completed(pending):
                name = pending[future]
                completed += 1
                if future.result() is None:
                    failures.append(name)
                engine.write(out / 'progress.json', dict(completed=completed, total=len(jobs),
                    failed=failures, wall_seconds=time.monotonic() - started, last_case=name))
        engine.write(out / 'completed.json', dict(passed=not failures, unique_traces=len(jobs),
                    logical_configurations=192, matched_pairs=96, failed=failures))
        if failures:
            raise SystemExit(1)
    finally:
        stop.set()
        monitor.join()
    from sweep_report import summarize
    summarize(out)


if __name__ == '__main__':
    main()
