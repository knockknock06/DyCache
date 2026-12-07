"""Generate ONE real MHA Quest trajectory, then replay fixed residency capacities.

Full rankings and actual selections are retained for EVERY Quest layer/head.
Residency does not affect model attention or tokens: all capacities consequently
share exactly the same demand. Fixed-token selection and fixed-rate selection
are explicitly distinguished; only the latter changes K as the context grows.
"""
import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
import zipfile

if __name__ == '__main__':
    # Use the reference NumPy sorting dispatch before importing NumPy.
    disabled = os.environ.get('NPY_DISABLE_CPU_FEATURES', '')
    os.environ['NPY_DISABLE_CPU_FEATURES'] = (
        f'{disabled} AVX512F AVX512CD AVX512_KNL AVX512_KNM '
        'AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR'
    ).strip()

import numpy as np

from online_page_predictor import OnlinePagePredictor
from quest_attention import install_quest, quest_selection_pages

ROOT = Path(__file__).resolve().parent
MODEL = 'lmsys/longchat-7b-v1.5-32k'
MODEL_REVISION = '389eea141540fe7d2c314eacdfe980ae1415c6c0'
DATA_REVISION = '5e628be450b7e67fb7ae6e201bd6d8f7056f7672'
VICUNA_SYSTEM = ('A chat between a curious user and an artificial intelligence assistant. '
                 "The assistant gives helpful, detailed, and polite answers to the user's questions.")
GOV_REPORT_PROMPT = ('You are given a report by a government agency. Write a one-page summary of the report.\n\n'
                     'Report:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:')
SENTINEL = 65535


class FullRankRecorder:
    def __init__(self, directory, layers, heads, steps, max_pages, max_selected, budget, page_size, ratio):
        self.steps, self.heads, self.layers = steps, heads, layers
        self.max_pages, self.budget, self.page_size, self.ratio = max_pages, budget, page_size, ratio
        self.per_head = {}
        self.ranks = np.lib.format.open_memmap(directory / 'rankings.npy', mode='w+', dtype=np.uint16,
                                              shape=(layers * heads, steps, max_pages))
        self.selected = np.lib.format.open_memmap(directory / 'selected.npy', mode='w+', dtype=np.uint16,
                                                 shape=(layers * heads, steps, max_selected))
        self.ranks[:] = SENTINEL
        self.selected[:] = SENTINEL
        self.page_counts = np.zeros(steps, np.int32)
        self.selection_counts = np.zeros(steps, np.int32)
        self.coverage = np.zeros((layers, steps), bool)
        # Independent online replay checks the later offline computation at 2K.
        self.probes = {(l, h): OnlinePagePredictor(warmup=0, cap_ratio=0, cap_floor=128,
                                                 max_pages=max_pages)
                       for l in (2, 10, 20, 31) for h in (0, 8, 16, 24)
                       if l < layers + 2 and h < heads}
        self.probe_keys = list(self.probes)
        self.probe_costs = np.zeros((len(self.probes), steps, 2), np.uint16)
        self.previous = {}

    def observe(self, layer, ranked, selected, num_pages, step):
        index = layer - 2
        if not 0 <= index < self.layers or not 0 <= step < self.steps or num_pages > self.max_pages:
            raise ValueError('Trace envelope exceeded')
        if self.coverage[index, step] or ranked.shape != (self.heads, num_pages) or selected.shape != ranked.shape:
            raise ValueError('Duplicate or incomplete head observation')
        k = quest_selection_pages(num_pages, self.budget, self.page_size, self.ratio)
        if not np.all(selected.sum(axis=1) == k):
            raise ValueError('Actual MHA demand differs from selector configuration')
        if self.page_counts[step] and (self.page_counts[step] != num_pages or self.selection_counts[step] != k):
            raise ValueError('Layers disagree about context/selection counts')
        self.page_counts[step], self.selection_counts[step] = num_pages, k
        self.coverage[index, step] = True
        for h in range(self.heads):
            pair = index * self.heads + h
            actual = np.flatnonzero(selected[h]).astype(np.int32)
            self.ranks[pair, step, :num_pages] = ranked[h]
            self.selected[pair, step, :k] = actual
            key = (layer, h)
            self.per_head[key] = {'steps': step + 1}
            if key in self.probes:
                pred = self.probes[key]
                if step:
                    pred.observe_prev_ranking(self.previous[key])
                prefetched = pred.begin_step(num_pages, k)
                missed = pred.end_step(actual)
                self.probe_costs[self.probe_keys.index(key), step] = len(missed), len(prefetched)
                self.previous[key] = ranked[h].copy()


def generate(args):
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    directory = args.trace_dir
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError('Use a new trace directory, or --replay-only for a completed trace')
    torch.manual_seed(42)
    torch.cuda.set_device(args.device)
    torch.cuda.reset_peak_memory_stats(args.device)
    revision = MODEL_REVISION if args.model == MODEL else None
    model_source = dict(revision=revision, local_files_only=args.offline)
    tokenizer = AutoTokenizer.from_pretrained(args.model, **model_source)
    data_zip = args.data_zip or hf_hub_download('THUDM/LongBench', 'data.zip', repo_type='dataset',
        revision=DATA_REVISION, local_files_only=args.offline)
    with zipfile.ZipFile(data_zip) as archive:
        rows = archive.read('data/gov_report.jsonl').decode().splitlines()
    sample = json.loads(rows[args.sample_index])
    prompt = f'{VICUNA_SYSTEM} USER: {GOV_REPORT_PROMPT.format(**sample)} ASSISTANT:'
    ids = tokenizer(prompt, return_tensors='pt', add_special_tokens=True).input_ids.to(args.device)
    prompt_tokens = ids.shape[-1]
    max_pages = math.ceil((prompt_tokens + args.steps) / args.page_size)
    initial_pages = math.ceil((prompt_tokens + 1) / args.page_size)
    if max_pages >= SENTINEL or max(args.capacities) // args.page_size > initial_pages:
        raise ValueError('Trace datatype or initial resident capacity is invalid')
    ratio = (args.selection_ratio if args.selection_ratio is not None else
             args.budget // args.page_size / initial_pages) if args.selection_mode == 'ratio' else None
    k_max = quest_selection_pages(max_pages, args.budget, args.page_size, ratio)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16,
                attn_implementation='sdpa', **model_source).to(args.device).eval()
    heads = model.config.num_attention_heads
    if heads != model.config.num_key_value_heads or heads != 32 or model.config.num_hidden_layers != 32:
        raise ValueError('This experiment specifically requires the 32-layer LongChat MHA model')
    recorder = FullRankRecorder(directory, 30, heads, args.steps, max_pages, k_max,
                                args.budget, args.page_size, ratio)
    if install_quest(model, recorder, args.budget, args.page_size, 2, selection_ratio=ratio) != 30:
        raise ValueError('Expected 30 Quest layers')
    start = time.monotonic()
    print(f'START gov_report_{args.sample_index} prompt={prompt_tokens} mode={args.selection_mode} '
          f'budget={args.budget} ratio={ratio} max_pages={max_pages}', flush=True)
    eos_ids = model.generation_config.eos_token_id
    eos = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
    eos.add(tokenizer.eos_token_id)
    tokens, first_eos = [], None
    seq_lens = np.zeros(args.steps, np.int32)
    with torch.inference_mode():
        output = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        cache = output.past_key_values
        token = output.logits[:, -1:].argmax(dim=-1)
        for step in range(args.steps):
            value = int(token.item())
            if value in eos and first_eos is None:
                first_eos = step
            tokens.append(value)
            output = model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = output.past_key_values
            seq_lens[step] = cache.get_seq_length()
            token = output.logits[:, -1:].argmax(dim=-1)
            if (step + 1) % 64 == 0:
                print(f'decode={step+1}/{args.steps} pages={recorder.page_counts[step]} '
                      f'selected_tokens={recorder.selection_counts[step]*args.page_size}', flush=True)
    if not recorder.coverage.all() or not np.array_equal(seq_lens, prompt_tokens + np.arange(1, args.steps+1)):
        raise ValueError('Incomplete trajectory')
    if not np.array_equal(recorder.page_counts, (seq_lens + args.page_size - 1) // args.page_size):
        raise ValueError('Recorded page count differs from actual KV length')
    recorder.ranks.flush()
    recorder.selected.flush()
    np.save(directory / 'page_counts.npy', recorder.page_counts)
    np.save(directory / 'selection_counts.npy', recorder.selection_counts)
    np.save(directory / 'seq_lens.npy', seq_lens)
    np.save(directory / 'probe_costs.npy', recorder.probe_costs)
    (directory / 'generated_tokens.json').write_text(json.dumps(tokens))
    (directory / 'generated_text.txt').write_text(tokenizer.decode(tokens, skip_special_tokens=False))
    metadata = dict(model=args.model, dataset='LongBench/gov_report', sample_index=args.sample_index,
                    prompt_tokens=prompt_tokens, prompt_format='vicuna_v1.1',
                    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    context_sha256=hashlib.sha256(sample['context'].encode()).hexdigest(),
                    seed=42, dtype='float16', decode_steps=args.steps, first_eos_step=first_eos,
                    protocol='forced fixed-length decode; EOS recorded, not modified or stopped',
                    selection_mode=args.selection_mode, selection_ratio=ratio,
                    quest_budget_tokens=args.budget if ratio is None else None,
                    ratio_anchor_budget_tokens=args.budget if ratio is not None else None,
                    page_size=args.page_size, quest_layers=30, heads=heads,
                    layer_head_pairs=30*heads, max_pages=max_pages,
                    requested_capacities_tokens=args.capacities, warmup=0, exclude_steps=args.exclude_steps,
                    full_kv_retained_physically=True, probe_capacity_tokens=2048,
                    probe_pairs=recorder.probe_keys, runtime_seconds=time.monotonic()-start,
                    gpu_peak_allocated_mib=torch.cuda.max_memory_allocated(args.device)/2**20,
                    gpu_peak_reserved_mib=torch.cuda.max_memory_reserved(args.device)/2**20)
    (directory / 'trace_complete.json').write_text(json.dumps(metadata, indent=2))
    print('TRACE DONE', flush=True)
    del model, cache, output, recorder
    with torch.cuda.device(args.device):
        torch.cuda.empty_cache()


def replay_pair(rankings, selections, page_counts, selection_counts, capacities_pages):
    """Replay each capacity independently, using only previous rankings to predict."""
    steps, max_pages = rankings.shape
    predictors = [OnlinePagePredictor(warmup=0, cap_ratio=0, cap_floor=c, max_pages=max_pages)
                  for c in capacities_pages]
    costs = np.zeros((len(predictors), steps, 2), np.uint16)
    for t, pages in enumerate(page_counts):
        k = int(selection_counts[t])
        rank = rankings[t, :pages]
        actual = selections[t, :k]
        if (not np.array_equal(np.sort(rank), np.arange(pages))
                or not np.all(rankings[t, pages:] == SENTINEL)
                or len(np.unique(actual)) != k or np.any(actual >= pages)
                or not np.all(selections[t, k:] == SENTINEL)):
            raise ValueError('Malformed full-ranking/selection trace')
        for i, pred in enumerate(predictors):
            if t:
                pred.observe_prev_ranking(rankings[t-1, :page_counts[t-1]])
            prefetched = pred.begin_step(int(pages), k)
            missed = pred.end_step(actual)
            if pred.cap != capacities_pages[i] or pred.resident.sum() > pred.cap or len(missed) < max(k-pred.cap, 0):
                raise ValueError('Fixed capacity or unavoidable miss bound violated')
            costs[i, t] = len(missed), len(prefetched)
    return costs


def replay_chunk(job):
    directory, pairs, capacities = job
    directory = Path(directory)
    rankings = np.load(directory / 'rankings.npy', mmap_mode='r')
    selected = np.load(directory / 'selected.npy', mmap_mode='r')
    pages = np.load(directory / 'page_counts.npy')
    k = np.load(directory / 'selection_counts.npy')
    metadata = json.loads((directory / 'trace_complete.json').read_text())
    page_size, heads = metadata['page_size'], metadata['heads']
    total = np.zeros((len(capacities), len(pages), 2), np.int64)
    probes = {((l-2)*heads+h): i for i, (l, h) in enumerate(metadata['probe_pairs'])}
    reference = np.load(directory / 'probe_costs.npy')
    for pair in pairs:
        costs = replay_pair(rankings[pair], selected[pair], pages, k, [c//page_size for c in capacities])
        if pair in probes and 2048 in capacities:
            if not np.array_equal(costs[capacities.index(2048)], reference[probes[pair]]):
                raise ValueError('Offline replay differs from independent online probe')
        total += costs
    return total


def window_metrics(costs, k, pages, capacity_tokens, page_size, pairs, start, end):
    if end <= start:
        return None
    miss, prefetch = costs[start:end].sum(axis=0).astype(float)
    denominator = pairs * (end-start)
    selected = int(k[start:end].sum()) * pairs
    floor = int(np.maximum(k[start:end].astype(np.int64)-capacity_tokens//page_size, 0).sum()) * pairs
    return dict(start_step=start, end_step=end, measured_steps=end-start,
                miss_pages_per_step_head=miss/denominator,
                prefetch_pages_per_step_head=prefetch/denominator,
                conversion_pages_per_step_head=(miss+prefetch)/denominator,
                miss_tokens_per_step_head=miss*page_size/denominator,
                prefetch_tokens_per_step_head=prefetch*page_size/denominator,
                conversion_tokens_per_step_head=(miss+prefetch)*page_size/denominator,
                selected_tokens_per_step_head=selected*page_size/denominator,
                miss_rate_pct=100*miss/selected,
                conversion_fraction_capacity_pct=100*(miss+prefetch)*page_size/denominator/capacity_tokens,
                unavoidable_miss_lower_bound_tokens_per_step_head=floor*page_size/denominator,
                mean_page_retention_pct=float(100*np.mean(k[start:end]/pages[start:end])))


def replay(args):
    directory = args.trace_dir
    metadata = json.loads((directory / 'trace_complete.json').read_text())
    page_size = metadata['page_size']
    pages, k = (np.load(directory / name) for name in ('page_counts.npy', 'selection_counts.npy'))
    if max(args.capacities)//page_size > int(pages[0]):
        raise ValueError('A scanned capacity exceeds the initial context')
    pairs, steps = metadata['layer_head_pairs'], metadata['decode_steps']
    exclude = metadata['exclude_steps']
    end_eos = metadata['first_eos_step'] if metadata['first_eos_step'] is not None else steps
    chunks = [list(map(int, chunk)) for chunk in np.array_split(np.arange(pairs), min(pairs, args.workers*4)) if len(chunk)]
    total = np.zeros((len(args.capacities), steps, 2), np.int64)
    print(f'REPLAY pairs={pairs} steps={steps} capacities={args.capacities} workers={args.workers}', flush=True)
    # fork workers share imports read-only; ranks are mmap, not pickled/copy-on-write.
    with mp.get_context('fork').Pool(args.workers) as pool:
        for done, partial in enumerate(pool.imap_unordered(replay_chunk,
                         [(str(directory), chunk, args.capacities) for chunk in chunks]), 1):
            total += partial
            print(f'REPLAY chunk={done}/{len(chunks)}', flush=True)
    results = []
    for i, capacity in enumerate(args.capacities):
        windows = {name: window_metrics(total[i], k, pages, capacity, page_size, pairs, start, end)
                   for name, start, end in [('all_steps', 0, steps), ('after32', exclude, steps),
                                            ('pre_eos', 0, end_eos), ('pre_eos_after32', exclude, end_eos)]}
        results.append(dict(capacity_tokens_per_head=capacity, capacity_pages=capacity//page_size,
                            windows=windows))
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / 'aggregate_replay_costs.npy', total)
    rows = [dict(capacity_tokens_per_head=r['capacity_tokens_per_head'], **r['windows']['after32']) for r in results]
    csv_path = output / 'capacity_sweep.csv'
    with csv_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(trace=metadata, scanned_capacities_tokens=args.capacities,
                   capacity_basis='fixed per-layer physical-KV-head capacity throughout decode',
                   predictor='unchanged OnlinePagePredictor W4/tau16, warmup0, admission=K, miss-insert',
                   conversion_definition='prefetch + miss, page-slot tokens, not latency measurements',
                   causal_full_head_replay_verified=True,
                   online_probe_verified=2048 in args.capacities, results=results)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    if args.check_reference:
        expected = np.load(ROOT / 'reference' / 'aggregate_replay_costs.npy')
        np.testing.assert_array_equal(total, expected, err_msg='Per-step counts differ from the original run')
        if csv_path.read_bytes() != (ROOT / 'reference' / 'capacity_sweep.csv').read_bytes():
            raise ValueError('Capacity sweep CSV differs from the original run')
        print('PASS: per-step counts and CSV match the original Figure 16(b) results.', flush=True)
    print(f'DONE: wrote {csv_path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=MODEL, help='Hugging Face model ID or local snapshot directory')
    parser.add_argument('--data-zip', type=Path, help='Use a local LongBench data.zip')
    parser.add_argument('--offline', action='store_true', help='Use local or already cached model and dataset files')
    parser.add_argument('--sample-index', type=int, default=4)
    parser.add_argument('--steps', type=int, default=2048)
    parser.add_argument('--budget', type=int, default=256)
    parser.add_argument('--selection-mode', choices=('fixed', 'ratio'), default='fixed')
    parser.add_argument('--selection-ratio', type=float)
    parser.add_argument('--page-size', type=int, default=16)
    parser.add_argument('--capacities', type=lambda s: [int(x) for x in s.split(',')],
                        default=[512, 1024, 1536, 2048, 3072, 4096, 6144])
    parser.add_argument('--exclude-steps', type=int, default=32)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--trace-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--replay-only', action='store_true')
    parser.add_argument('--check-reference', action='store_true',
                        help='Compare the replay counts and CSV to the published Figure 16(b) run')
    args = parser.parse_args()
    if args.steps <= args.exclude_steps or args.exclude_steps < 0 or args.workers < 1:
        parser.error('Invalid decode window/worker count')
    if args.page_size != 16 or args.budget < 48 or args.budget % args.page_size:
        parser.error('Use 16-token pages and a whole-page budget >=48')
    if len(set(args.capacities)) != len(args.capacities) or any(c<=0 or c%args.page_size for c in args.capacities):
        parser.error('Capacities must be distinct positive whole-page token counts')
    if args.selection_ratio is not None and (args.selection_mode != 'ratio' or not 0<args.selection_ratio<=1):
        parser.error('--selection-ratio requires ratio mode and a value in (0,1]')
    if not args.replay_only:
        generate(args)
    replay(args)


if __name__ == '__main__':
    main()
