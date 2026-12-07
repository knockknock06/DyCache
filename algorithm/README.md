# DyCache Figure 16(b) artifact

This artifact reproduces the residency-capacity sweep for LongChat-7B-v1.5-32K with Quest. The original run used LongBench GovReport example 4 (zero-based), a 15,034-token Vicuna-formatted prompt, and 2,048 greedy decode steps. Generation continues through EOS to retain the fixed observation window. Quest runs on layers 2–31 with a budget of 256 token slots per head and 16 slots per page.

## Replay the released Quest trace on CPU

The replay uses the shared DyCache CPU environment on Linux x86-64 with Python 3.11 and NumPy 2.2.6. GNU tar and Zstandard (`zstd`) unpack the bundled 2.93 GB trace. Allow approximately 4.0 GiB of additional disk space for the unpacked trace. This workflow runs offline after environment setup. The full replay took about 67 seconds with 12 workers on an AMD EPYC 7763, excluding extraction.

From the DyCache root, activate the shared environment described in the [root README](../README.md#start-here), then run the trace replay.

```sh
cd algorithm
sha256sum -c SHA256SUMS
mkdir -p trace
tar --zstd -xf dycache-fig16b-trace.tar.zst -C trace
python -B run_mha_capacity_sweep.py --replay-only --trace-dir trace \
  --output-dir results --workers 12 --check-reference
```

The run prints `PASS` when the replay reproduces the original per-step aggregate miss and prefetch counts and the complete `capacity_sweep.csv`. The 2,048-slot run also checks 16 layer/head pairs against counts recorded during model inference. Exact replay uses the bundled NumPy pin because equal-score ordering affects residency. A failed reference check exits with a nonzero status.

The new outputs go to `results/`. The successful shared-environment replay is bundled in `reproduced/`, including its [result CSV](reproduced/capacity_sweep.csv), [run summary](reproduced/summary.json), and per-step counts. `reference/` holds the original data used by the verifier.

| Resident capacity (token slots/head) | Miss rate | Conversion / capacity | Conversion (token slots/step/head) |
| ---: | ---: | ---: | ---: |
| 512 | 5.48% | 2.76% | 14.16 |
| 1,024 | 2.15% | 0.54% | 5.51 |
| 1,536 | 1.35% | 0.22% | 3.45 |
| 2,048 | 1.02% | 0.13% | 2.62 |
| 3,072 | 0.78% | 0.06% | 1.99 |
| 4,096 | 0.69% | 0.04% | 1.76 |
| 6,144 | 0.61% | 0.03% | 1.55 |

## Regenerate the trace on GPU

The original generation used FP16 on an NVIDIA A100. It took about 6.4 minutes and reserved about 25 GiB of GPU memory. The command fetches pinned LongChat and LongBench revisions from Hugging Face on first use. Use `--offline` for a populated cache or pass a local model snapshot via `--model` and the LongBench archive via `--data-zip`. Run from `algorithm/` with the DyCache environment activated.

```sh
python -m pip install -r requirements-gpu.txt
python run_mha_capacity_sweep.py --device cuda:0 --trace-dir regenerated-trace \
  --output-dir regenerated-results --workers 12
```

The command records the new trace and replays all seven residency capacities. GPU kernels and tie ordering can affect the regenerated trajectory across environments. The released trace gives the fixed input for exact numerical reproduction with `--check-reference`.

## Quest and conversion accounting

- `quest_attention.py` implements the LongChat MHA path used to produce the original trace. Prefill and the first two layers use native attention. During decode, Quest scores each page from query signs and per-channel key extrema, uses PyTorch `topk` for the attention mask, and exports a separate stable ranking for the predictor. The trace stores both the actual selected pages and the full rankings. Keeping these separate preserves Quest's behavior at score ties.
- `online_page_predictor.py` implements the causal residency policy. Each layer/head instance scores pages from the preceding four rankings using exponential rank decay with `tau=16`. It uses the historical score for prefetch and the current Quest selection for miss handling, with zero warmup, admission size equal to the selection size, and insertion on miss.
- `run_mha_capacity_sweep.py` regenerates the trace, replays independent fixed-capacity caches, and calculates the metrics. During generation the model retains its full physical K/V cache, so every simulated capacity sees the same Quest trajectory. Reported counts describe hidden-to-K/V conversion volume in the residency simulation.

The paper's window is `[32, 2048)` over all 960 Quest layer/head pairs. Miss rate divides missed pages by actual selected pages. Conversion counts sum prefetched and missed pages, including transient miss recovery. The script multiplies by 16 to express the average in token slots per step and head. The capacity-normalized conversion rate divides this count by resident token slots per head.

`reference/` contains the original CSV and aggregate per-step counts. The separate trace archive contains the full `rankings.npy`, actual `selected.npy`, per-step page and selection counts, recorded probe costs, sequence lengths, generated token IDs, and run metadata. The Quest reference implementation is distributed with its MIT notice in `LICENSE`.
