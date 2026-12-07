# Quest residency sweep (Fig. 16(b))

The sweep uses LongChat-7B-v1.5-32K, LongBench GovReport sample 4 (zero-based), and 2,048 decode steps. Quest uses 256 token slots per head and 16 slots per page.

## Replay the trace on CPU

Prepare the archive and activate the [shared environment](../README.md#setup) from the DyCache root. Allow 4 GiB for the extracted trace.

```bash
cd algorithm
sha256sum -c SHA256SUMS
mkdir -p trace
zstd -dc dycache-fig16b-trace.tar.zst | tar -xf - -C trace
python -B run_mha_capacity_sweep.py --replay-only --trace-dir trace \
  --output-dir results --check-reference
```

The replay takes about one minute with 12 workers. It prints `PASS` after verifying the per-step miss and prefetch counts and `results/capacity_sweep.csv`. Miss rate falls from **5.48%** at 512 resident token slots per head to **0.61%** at 6,144 slots. [Reference CSV](reference/capacity_sweep.csv)

The sweep selects the reference NumPy sorting path for equal page scores on AVX-512 hosts.

The paper aggregates steps 32 through 2,047 over 960 layer/head pairs. Miss rate divides missed pages by selected pages. Conversion volume counts prefetched and missed pages, expressed in token slots per step and head. The normalized conversion rate divides this volume by resident capacity.

## Regenerate the trace on GPU

From `algorithm/`, use the shared environment and an NVIDIA A100 with about 25 GiB of available GPU memory. Setup downloads the pinned model and dataset from Hugging Face.

```bash
python -m pip install -r requirements-gpu.txt
python -B run_mha_capacity_sweep.py --device cuda:0 --trace-dir regenerated-trace \
  --output-dir regenerated-results
```

Use `--offline` with a populated cache, or pass `--model` and `--data-zip` for local inputs. Exact reference checks use the bundled trace because GPU tie ordering can vary.
