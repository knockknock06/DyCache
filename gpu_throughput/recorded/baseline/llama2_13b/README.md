# Llama2-13B GPU cache mechanisms

Simplified controlled static-residency mechanisms, not official ALISA/H-Cache/SolidAttention ports or natural policy/quality validation. All layers sparse except Dense+FullKV. ALISA/SolidAttention match Ours maximum batch; remaining methods use actual maximum batch under the same 43.5 GiB allocator cap.

15,360 context tokens; 1,024 sparse budget; 43.5 GiB allocator cap. Three complete-decode repetitions of 16 warm-up + 64 timed steps; prefill excluded. Independent 8/16 profiles are not rescaled to throughput latency.

| Method | BS | Tokens/s | ITL ms | Normalized |
|---|---:|---:|---:|---:|
| alisa | 2 | 22.197 | 90.104 | 0.5785 |
| dense_fullkv | 1 | 17.555 | 56.965 | 0.4576 |
| hcache | 2 | 12.209 | 163.814 | 0.3182 |
| without_rp | 2 | 21.119 | 94.703 | 0.5504 |
| sparse_fullkv | 1 | 23.155 | 43.188 | 0.6035 |
| solidattention | 2 | 24.392 | 81.994 | 0.6358 |
| ours | 2 | 38.366 | 52.129 | 1.0000 |

ALISA requested 12% of cold demand; actual 12.00000% (288/2400 token-layer rows). Real causal replay and CPU-pinned KV DMA; no hidden backup.

Ours restores 60 hidden rows per sequence/layer for MHA, 30 CSKV-50% latent rows for GQA. GQA Down processes only current batch rows; Up packs restoration rows. H-Cache keeps full hidden states in HBM and separately projects the selected per-head page union; its Python union/packing is included. w/o RP restores 922 rows. Dense attends the complete growing history in every layer. SolidAttention-style uses actual prefill KV, CPU pinned DRAM, previous-selection prediction (~80% dynamic overlap), complete prediction DMA and correction; predefined selection, not an official port.

Operand checks use independent historical full-prefill KV in every layer. They do not establish model accuracy, original/CSKV quality equivalence, or natural-policy speedups. Quest static residency and forced misses are controlled; Solid uses a separate prescribed trace. Solid attends 1,024 historical tokens plus current; other sparse methods use 63 full pages plus the current partial page.

Factor provenance: {}
