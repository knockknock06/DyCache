# Qwen1.5-7B GPU cache mechanisms

Simplified controlled static-residency mechanisms, not official ALISA/H-Cache/SolidAttention ports or natural policy/quality validation. All layers sparse except Dense+FullKV. ALISA/SolidAttention match Ours maximum batch; remaining methods use actual maximum batch under the same 43.5 GiB allocator cap.

15,360 context tokens; 1,024 sparse budget; 43.5 GiB allocator cap. Three complete-decode repetitions of 16 warm-up + 64 timed steps; prefill excluded. Independent 8/16 profiles are not rescaled to throughput latency.

| Method | BS | Tokens/s | ITL ms | Normalized |
|---|---:|---:|---:|---:|
| alisa | 5 | 60.259 | 82.974 | 0.4822 |
| dense_fullkv | 3 | 51.973 | 57.722 | 0.4159 |
| hcache | 6 | 22.611 | 265.361 | 0.1809 |
| without_rp | 5 | 47.662 | 104.906 | 0.3814 |
| sparse_fullkv | 3 | 93.303 | 32.153 | 0.7466 |
| solidattention | 5 | 38.373 | 130.301 | 0.3071 |
| ours | 5 | 124.970 | 40.010 | 1.0000 |

ALISA requested 12% of cold demand; actual 11.97917% (230/1920 token-layer rows). Real causal replay and CPU-pinned KV DMA; no hidden backup.

Ours restores 60 hidden rows per sequence/layer for MHA, 30 CSKV-50% latent rows for GQA. GQA Down processes only current batch rows; Up packs restoration rows. H-Cache keeps full hidden states in HBM and separately projects the selected per-head page union; its Python union/packing is included. w/o RP restores 922 rows. Dense attends the complete growing history in every layer. SolidAttention-style uses actual prefill KV, CPU pinned DRAM, previous-selection prediction (~80% dynamic overlap), complete prediction DMA and correction; predefined selection, not an official port.

Operand checks use independent historical full-prefill KV in every layer. They do not establish model accuracy, original/CSKV quality equivalence, or natural-policy speedups. Quest static residency and forced misses are controlled; Solid uses a separate prescribed trace. Solid attends 1,024 historical tokens plus current; other sparse methods use 63 full pages plus the current partial page.

Factor provenance: {}
