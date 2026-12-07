# Llama3.1-8B GPU cache mechanisms

Simplified controlled static-residency mechanisms, not official ALISA/H-Cache/SolidAttention ports or natural policy/quality validation. All layers sparse except Dense+FullKV. ALISA/SolidAttention match Ours maximum batch; remaining methods use actual maximum batch under the same 43.5 GiB allocator cap.

15,360 context tokens; 1,024 sparse budget; 43.5 GiB allocator cap. Three complete-decode repetitions of 16 warm-up + 64 timed steps; prefill excluded. Independent 8/16 profiles are not rescaled to throughput latency.

| Method | BS | Tokens/s | ITL ms | Normalized |
|---|---:|---:|---:|---:|
| alisa | 23 | 260.851 | 88.173 | 0.6991 |
| dense_fullkv | 14 | 214.514 | 65.264 | 0.5749 |
| hcache | 6 | 41.070 | 146.091 | 0.1101 |
| without_rp | 23 | 269.221 | 85.432 | 0.7215 |
| sparse_fullkv | 13 | 287.988 | 45.141 | 0.7718 |
| solidattention | 23 | 132.740 | 173.271 | 0.3557 |
| ours | 23 | 373.134 | 61.640 | 1.0000 |

ALISA requested 6.25% of cold demand; actual 6.25000% (60/960 token-layer rows). Real causal replay and CPU-pinned KV DMA; no hidden backup.

Ours restores 60 hidden rows per sequence/layer for MHA, 30 CSKV-50% latent rows for GQA. GQA Down processes only current batch rows; Up packs restoration rows. H-Cache keeps full hidden states in HBM and separately projects the selected per-head page union; its Python union/packing is included. w/o RP restores 922 rows. Dense attends the complete growing history in every layer. SolidAttention-style uses actual prefill KV, CPU pinned DRAM, previous-selection prediction (~80% dynamic overlap), complete prediction DMA and correction; predefined selection, not an official port.

Operand checks use independent historical full-prefill KV in every layer. They do not establish model accuracy, original/CSKV quality equivalence, or natural-policy speedups. Quest static residency and forced misses are controlled; Solid uses a separate prescribed trace. Solid attends 1,024 historical tokens plus current; other sparse methods use 63 full pages plus the current partial page.

Factor provenance: {"k": {"path": "/home/bz132/Quest/results/lowrank_eval/llama31_cskv_20261006/checkpoints/Llama-3.1-8B-Instruct/density_k_0.5_v_0.5_quant_k_16_v_16_asvd_window_0__k.ckpt", "sha256": "dbb94e184ac03ad0fb25cbb416e74887f47647624d4b65024852a81bb809a76f", "method": "trained CSKV-50% checkpoint, no exact recent window"}, "v": {"path": "/home/bz132/Quest/results/lowrank_eval/llama31_cskv_20261006/checkpoints/Llama-3.1-8B-Instruct/density_k_0.5_v_0.5_quant_k_16_v_16_asvd_window_0__v.ckpt", "sha256": "b7e8cc86faf41b65aedcc846bad0c467c0c7ccd320d1945f209d5b01882cd35e", "method": "trained CSKV-50% checkpoint, no exact recent window"}}
