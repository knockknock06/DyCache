# Mistral-7B GPU cache mechanisms

Simplified controlled static-residency mechanisms, not official ALISA/H-Cache/SolidAttention ports or natural policy/quality validation. All layers sparse except Dense+FullKV. ALISA/SolidAttention match Ours maximum batch; remaining methods use actual maximum batch under the same 43.5 GiB allocator cap.

15,360 context tokens; 1,024 sparse budget; 43.5 GiB allocator cap. Three complete-decode repetitions of 16 warm-up + 64 timed steps; prefill excluded. Independent 8/16 profiles are not rescaled to throughput latency.

| Method | BS | Tokens/s | ITL ms | Normalized |
|---|---:|---:|---:|---:|
| alisa | 24 | 264.961 | 90.580 | 0.6910 |
| dense_fullkv | 14 | 218.263 | 64.143 | 0.5692 |
| hcache | 7 | 43.030 | 162.679 | 0.1122 |
| without_rp | 24 | 275.262 | 87.190 | 0.7179 |
| sparse_fullkv | 14 | 306.835 | 45.627 | 0.8002 |
| solidattention | 24 | 133.186 | 180.199 | 0.3473 |
| ours | 24 | 383.441 | 62.591 | 1.0000 |

ALISA requested 6.25% of cold demand; actual 6.25000% (60/960 token-layer rows). Real causal replay and CPU-pinned KV DMA; no hidden backup.

Ours restores 60 hidden rows per sequence/layer for MHA, 30 CSKV-50% latent rows for GQA. GQA Down processes only current batch rows; Up packs restoration rows. H-Cache keeps full hidden states in HBM and separately projects the selected per-head page union; its Python union/packing is included. w/o RP restores 922 rows. Dense attends the complete growing history in every layer. SolidAttention-style uses actual prefill KV, CPU pinned DRAM, previous-selection prediction (~80% dynamic overlap), complete prediction DMA and correction; predefined selection, not an official port.

Operand checks use independent historical full-prefill KV in every layer. They do not establish model accuracy, original/CSKV quality equivalence, or natural-policy speedups. Quest static residency and forced misses are controlled; Solid uses a separate prescribed trace. Solid attends 1,024 historical tokens plus current; other sparse methods use 63 full pages plus the current partial page.

Factor provenance: {"k": {"path": "/home/bz132/Quest/results/lowrank_eval/paper_compression_20261005/cskv/checkpoints/Mistral-7B-Instruct-v0.2/density_k_0.5_v_0.5_quant_k_16_v_16_asvd_window_0__k.ckpt", "sha256": "56c91ed0e55e5ff87bf3fa2fae0733767f33b4ced6b63a1c5de6af1b114abcac", "method": "trained CSKV-50% checkpoint, no exact recent window"}, "v": {"path": "/home/bz132/Quest/results/lowrank_eval/paper_compression_20261005/cskv/checkpoints/Mistral-7B-Instruct-v0.2/density_k_0.5_v_0.5_quant_k_16_v_16_asvd_window_0__v.ckpt", "sha256": "ffb418a257fca4c20b5e15280a37c3c451853e01dc69b058dcc7b7700f1ffe86", "method": "trained CSKV-50% checkpoint, no exact recent window"}}
