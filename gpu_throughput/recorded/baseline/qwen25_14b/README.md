# Qwen2.5-14B GPU cache mechanisms

Simplified controlled static-residency mechanisms, not official ALISA/H-Cache/SolidAttention ports or natural policy/quality validation. All layers sparse except Dense+FullKV. ALISA/SolidAttention match Ours maximum batch; remaining methods use actual maximum batch under the same 43.5 GiB allocator cap.

15,360 context tokens; 1,024 sparse budget; 43.5 GiB allocator cap. Three complete-decode repetitions of 16 warm-up + 64 timed steps; prefill excluded. Independent 8/16 profiles are not rescaled to throughput latency.

| Method | BS | Tokens/s | ITL ms | Normalized |
|---|---:|---:|---:|---:|
| alisa | 8 | 73.245 | 109.222 | 0.6456 |
| dense_fullkv | 4 | 63.251 | 63.240 | 0.5575 |
| hcache | 1 | 11.894 | 84.074 | 0.1048 |
| without_rp | 8 | 95.556 | 83.720 | 0.8423 |
| sparse_fullkv | 4 | 66.595 | 60.064 | 0.5870 |
| solidattention | 8 | 79.843 | 100.197 | 0.7038 |
| ours | 8 | 113.453 | 70.514 | 1.0000 |

ALISA requested 6.25% of cold demand; actual 6.25000% (90/1440 token-layer rows). Real causal replay and CPU-pinned KV DMA; no hidden backup.

Ours restores 60 hidden rows per sequence/layer for MHA, 30 CSKV-50% latent rows for GQA. GQA Down processes only current batch rows; Up packs restoration rows. H-Cache keeps full hidden states in HBM and separately projects the selected per-head page union; its Python union/packing is included. w/o RP restores 922 rows. Dense attends the complete growing history in every layer. SolidAttention-style uses actual prefill KV, CPU pinned DRAM, previous-selection prediction (~80% dynamic overlap), complete prediction DMA and correction; predefined selection, not an official port.

Operand checks use independent historical full-prefill KV in every layer. They do not establish model accuracy, original/CSKV quality equivalence, or natural-policy speedups. Quest static residency and forced misses are controlled; Solid uses a separate prescribed trace. Solid attends 1,024 historical tokens plus current; other sparse methods use 63 full pages plus the current partial page.

Factor provenance: {"k": {"path": "/home/bz132/HPCA27_rebuttal/experiments/gpu_e2e/results/multimodel_baselines/factors/qwen25_14b/cskv50_init_k.pt", "sha256": "e0cb802d5498d6a5d48f4abf62c4f5d535a40a63a3f9c6cde500fd45168c64e1", "method": "official CSKV init_svd at 50% rank; initialization only, not trained/accuracy validated", "initializer_source": "/home/bz132/Quest/third_party/CSKV/cskv_src/utils/training_utils.py", "initializer_sha256": "0cb12243b42f4d1295093cdeb755d47f309b398cc2096df1b585542f04639ebf"}, "v": {"path": "/home/bz132/HPCA27_rebuttal/experiments/gpu_e2e/results/multimodel_baselines/factors/qwen25_14b/cskv50_init_v.pt", "sha256": "72993bace3e7611b22018399dc762f6ad8e4ef17b96dede4fe306f616349de74", "method": "official CSKV init_svd at 50% rank; initialization only, not trained/accuracy validated", "initializer_source": "/home/bz132/Quest/third_party/CSKV/cskv_src/utils/training_utils.py", "initializer_sha256": "0cb12243b42f4d1295093cdeb755d47f309b398cc2096df1b585542f04639ebf"}}
