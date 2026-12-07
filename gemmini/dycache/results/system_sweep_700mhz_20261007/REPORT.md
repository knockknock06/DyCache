# 700 MHz multi-model and decode-step system overhead sweep

Same 16×16 BF16/FP32 Gemmini/Rocket RTL, logical 64/256/256 KiB buffers, physical 512/256 KiB SP/accumulator,
single-channel DDR4-2666, 21.333 GB/s DMA admission and 32 outstanding requests as the prior 2.0673% batch-4 anchor.
Cold hidden states are device-resident. No host transfers are introduced in this matched DyCache/Sparse sweep.

192 logical configurations / 96 pairs / 176 unique RTL executions. Batches: 1, 2, 4, 8. Budgets: 1024, 2048.
Model family: five paper MHA models at source context 15000; decode family: Llama2-7B at all seven source checkpoints.
The two source sweep families are kept separate, not expanded into an invented model×checkpoint Cartesian product.
The user fixes batch; this does not reproduce the paper’s capacity-selected throughput. Original 48-GB feasibility is recorded.
Qwen1.5-7B and Llama2-7B have identical supplied/scaled shapes and share deterministic operator replays.

## Geometric means

`total = exp(mean(log(T_DyCache / T_Sparse))) - 1`
`added system = exp(mean(log(1 + (S_DyCache - S_Sparse) / T_Sparse))) - 1`, where `S = T - inclusive GEMM`.
Each logical cell has equal weight; the overall combines 40 model-family and 56 decode-family pairs.

| Group | Pairs | Added system % | Total overhead % | Total min % | Total max % |
|---|---:|---:|---:|---:|---:|
| all | 96 | 0.6721 | 0.9756 | -0.4890 | 2.3609 |
| family=decode | 56 | 0.5747 | 0.8390 | -0.4890 | 2.2327 |
| family=models | 40 | 0.8087 | 1.1671 | 0.2794 | 2.3609 |
| model=Llama2-13B | 8 | 0.6834 | 1.0564 | 0.5568 | 2.0806 |
| model=Llama2-7B | 64 | 0.6199 | 0.9010 | -0.4890 | 2.3609 |
| model=OPT-6.7B | 8 | 0.8054 | 1.1196 | 0.5969 | 2.0678 |
| model=Qwen1.5-14B | 8 | 0.6810 | 0.9882 | 0.2794 | 1.9363 |
| model=Qwen1.5-7B | 8 | 0.9369 | 1.3359 | 0.6497 | 2.3609 |
| source_budget=1024 | 48 | 0.8444 | 1.2671 | 0.2794 | 2.3609 |
| source_budget=2048 | 48 | 0.5001 | 0.6849 | -0.4890 | 1.5019 |
| batch=1 | 24 | 0.4007 | 0.6315 | -0.4890 | 1.3733 |
| batch=2 | 24 | 0.6031 | 0.8065 | 0.2850 | 1.3833 |
| batch=4 | 24 | 0.6489 | 0.9816 | -0.0028 | 2.0673 |
| batch=8 | 24 | 1.0368 | 1.4848 | 0.1465 | 2.3609 |
| family=models,budget=1024 | 20 | 0.8955 | 1.3593 | 0.2794 | 2.3609 |
| family=models,budget=2048 | 20 | 0.7219 | 0.9753 | 0.5442 | 1.5019 |
| family=models,batch=1 | 10 | 0.3973 | 0.7087 | 0.2794 | 0.9197 |
| family=models,batch=2 | 10 | 0.7786 | 0.9832 | 0.5794 | 1.3833 |
| family=models,batch=4 | 10 | 0.8365 | 1.2079 | 0.5969 | 1.9071 |
| family=models,batch=8 | 10 | 1.2240 | 1.7717 | 1.1884 | 2.3609 |
| family=decode,budget=1024 | 28 | 0.8080 | 1.2013 | 0.5350 | 2.2327 |
| family=decode,budget=2048 | 28 | 0.3419 | 0.4780 | -0.4890 | 1.2024 |
| family=decode,batch=1 | 14 | 0.4031 | 0.5764 | -0.4890 | 1.3733 |
| family=decode,batch=2 | 14 | 0.4780 | 0.6805 | 0.2850 | 1.0637 |
| family=decode,batch=4 | 14 | 0.5151 | 0.8202 | -0.0028 | 2.0673 |
| family=decode,batch=8 | 14 | 0.9033 | 1.2804 | 0.1465 | 2.2327 |
| decode_step=512 | 8 | 0.8355 | 1.1363 | 0.2850 | 2.1783 |
| family=decode,budget=1024,decode_step=512 | 4 | 0.9783 | 1.5507 | 0.9000 | 2.1783 |
| family=decode,budget=2048,decode_step=512 | 4 | 0.6929 | 0.7237 | 0.2850 | 1.2024 |
| decode_step=1024 | 8 | 0.5943 | 0.8442 | 0.0114 | 2.0501 |
| family=decode,budget=1024,decode_step=1024 | 4 | 0.7787 | 1.2506 | 0.7159 | 2.0501 |
| family=decode,budget=2048,decode_step=1024 | 4 | 0.4102 | 0.4394 | 0.0114 | 0.8286 |
| decode_step=2048 | 8 | 0.6052 | 0.8271 | -0.1515 | 2.0731 |
| family=decode,budget=1024,decode_step=2048 | 4 | 0.8784 | 1.2474 | 0.7731 | 2.0731 |
| family=decode,budget=2048,decode_step=2048 | 4 | 0.3327 | 0.4084 | -0.1515 | 0.7588 |
| decode_step=3072 | 8 | 0.4172 | 0.6987 | -0.4890 | 1.7276 |
| family=decode,budget=1024,decode_step=3072 | 4 | 0.7834 | 1.1767 | 0.8248 | 1.7276 |
| family=decode,budget=2048,decode_step=3072 | 4 | 0.0523 | 0.2229 | -0.4890 | 0.8532 |
| decode_step=4096 | 8 | 0.5043 | 0.8601 | 0.1465 | 2.2327 |
| family=decode,budget=1024,decode_step=4096 | 4 | 0.7394 | 1.1768 | 0.7786 | 2.2327 |
| family=decode,budget=2048,decode_step=4096 | 4 | 0.2697 | 0.5445 | 0.1465 | 1.1366 |
| decode_step=5120 | 8 | 0.3781 | 0.6434 | -0.0028 | 1.1502 |
| family=decode,budget=1024,decode_step=5120 | 4 | 0.5949 | 0.9139 | 0.6197 | 1.1502 |
| family=decode,budget=2048,decode_step=5120 | 4 | 0.1617 | 0.3736 | -0.0028 | 0.7011 |
| decode_step=6144 | 8 | 0.6890 | 0.8641 | 0.3464 | 1.6896 |
| family=decode,budget=1024,decode_step=6144 | 4 | 0.9033 | 1.0944 | 0.5350 | 1.6896 |
| family=decode,budget=2048,decode_step=6144 | 4 | 0.4751 | 0.6344 | 0.3464 | 0.9561 |
| family=models,model=Llama2-13B | 8 | 0.6834 | 1.0564 | 0.5568 | 2.0806 |
| family=models,model=Llama2-13B,budget=1024 | 4 | 0.6670 | 1.1221 | 0.5568 | 2.0806 |
| family=models,model=Llama2-13B,budget=2048 | 4 | 0.6997 | 0.9907 | 0.6471 | 1.5019 |
| family=models,model=Llama2-7B | 8 | 0.9369 | 1.3359 | 0.6497 | 2.3609 |
| family=models,model=Llama2-7B,budget=1024 | 4 | 1.0991 | 1.6280 | 0.8667 | 2.3609 |
| family=models,model=Llama2-7B,budget=2048 | 4 | 0.7750 | 1.0447 | 0.6497 | 1.3952 |
| family=models,model=OPT-6.7B | 8 | 0.8054 | 1.1196 | 0.5969 | 2.0678 |
| family=models,model=OPT-6.7B,budget=1024 | 4 | 0.9435 | 1.3616 | 0.7783 | 2.0678 |
| family=models,model=OPT-6.7B,budget=2048 | 4 | 0.6675 | 0.8783 | 0.5969 | 1.1884 |
| family=models,model=Qwen1.5-14B | 8 | 0.6810 | 0.9882 | 0.2794 | 1.9363 |
| family=models,model=Qwen1.5-14B,budget=1024 | 4 | 0.6694 | 1.0582 | 0.2794 | 1.9363 |
| family=models,model=Qwen1.5-14B,budget=2048 | 4 | 0.6925 | 0.9182 | 0.5442 | 1.4388 |
| family=models,model=Qwen1.5-7B | 8 | 0.9369 | 1.3359 | 0.6497 | 2.3609 |
| family=models,model=Qwen1.5-7B,budget=1024 | 4 | 1.0991 | 1.6280 | 0.8667 | 2.3609 |
| family=models,model=Qwen1.5-7B,budget=2048 | 4 | 0.7750 | 1.0447 | 0.6497 | 1.3952 |

## Actual scaling

See `scaling_ledger.csv` for every source and executed shape, integer rounding, restore rows and fixed hardware parameter.
Heads use ceil(source/16), head dimension is retained, hidden follows heads×head_dim, FFN rounds to a multiple of 16;
context/budget divide by 16, restore uses round(source/16), batch is preserved, and one layer is measured.
Model-family restore uses the supplied default 50 per request for both budgets; decode-family restore uses its supplied checkpoint table.
These are source assumptions, not newly measured model/selector miss traces.

Signed differences are retained without clipping. Four pairs have a negative net non-GEMM difference:
their shorter measured hot-gather intervals offset added cold-gather/control costs. These are net timing differences
under the generated physical layouts, not negative intrinsic restoration costs or an isolated per-cause DRAM attribution.

## Checks and limitations

Every output checked: 2,682,240 FP32 values across 176 executed traces.
The four earlier Sparse/DyCache batch-1/4 anchor layer times reproduce exactly (`anchor_reproduction.csv`).
CPU affinity: 32 cores; at most 24 single-threaded workers; peak RSS 2.198 GB.
Per-process address space is capped at 6 GB; parent plus 24 workers has a conservative 150 GB bound.
Both methods include shared gather and normal DMA costs. Reported added system is their net difference, not all communication.
Gather/DRAM/command costs executed by the replay are included. Complete dynamic selection, promotion/demotion and background refill are not implemented.
RTL executes independent synthetic GEMMs/gathers with NO_ACTIVATION; softmax and nonlinear activation kernels are not executed.
This is synthetic single-layer operator-shape replay, not full model inference, the original 128×128/20-MB/six-channel machine, or physical timing closure.
Do not classify RTL minus SCALE-Sim, overlapping DMA service sums, or GEMM minus EXE as pure communication overhead.
