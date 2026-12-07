# Dycache Athena GPU throughput 复现包

本目录对应原 Fig. 18 的七模型 GPU throughput 图，灰色 ALISA 系列采用 FP16 KV、固定 75% 总 GPU 命中率的实测值。图中 ALISA 的归一化 Geomean 为 0.428043600950056，DyCache 为 1。

| 路径 | 内容 |
|---|---|
| [recorded/figure/](recorded/figure/) | 最终图的 PDF、PNG、SVG 和 56 行绘图数据 |
| [recorded/baseline/](recorded/baseline/) | 原 Fig. 18 各方法的 GPU 原始计时、配置、验证和运行时源码快照 |
| [recorded/alisa_hit75/](recorded/alisa_hit75/) | 75% ALISA 的实际传输计数、重算计数、原始计时、源码快照和 Slurm 日志 |
| [recorded/alisa_natural/](recorded/alisa_natural/) | 自然命中 FP16 ALISA 的参考结果和 75% 实验复用的驻留边界与调度 |
| [benchmark/](benchmark/) | 可从本目录启动的 decoder、CUDA/Triton kernels、计时与数值核验 |
| [environment/](environment/) | Linux x86-64 Conda 锁、CUDA 12.4 PyTorch 依赖锁和系统信息 |
| [assets/](assets/) · [vendor/](vendor/) | WikiText prompt、原始 CSKV 因子、模型配置清单、CUDA 头文件和预编译库 |

## 环境

正式计时使用 Athena 的 NVIDIA L40S、Python 3.10、PyTorch 2.5.0+cu124、Triton 3.1.0、Transformers 4.45.2 和 Datasets 3.0.1。使用 Slurm 分配独占 GPU，单进程 PyTorch allocator 上限为 43.5 GiB。实测节点使用 CUDA Toolkit 12.4.131 和 NVIDIA 550.54.15 驱动。也可在满足这些条件的兼容 Linux 环境运行。

在 Athena 用已有的 Quest 环境最快。这里只复用 Python 环境，测量代码和 CUDA 头文件从本目录读取。

```bash
cd /home/bz132/Dycache_athena
export DYCACHE_PYTHON=/home/bz132/anaconda3/envs/quest/bin/python
```

从公开软件源重建环境时，使用新目录作为 Conda prefix。

```bash
bash scripts/create_env.sh "$PWD/.env"
export DYCACHE_PYTHON="$PWD/.env/bin/python"
```

测量脚本默认加载包里的 SM 8.9 CUDA 动态库。如需从源码编译，使用 CUDA 12.4 的 `nvcc`。编译会使用 `vendor/` 中的头文件。

```bash
DYCACHE_REBUILD_NATIVE=1 DYCACHE_NVCC=/usr/local/cuda/bin/nvcc \
  PYTHONPATH="$PWD/benchmark" "$DYCACHE_PYTHON" -c \
  'from multimodel_quest import native_path; print(native_path())'
```

## 模型和输入

[模型清单](assets/models.json)列出了七个基础模型的 checkpoint、配置 SHA-256 和使用的 CSKV 因子。工作目录包含六个实测使用的 CSKV 因子和 WikiText-2 Raw v1 的训练 prompt 文件。基础模型权重从 Athena 的 `/localdata/llama/` 或本机 Hugging Face 缓存读取。

先检查包内资产。基础模型检查应在可以访问 Athena `/localdata` 的计算节点上运行。

```bash
"$DYCACHE_PYTHON" benchmark/prepare_assets.py --bundled-only
"$DYCACHE_PYTHON" benchmark/prepare_assets.py
```

缺少 Hugging Face checkpoint 时，`--download` 会按清单中的固定 revision 补齐权重。先取得相应模型的访问权限。两个 Llama2 模型使用清单里的 Athena 本地 checkpoint，搬到其他环境时应指定配置哈希一致的同一快照。支持 `DYCACHE_MODELS_DIR/<model_key>` 布局，也支持逐模型路径覆盖。

```bash
"$DYCACHE_PYTHON" benchmark/prepare_assets.py --download
export DYCACHE_MODEL_LLAMA2_7B=/path/to/llama-2-7b-hf
export DYCACHE_MODEL_LLAMA2_13B=/path/to/llama-2-13b-hf
```

Prompt 的文本哈希和来源记录在 [source.json](assets/prompt/source.json)。数据来自 Salesforce WikiText 项目的 `wikitext-2-raw-v1` 训练 split。CSKV 因子与原始计时记录中的 SHA-256 对应。 [WikiText 数据集卡](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)

## 从原始记录复现结果表

这一步读取归档的逐步延迟和三次正式重复，重新计算各模型中位数、归一化吞吐和 Geomean。核验也会检查 75% ALISA 的每步 CPU 回传与重算计数。

```bash
"$DYCACHE_PYTHON" benchmark/summarize_results.py --verify-reference
"$DYCACHE_PYTHON" benchmark/summarize_results.py --out runs/recomputed_figure18.csv
```

可用 `sha256sum -c MANIFEST.sha256` 核验打包文件。新目录的 CUDA 重编译、L40S kernel 核验以及 Llama3.1-8B 的六个 baseline 和 FP16 ALISA 75% 短跑均已通过。 [验证日志](recorded/package_validation/slurm-257792.log)

## 重跑 GPU 实验

在已经分配独占 L40S 的 shell 中，可以先跑数值核验和单模型短跑。用 CUDA UUID 选卡即可，Slurm 只暴露一张卡时脚本会从 CUDA 驱动读取 UUID。

```bash
mkdir -p runs
scripts/run_model.sh kernel-check none runs/kernel_validation.json
scripts/run_model.sh baseline-smoke llama31_8b runs/baseline_smoke
scripts/run_model.sh alisa75-smoke llama31_8b runs/alisa75_smoke
```

正式单模型测试可以分别运行六个原图系列和替换后的 ALISA。输出目录应为新目录。

```bash
scripts/run_model.sh baseline llama31_8b runs/baseline/llama31_8b
scripts/run_model.sh alisa75 llama31_8b runs/alisa75/llama31_8b
```

在 Athena 登录节点提交全部七个模型。数组每次使用一张 L40S，默认分区为 `athena-genai`。需要指定节点时可设置 `DYCACHE_SLURM_NODE`。全部结果齐全后会写出新的 `data.csv`。

```bash
scripts/submit_athena.sh "$PWD/runs/figure18_replay"
```

## 计时口径

- 七模型采用 15,360-token prompt、1,024-token attention budget 和原图各方法的 batch size。
- 每次先做完整 prefill，再运行 16 步预热和 64 步计时，重复三次取 decode 吞吐中位数。另有独立的数值核验和 CUDA-event profile。
- 固定 75% 组采用未量化 FP16 KV。每条序列每层固定选 512 个局部 token，GPU 常驻区和非驻留区各按 SWA 分数选 256 个全局 token。CPU 回传和前缀重算合计占 256/1,024。每个模型沿用自然命中实验的驻留边界和重算前缀。
- 归档原图系列来自 node5 的 L40S，75% ALISA 来自 node6 的 L40S。归档文件中的原始路径保留用于追溯，本目录的运行入口使用包内相对位置和模型清单。
