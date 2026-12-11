# Ledger on Intel XPU (Arc B580)

> ## ⚠️ 重要声明（请先读）
>
> 本分支的 XPU 移植**受限于能力和预算，只实现了一部分**：目前只覆盖**单卡**上的
> Triton 注意力核、`PTEModel` 前向/反向与 `pte.train pretrain` 入口、以及
> `pte.decode.Decoder` 解码路径。多卡/分布式、vLLM 接入、真实 Qwen3 检查点的
> 转换/评测/服务、CUDA C 核、CUDA 图、`torch.compile` 等均**未移植或未验证**。
>
> **移植代码主要由 AI 生成和修改。除非你已经针对自己的硬件、模型与数据做过详细的
> 检查（review）和测试，否则不要直接用于生产或关键任务。**

本分支把 Ledger 的 Triton 路径移植到 Intel 显卡：同一套 `pte` API、同一个 Triton
注意力核，在 XPU 上跑通前向、反向、解码与训练入口。CUDA C 核（`pte/csrc/*.cu`）在
XPU 上自动禁用，所有计算走 Triton。

本机验证环境（**仅此一套**）：

| 项 | 值 |
| --- | --- |
| GPU | Intel Arc B580 12 GB（单卡） |
| 系统 | Linux，Intel GPU 驱动 + Level Zero 运行时 |
| Python | 3.14.10 |
| PyTorch | 2.9.1+xpu |
| Triton | pytorch-triton-xpu 3.5.0 |

其它 Python 版本（3.10–3.13）、其它 Arc 型号、多卡环境**均未验证**。

## 这个分支改了什么

- 新增设备抽象层 `pte/_accel.py`：同步、显存、Event/Stream、RNG、profiler activity、
  OOM 判定、autocast、设备图可用性等 `torch.cuda.*` 差异集中在这里。
- `pte/kernel.py`：`kernel_cuda.load() is None` 时永不进入 CUDA 分支；块参数按后端给
  默认值（XPU 默认值来自 B580 实测），并支持环境变量覆盖。
- `pte/decode.py`：无设备图时退回逐算子执行；锁页内存、Event、Stream 走 `_accel`。
- `pte/train.py`、`pte/distill.py`：设备字符串、RNG 状态、同步、集合通信后端按后端选择
  （CUDA `nccl` / XPU `ccl` / CPU `gloo`）。
- `pte/split_horizon.py`：修复 Triton 3.5 下的常量声明，Contractive-RoPE/LogN 核可在
  XPU 上编译并通过数值对拍。
- 测试脚本：缺省使用随机小模型，不再硬编码 `/home/lyy2/...` 的检查点与词表；无外部
  数据也能跑。
- 新增 `scripts/xpu_env.sh`（Level Zero 头文件与 `CPATH`）和 `scripts/check_xpu.py`
  （逐层自检）。

算法、核的数学定义与论文口径没有改动。

## 快速开始

```bash
# 1. 系统依赖：Intel GPU 驱动 + Level Zero 运行时（发行版的 level-zero / intel-level-zero-gpu）
#    确认设备可见：
xpu-smi discovery            # 或 clinfo | grep "Intel(R) Arc"

# 2. Python 环境（本机只在 3.14.10 上验证；3.14 上 torch.compile 不可用）
python3 -m venv ~/.venvs/torch-xpu
source ~/.venvs/torch-xpu/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/xpu
pip install pytorch-triton-xpu --index-url https://download.pytorch.org/whl/xpu

# 3. 本仓库
cd Ledger
# XPU 版 torch 自带 pytorch-triton-xpu（发行名不叫 triton，不满足 pyproject 的 triton>=3.0）：
# 必须 --no-deps，否则 pip 会再装一份上游 triton，覆盖 XPU 后端。
pip install -e . --no-deps
# 其余纯 Python 依赖（不要动 torch/triton）：
pip install numpy
# experiments/ 下的脚本还需要 sentencepiece；真实检查点评测需要 transformers：
# pip install sentencepiece transformers

# 4. Triton 的 XPU 驱动扩展需要 level_zero/ze_api.h；没有系统头文件时脚本会下载一份
source scripts/xpu_env.sh        # 设置 CPATH，可加入 ~/.bashrc

# 5. 自检：设备 → Triton 编译 → Ledger 核前反向 → 小模型单步
python scripts/check_xpu.py
```

`scripts/check_xpu.py` 会逐层报告失败点：

| 现象 | 原因 |
| --- | --- |
| `spirv_utils` 编译失败、找不到 `level_zero/ze_api.h` | 未 `source scripts/xpu_env.sh`（或未装 `level-zero-devel`） |
| `AttributeError: module 'ast' has no attribute 'Num'` | Python 3.14 + Triton 3.5；`import pte` 时已自动打补丁，若绕过 `pte` 直接用 Triton 需自行补 |
| `torch.xpu 不可用` | 装的是 CPU/CUDA 版 torch，或驱动 / Level Zero 运行时缺失 |

设备选择：默认取第一个可用加速器；可用 `PTE_DEVICE=xpu:0`（或 `cuda:1`）覆盖。
纯 CPU（`PTE_DEVICE=cpu`）只适用于数据、分词与可见性工具；注意力核走 Triton/XPU，
必须给定加速器（Triton 的 CPU 后端不在本项目支持范围内）。

## 测试

以下测试不需要外部检查点 / 词表，开箱即跑（随机小模型）：

```bash
source scripts/xpu_env.sh
python tests/test_visibility.py        # 可见性规则，逐位对拍
python tests/test_kernel_gpu.py        # Triton 前向 / 反向 vs 稠密 fp32
python tests/test_xpu_e2e.py           # 前反向+优化器、解码对拍、int8 槽表、分段注意力
python tests/test_decode_gpu.py        # 解码器逐步对拍（缺省随机模型）
python tests/test_hybrid_gpu.py        # 逐层规则混入全注意力
python tests/test_decay_gpu.py         # 指数衰减路径
python tests/test_split_gpu.py         # 共享前缀分段注意力
python -m pte.split_horizon            # Contractive-RoPE/LogN 核前反向 vs 稠密 fp32
python tests/test_full_kl.py           # 全词表 KL / 适配器
python tests/test_full_kl_ce.py
python tests/test_training_state.py    # 双进程初始化（liger 未装时自动跳过该用例）
python tests/test_train_gpu.py         # 分支梯度 + `pte.train pretrain` 冒烟（sft/grpo 需真实检查点）
```

本机（B580 / torch 2.9.1+xpu / Python 3.14.10）实测全部通过，`check_xpu.py` 通过；
`pte.train pretrain` 的保存→续训也验证过权重逐位一致。

有真实 Qwen3 检查点时，上述脚本的 `--ckpt` / `--tokens` / `--tokenizer` 参数可直接接上，
测试会切回原来的全尺寸对拍——但这条路径**本机没有跑过**，使用前请自行 review。

## 兼容矩阵

| 功能 | XPU 状态 | 说明 |
| --- | --- | --- |
| Triton 注意力前向 / 反向 / 分段 / 衰减 | ✅ 已验证 | 与稠密 fp32 对拍 cos > 0.9999 |
| Contractive-RoPE / LogN（`pte.split_horizon`） | ✅ 已验证 | 前向与 dq/dk/dv 对稠密 fp32 相对误差 < 0.4% |
| `PTEModel` 训练（pretrain） | ✅ 已验证（小模型） | 反向、AdamW、保存/续训；SFT / GRPO / distill 共用设备路径，但**未跑** |
| `Decoder` prefill / step / 续批 / int8 K/V | ✅ 已验证 | 逐步 logits 与并行前向 cos ≈ 0.99998 |
| CUDA C 核（`pte/csrc`） | ❌ 未移植 | `kernel_cuda.load()` 在 XPU 上返回 `None`，自动走 Triton |
| CUDA 图解码重放 | ❌ 不支持 | torch 2.9 无 `torch.xpu.XPUGraph`；`Decoder` 自动退回逐算子，功能一致 |
| vLLM 接入（`pte.serve.vllm`） | ❌ 未移植 | 依赖 `vllm_flash_attn`（CUDA）；`patch()` 在 XPU 上给出明确错误 |
| `torch.compile` | ⚠️ 未验证 | Python 3.14 + torch 2.9 直接不支持；代码自动退回 eager，其它版本未测 |
| `full_kl` 的 fp32 logits | ✅ 已验证（降速） | XPU 的 `aten::mm` 不支持 `out_dtype`，改走 fp32 矩阵乘 |
| Qwen3 检查点转换 / 评测 / arena 服务 | ⚠️ 未验证 | 依赖真实检查点与词表，本机没有跑 |
| 多卡 / `ccl` 分布式 | ⚠️ 未验证 | 代码路径已接上，但本机只有一张 B580 |
| avalanche / 多模态实验脚本 | ⚠️ 未验证 | 只把设备字符串接到了 `_accel.DEV`，整条管线未跑 |

## 性能（Arc B580，bf16，单卡）

命令：

```bash
python -m pte.measure.attn --tokens ids.json --L 8192 --L 16384 --L 32768 --H 16 --Hkv 8
```

XPU 默认不测稠密基线（SDPA 会把 L×L 分数矩阵整个物化，8k 以上会 OOM / 丢设备）；
小序列想对比时加 `--dense_baseline`，显存不足会自动跳过并提示。

用 Zipf 合成词元（`p ∝ 1/i^1.1`，词表 32k）实测，W=512、H=16、Hkv=8、hd=128：

| L | 前向 | 反向 | 有效吞吐（前向 / 反向） | 有效对数/因果 |
| ---: | ---: | ---: | ---: | ---: |
| 8k | 54.1 ms | 113.4 ms | 1.93 / 2.30 TF/s | 0.380 |
| 16k | 164.8 ms | 382.9 ms | 2.02 / 2.17 TF/s | 0.303 |
| 32k | 513.5 ms | 1173.9 ms | 2.06 / 2.25 TF/s | 0.241 |

绝对耗时随词元分布、GPU 频率/温度变化，不要拿不同词元池的数字直接比较。反向里 dk/dv
占大头（约 78%）。默认块参数已按 B580 调过，也可用环境变量扫参：

```bash
PTE_FWD_BM=256 PTE_FWD_BN=32 PTE_FWD_WARPS=8 PTE_FWD_STAGES=2 \
PTE_DQ_BM=64  PTE_DQ_BN=32  PTE_DQ_WARPS=8  PTE_DQ_STAGES=2 \
PTE_DKDV_BM=128 PTE_DKDV_BQ=16 PTE_DKDV_WARPS=8 PTE_DKDV_STAGES=3 \
python -m pte.measure.attn --tokens ids.json --L 16384 --H 16 --Hkv 8
```

与上游 A100 默认值（`128,64,4,3` / `64,64,4,3` / 键块 64、查询 tile 64）相比，
本机在 L=8192、H=8、Hkv=2 上复测（同一条 Zipf 序列）：

| 核 | XPU 默认 | A100 默认 | 约快 |
| --- | ---: | ---: | ---: |
| 前向 | 29.1 ms | 32.8 ms | 1.1× |
| dq | 6.6 ms | 31.4 ms | 4.7× |
| dk/dv | 54.6 ms | 168.2 ms | 3.1× |
| 整步 fwd+bwd | 89.4 ms | 215.8 ms | 2.4× |

前向的收益随形状变化（窄 N tile 让 Xe2 的 DPAS 更满），不要按固定倍数预期。

`tests/sweep_attn.py` 可在本机复现扫参；无外部词表时自动生成 Zipf 随机序列：

```bash
# 前向：BM,BN,warps,stages
python tests/sweep_attn.py --kernel fwd --L 8192 --configs "256,32,8,2;128,64,4,3"
# 前反向：BM,BN,warps,stages[,DKDV_BQ[,DQ_BM[,DKDV_BM]]]
python tests/sweep_attn.py --kernel fwd_bwd --L 8192 --configs "256,32,8,2,16;128,64,4,3,64"
```

## 实现要点

* **设备抽象层** `pte/_accel.py`：所有 `torch.cuda.*` 差异（同步、显存、Event/Stream、
  RNG、profiler activity、OOM 类型、autocast、设备图可用性）集中在这里；其余模块只引用
  `_accel`。
* **核选择** `pte/kernel.py`：`kernel_cuda.load() is None` 时永不进入 CUDA 分支；
  块参数按后端给默认值（`_XPU`），并可用 `PTE_FWD_*` / `PTE_DQ_*` / `PTE_DKDV_*`
  环境变量覆盖。分段形态与指数衰减只在 Triton 核里实现。
* **解码器** `pte/decode.py`：无设备图时逐算子执行，`prefill` / `step` / `replace_rows`
  与图路径数值一致；int8 K/V 槽表走同一套 Triton 解码核。
* **训练** `pte/train.py`、`pte/distill.py`：设备字符串、RNG 状态、同步、集合通信后端
  （CUDA `nccl` / XPU `ccl` / CPU `gloo`）都走 `_accel`；检查点里保存 `accel_rng`
  （CUDA 旧检查点的 `cuda_rng` 键仍可读取；不要把 CUDA 检查点直接拿到 XPU 上续训）。
* **Python 3.14 兼容** `pte/__init__.py`：Triton 3.5 仍引用已删除的 `ast.Num`，导入
  `pte` 时补 `ast.Num = ast.Constant`；`_accel.compile_available()` 在 3.14 上关闭
  `torch.compile`。
* **Level Zero 头文件**：Triton 首次编译 XPU 驱动扩展时需要 `level_zero/ze_api.h`。
  `scripts/xpu_env.sh` 优先使用系统头文件，缺失时从 oneapi-src/level-zero 下载到
  `~/.local/include` 并设置 `CPATH`。

## 已知限制与后续

* **只做了单卡、核心训练/解码路径**。多卡、vLLM、Qwen3 检查点相关流程都没有验证，
  不要假设它们能用。
* dk/dv 仍是性能瓶颈：当前靠窄查询 tile 提升 DPAS 利用率；后续可尝试 XPU 专用的
  tile 形状 / `tl.dot` 精度提示，或等 Triton XPU 后端支持更宽的 N tile。
* 设备图：等 `torch.xpu` 提供 graph API 后，`_accel.graph_available()` 打开即可复用
  上游的捕获逻辑（解码器代码已经按此抽象写好）。
* vLLM：Intel 的 vLLM XPU 分支尚不支持 `vllm_flash_attn` 接口；接入点是
  `pte/serve/vllm.py`，需要把 flash-attention 调用换成 XPU 可用的 paged attention。
* 稠密 SDPA 基线在长序列上会物化 L×L 矩阵，`pte.measure.attn` 已加显存保护；
  不要绕过保护在大 L 上强测。
* `compile_available()` 只按 Python 版本判断；Python ≤ 3.13 + XPU 上 `torch.compile`
  是否可用没有验证。
* 移植代码由 AI 参与生成，测试覆盖的是“能跑通、数值对拍”，**不代表**已做全面的
  边界条件、并发、异常恢复与长稳测试。

## 与上游同步

```bash
git remote -v                 # origin = 上游 GitHub
git fetch origin
git rebase origin/main        # 或 merge；移植改动集中在 pte/_accel.py 与各文件的设备抽象调用
```

本分支只改设备相关代码与测试的可运行性，算法、核实现与论文口径不变。

## 移植过程中修复的问题（2026-12）

- `pte/split_horizon.py` 的 `LOG2E: tl.constexpr = ...` 在 Triton 3.5 下编译失败
  （`NameError: Cannot access global variable LOG2E`），导致 `crope_logn` 主实验模式
  无法运行；已改为 `tl.constexpr(...)`，并在 `__main__` 加入数值断言。
- `pte/measure/attn.py` 在 XPU 上默认测 FA2 基线会除零崩溃；现改为 XPU 默认跳过基线，
  `--dense_baseline` 需显式开启并受显存保护。
- README 的 `pip install -e .` 会安装上游 `triton` 并覆盖 XPU 后端；已改为
  `pip install -e . --no-deps`。
- `pte/kernel.py` 的 `fwd_block()` 在 CUDA 上会无视 `PTE_FWD_BM` 等环境变量，已修复。
- `pte/train.py` 在无加速器时错误选择 `ccl`，现按后端映射 `nccl` / `ccl` / `gloo`。
- 测试脚本里的 `graph` 标签在 XPU 上会误报为已启用，已改为显示回退状态。
