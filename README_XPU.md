# Ledger on Intel XPU (Arc B580)

本分支（`xpu`）把 Ledger 的 Triton 路径移植到 Intel 显卡：同一套 `pte` API、同一个
Triton 注意力核，在 XPU 上跑通前向、反向、解码与训练入口。CUDA C 核（`pte/csrc/*.cu`）
在 XPU 上自动禁用，所有计算走 Triton。

已在 **Intel Arc B580 12GB / torch 2.9.1+xpu / pytorch-triton-xpu 3.5.0** 上验证。

## 快速开始

```bash
# 1. 系统依赖：Intel GPU 驱动 + Level Zero 运行时（发行版的 level-zero / intel-level-zero-gpu）
#    确认设备可见：
xpu-smi discovery            # 或 clinfo | grep "Intel(R) Arc"

# 2. Python 环境（建议 3.10–3.13；3.14 也能跑，但 torch.compile 不可用）
python3 -m venv ~/.venvs/torch-xpu
source ~/.venvs/torch-xpu/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/xpu
pip install pytorch-triton-xpu --index-url https://download.pytorch.org/whl/xpu

# 3. 本仓库
cd Ledger
pip install -e .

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

设备选择：默认取第一个可用加速器；可用 `PTE_DEVICE=xpu:0`（或 `cpu`）覆盖。

## 测试

不需要外部检查点 / 词表的测试（随机小模型，开箱即跑）：

```bash
source scripts/xpu_env.sh
python tests/test_visibility.py        # 可见性规则，逐位对拍
python tests/test_kernel_gpu.py        # Triton 前向 / 反向 vs 稠密 fp32
python tests/test_xpu_e2e.py           # 前反向+优化器、解码对拍、int8 槽表、分段注意力
python tests/test_decode_gpu.py        # 解码器逐步对拍（缺省随机模型）
python tests/test_hybrid_gpu.py        # 逐层规则混入全注意力
python tests/test_decay_gpu.py         # 指数衰减路径
python tests/test_split_gpu.py         # 共享前缀分段注意力
python tests/test_full_kl.py           # 全词表 KL / 适配器
python tests/test_full_kl_ce.py
python tests/test_training_state.py    # 双进程初始化（liger 未装时自动跳过该用例）
python tests/test_train_gpu.py         # 分支梯度 + `pte.train pretrain` 冒烟（sft/grpo 需真实检查点）
```

有真实 Qwen3 检查点时，上述脚本的 `--ckpt` / `--tokens` / `--tokenizer` 参数可直接接上，
测试会切回原来的全尺寸对拍。

## 兼容矩阵

| 功能 | XPU 状态 | 说明 |
| --- | --- | --- |
| Triton 注意力前向 / 反向 / 分段 / 衰减 | ✅ | 与稠密 fp32 对拍 cos > 0.9999 |
| `PTEModel` 训练（pretrain / SFT / distill 入口） | ✅ | 反向、优化器、检查点续训均验证 |
| `Decoder` prefill / step / 续批 / int8 K/V | ✅ | 逐步 logits 与并行前向 cos ≈ 0.99998 |
| CUDA C 核（`pte/csrc`） | ❌ | `kernel_cuda.load()` 在 XPU 上返回 `None`，自动走 Triton |
| CUDA graph 解码重放 | ❌ | torch 2.9 无 `torch.xpu.XPUGraph`；`Decoder` 自动退回逐算子，功能一致 |
| vLLM 接入（`pte.serve.vllm`） | ❌ | 依赖 `vllm_flash_attn`（CUDA）；`patch()` 在 XPU 上给出明确错误，请用 `pte.decode.Decoder` 或 `pte.serve.arena` |
| `torch.compile` | ⚠️ | Python ≥ 3.14 的 torch 2.9 不支持；代码自动退回 eager |
| `full_kl` 的 fp32 logits | ✅（降速） | XPU 的 `aten::mm` 不支持 `out_dtype`，改走 fp32 矩阵乘 |
| avalanche / 多模态实验脚本 | ⚠️ | 未逐一验证；核心路径不依赖 |

## 性能（Arc B580，bf16，W=512，H=16，Hkv=8，hd=128）

`python -m pte.measure.attn --tokens ids.json --L 8192 --L 16384 --L 32768 --H 16 --Hkv 8`

| L | 前向 | 反向 | 有效吞吐（前向 / 反向） |
| ---: | ---: | ---: | ---: |
| 8k | 66.7 ms | 150.3 ms | 1.57 / 1.74 TF/s |
| 16k | 206.5 ms | 501.3 ms | 1.61 / 1.66 TF/s |
| 32k | 613.8 ms | 1660.6 ms | 1.72 / 1.59 TF/s |

反向里 dk/dv 占大头（约 85%）。默认块参数已按 B580 实测调过，也可用环境变量扫参：

```bash
PTE_FWD_BM=256 PTE_FWD_BN=32 PTE_FWD_WARPS=8 PTE_FWD_STAGES=2 \
PTE_DQ_BM=64  PTE_DQ_BN=32  PTE_DQ_WARPS=8  PTE_DQ_STAGES=2 \
PTE_DKDV_BM=128 PTE_DKDV_BQ=16 PTE_DKDV_WARPS=8 PTE_DKDV_STAGES=3 \
python -m pte.measure.attn --tokens ids.json --L 16384 --H 16 --Hkv 8
```

与上游 A100 默认值（`128,64,4,3` / `64,64,4,3` / `64 块`）相比，B580 上：

* 前向 `(256, 32, 8, 2)`：约快 2×（窄 N tile 让 Xe2 的 DPAS 满载）；
* dq `(64, 32, 8, 2)`：约快 5×；
* dk/dv `键块 128 + 查询 tile 16`：约快 3.5×。

`tests/sweep_attn.py` 可在本机复现扫参；无外部词表时自动生成 Zipf 随机序列。

## 实现要点

* **设备抽象层** `pte/_accel.py`：所有 `torch.cuda.*` 差异（同步、显存、Event/Stream、
  RNG、profiler activity、OOM 类型、autocast、设备图可用性）集中在这里；其余模块只引用
  `_accel`。
* **核选择** `pte/kernel.py`：`kernel_cuda.load() is None` 时永不进入 CUDA 分支；
  块参数按后端给默认值（`_XPU`）。
* **解码器** `pte/decode.py`：无设备图时逐算子执行，`prefill` / `step` / `replace_rows`
  与图路径数值一致。
* **分布式训练** `pte/train.py`、`pte/distill.py`：后端自动选 `ccl`（XPU）/`nccl`（CUDA），
  RNG 状态、同步、设备字符串都走 `_accel`。
* **Python 3.14 兼容** `pte/__init__.py`：Triton 3.5 仍引用已删除的 `ast.Num`，导入 `pte`
  时补 `ast.Num = ast.Constant`；`_accel.compile_available()` 在 3.14 上关闭 `torch.compile`。
* **Level Zero 头文件**：Triton 首次编译 XPU 驱动扩展时需要 `level_zero/ze_api.h`。
  `scripts/xpu_env.sh` 优先使用系统头文件，缺失时从 oneapi-src/level-zero 下载到
  `~/.local/include` 并设置 `CPATH`。

## 已知限制与后续

* dk/dv 仍是瓶颈：当前靠窄查询 tile 提升 DPAS 利用率；后续可尝试 XPU 专用的
  tile 形状 / `tl.dot` 精度提示，或等 Triton XPU 后端支持更宽的 N tile。
* 设备图：等 `torch.xpu` 提供 graph API 后，`_accel.graph_available()` 打开即可复用
  上游的捕获逻辑（解码器代码已经按此抽象写好）。
* vLLM：Intel 的 vLLM XPU 分支尚不支持 `vllm_flash_attn` 接口；接入点是
  `pte/serve/vllm.py`，需要把 flash-attention 调用换成 XPU 可用的 paged attention。
* 多卡：`ccl` 路径已接到 `train.py`/`distill.py`，但本机只有一张 B580，未做双卡实测。

## 与上游同步

```bash
git remote -v                 # origin = 上游 GitHub
git fetch origin
git rebase origin/main        # 或 merge；移植改动集中在 pte/_accel.py 与各文件的设备抽象调用
```

本分支只改设备相关代码与测试的可运行性，算法、核实现与论文口径不变。
