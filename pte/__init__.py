"""PTE:以词元类型索引重构 Transformer 计算图。

    visibility  可见性规则(唯一定义)与解码槽表簿记
    kernel      注意力核(训练三核 + 解码核)
    model       PTEConfig / PTEModel / LoRA / 检查点读写
    decode      唯一解码入口:prefill + step
    train       唯一训练入口:pretrain / sft / grpo
    convert     Qwen3 权重 ⇄ PTE 检查点
    data        分词器适配、语料预处理与打包、问答构造
    eval        问答评测与判分
    measure     图结构、梯度与效率测量
    serve       vLLM 接入(CUDA)与并发解码工具

Intel XPU 移植见 README_XPU.md;设备差异集中在 pte/_accel.py。
"""
import ast as _ast
import os as _os

# Triton 3.5 的 code_generator 仍构造 ast.Num(Python 3.14 已删除该节点,保留 ast.Constant)。
# 必须在首次 JIT 编译前补上;XPU 后端的 range 循环走到这条路径。
if not hasattr(_ast, "Num"):                                  # pragma: no cover - 版本相关
    _ast.Num = _ast.Constant                                   # type: ignore[attr-defined]

# 分配器配置在 pte._accel 里按后端设置(必须在首次设备分配前;torch 2.9 起统一为
# PYTORCH_ALLOC_CONF,XPU 分配器不认识 expandable_segments)。
_os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

__version__ = "1.0.0"
