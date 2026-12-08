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
    serve       vLLM 接入
"""
import os as _os

# torch 的两个进程级变量必须在首次 import torch 之前写定
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
_os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

__version__ = "1.0.0"
