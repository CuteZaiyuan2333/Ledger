# PTE

以词元类型索引重构 Transformer 计算图的实现。模型是标准因果 Transformer(RoPE、RMSNorm、QK-norm、GQA、SwiGLU),
只改一条 KV 读取规则;训练、预填充、解码共用同一规则、同一注意力核。

## 规则(唯一定义,`visibility.py`)

```
n(j)  位置 j 之后同类型词元的首次出现位置,无则 L
e(j)  = min(L-1, max(n(j), j+W))        位置 j 最后一次被读取的查询位置(含)
查询 i 读取位置 j  ⟺  j ≤ i ≤ e(j)
```

所有层、所有头同一集合;当前位置恒可见;解码第 t 步读取前缀内各类型最近位置 ∪ 最近 W 个位置 ∪ {t},
读取后位置 j 在 e(j) ≤ t 时释放。对照项(`sink`、`win_only`、`seal`、`doc_isolate`)都表示为对 e 的算子。

## 布局

| 模块 | 内容 |
|---|---|
| `visibility.py` | 规则、稠密参考(测试用)、`Frontier` 解码槽表簿记 |
| `kernel.py` | Triton 注意力核:训练三核(前向 / dq / dkdv)、解码 split-K 核 |
| `model.py` | `PTEConfig`、`PTEModel`、LoRA、检查点读写(旧原生检查点自动转换) |
| `decode.py` | 唯一解码入口:`Decoder.prefill` / `Decoder.step` |
| `train.py` | 唯一训练入口:`pretrain` / `sft` / `grpo` |
| `convert.py` | Qwen3 权重 → PTE 检查点 |
| `data/` | 语料预处理与打包流、问答构造、教师采样、分组与题池 |
| `eval/` | 判分(`judge`)、上下文问答评测(`qa`)、人工裁决、答案副本核查 |
| `measure/` | 图距离与点连通度(`graph`)、输入梯度(`gradient`)、覆写回归(`covband`) |
| `serve/` | vLLM 接入(`serve.vllm`) |

## 入口

```
python -m pte.convert --hf /path/qwen3 --out base.pt
python -m pte.train pretrain --data DIR --out DIR --seq_len 32768 --batch 1 --accum 8 --steps N --arch vocab_size=..,d_model=..,...
python -m pte.train sft      --ckpt base.pt --groups g.jsonl --out DIR --lora_r 256
python -m pte.train grpo     --ckpt base.pt --adapter a.pt --pool p.npz --tokenizer DIR --out DIR
python -m pte.eval.qa        --ckpt base.pt --adapter a.pt --battery b.jsonl --corpus c.jsonl --tokenizer DIR --out dump.jsonl
```

多卡训练:`torchrun --nproc_per_node=N -m pte.train <mode> ...`。

## 测试

CPU:`python tests/test_visibility.py`、`python tests/test_serve_book.py`、`python -m pte.eval.judge`、`python -m pte.measure.graph --selftest`。
GPU:`tests/test_kernel_gpu.py`(核对定义逐位相等、对稠密 fp32 参考)、
`tests/test_decode_gpu.py`(解码逐步集合与定义相等、teacher forcing 对并行前向)、
`tests/test_train_gpu.py`(前缀共享分支对整行前向与解码器、三种模式冒烟)、`tests/parity_model.py`(对旧模型)。
