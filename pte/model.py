"""PTE 模型:标准因果 Transformer 换一条 KV 读取规则。

结构与 Qwen3 同族:RMSNorm、RoPE(半分旋转)、QK-norm、GQA、SwiGLU。每层的注意力读取
集合由 visibility.expiry 给出,各层共用;attention='full' 时为全注意力对照(SDPA 因果)。

参数名:embed.weight,layers.{i}.{qkv,o_proj,q_norm,k_norm,ffn_norm}.weight,layers.{i}.ffn.{gate_up,down}.weight,
final_norm.weight,lm_head.weight(输出头不共享时);缓冲 layers.{i}.attn_gain(见下)。
注意力输入是不带增益的 RMS 归一化:输入归一化的增益已折进 qkv 的权重列(convert.py / fuse_*),
q/k/v 一次 GEMM 得到([H+2·Hkv, hd] 按 q、k、v 顺序);gate/up 同样合成一个 GEMM。
attn_gain 只保存被折掉的 q 输入增益,供旧的逐投影 LoRA 适配器换算(load_lora_state_dict),前向不用。
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import kernel
from .visibility import expiry

__all__ = ["PTEConfig", "PTEModel", "LoRALinear", "apply_lora", "mark_only_lora_trainable",
           "lora_state_dict", "load_lora_state_dict", "merge_lora_", "save_checkpoint", "load_checkpoint"]


# ------------------------------------------------------------------------------------- 配置
@dataclass
class PTEConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    rope_base: float = 10000.0
    rms_eps: float = 1e-6
    qk_norm: bool = True
    tie_embeddings: bool = False
    window: int = 512                 # 历史窗口 W
    attention: str = "pte"            # "pte" | "full"(全注意力对照)
    # 对照项(论文实验用),默认关闭
    sink: int = 0                     # 起始若干位置恒可见
    win_only: bool = False            # 只保留窗口
    seal: tuple | None = None         # [s0, s1) 内位置只对自身可见(梯度零对照)
    doc_isolate: bool = False         # 打包训练:跨文档不可见
    layer_rules: tuple | None = None  # 逐层读取规则("pte" | "swa" | "full");None = 各层都按 attention(混合结构对照用)
    yarn: tuple | None = None         # 推理期 YaRN 长度外推 (缩放因子 s, 训练长度);None = 原始 RoPE
    rope: bool = True                 # q/k 是否做 RoPE 旋转(对照:关掉只用 decay_hl 的指数衰减表示顺序)
    decay_hl: tuple | None = None     # 按头指数衰减的半衰期(长度 n_heads):注意力权重乘 2^{−(i−j)/hl_h}(早期原生版本的 recency);
                                      # 只走 Triton 训练核,解码器未实现
    # 运行选项
    grad_ckpt: bool = False           # 逐层梯度检查点
    hidden_only: bool = False         # 前向只返回 final_norm 后的隐藏向量(输出头由损失分块施加)

    def __post_init__(self):
        assert self.attention in ("pte", "full"), self.attention
        assert self.n_heads % self.n_kv_heads == 0
        if self.seal is not None:
            self.seal = tuple(int(x) for x in self.seal)
        if self.yarn is not None:
            self.yarn = (float(self.yarn[0]), int(self.yarn[1]))
        if self.decay_hl is not None:
            self.decay_hl = tuple(float(x) for x in self.decay_hl)
            assert len(self.decay_hl) == self.n_heads and self.attention == "pte" and self.layer_rules is None, self.decay_hl
        if self.layer_rules is not None:
            self.layer_rules = tuple(str(x) for x in self.layer_rules)
            assert len(self.layer_rules) == self.n_layers and set(self.layer_rules) <= {"pte", "swa", "full"}, self.layer_rules

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PTEConfig":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError("PTEConfig 不认识的字段:%s" % sorted(unknown))
        return cls(**d)


# ------------------------------------------------------------------------------------- 模块
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)     # [gate; up] 一次 GEMM
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


def _rope(x, cos, sin):
    """半分旋转。x [B, L, H, hd],cos/sin [L, hd/2] fp32;fp32 计算后转回 x 的精度。"""
    hh = x.shape[-1] // 2
    x1, x2 = x[..., :hh], x[..., hh:]
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).to(x.dtype)


class Layer(nn.Module):
    def __init__(self, cfg: PTEConfig):
        super().__init__()
        D, H, Hkv, hd = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.cfg = cfg
        self.qkv = nn.Linear(D, (H + 2 * Hkv) * hd, bias=False)      # [q; k; v] 一次 GEMM,输入为无增益 RMS 归一
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        if cfg.qk_norm:
            self.q_norm = RMSNorm(hd, cfg.rms_eps)
            self.k_norm = RMSNorm(hd, cfg.rms_eps)
        self.ffn_norm = RMSNorm(D, cfg.rms_eps)
        self.ffn = SwiGLU(D, cfg.d_ff)
        self.register_buffer("attn_gain", torch.ones(D))               # 被折进 qkv 的 q 输入增益(只供旧适配器换算)
        self.register_buffer("decay_slope",                            # log2 域斜率 −1/hl;不入 state_dict,由配置重建
                             None if cfg.decay_hl is None else torch.tensor([-1.0 / x for x in cfg.decay_hl]), persistent=False)

    def _qkv(self, h):
        """h [..., D] → q [..., H, hd]、k/v [..., Hkv, hd](已归一、已旋转前)。"""
        cfg = self.cfg
        H, Hkv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        hn = F.rms_norm(h, (h.shape[-1],), None, cfg.rms_eps)
        qkv = self.qkv(hn).view(*h.shape[:-1], H + 2 * Hkv, hd)
        q, k, v = qkv[..., :H, :], qkv[..., H:H + Hkv, :], qkv[..., H + Hkv:, :]
        if cfg.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        return q, k, v

    def forward(self, h, cos, sin, index, return_kv: bool = False):
        cfg = self.cfg
        B, L, D = h.shape
        H, hd = cfg.n_heads, cfg.head_dim
        q, k, v = self._qkv(h)
        if cfg.rope:
            q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        v = v.contiguous()
        scale = hd ** -0.5
        if index is None:                                             # 全注意力对照
            out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                                 is_causal=True, scale=scale, enable_gqa=True).transpose(1, 2)
        else:
            out = kernel.attention(q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16), scale, index,
                                   slope=self.decay_slope)
        h = h + self.o_proj(out.to(h.dtype).reshape(B, L, H * hd))
        h = h + self.ffn(self.ffn_norm(h))
        return (h, k, v) if return_kv else h

    def forward_branch(self, h, cos, sin, index, qlo: int, Kp, Vp):
        """前缀共享的分支前向:h 只含位置 ≥ qlo,前缀 K/V(Kp/Vp,[1, qlo, Hkv, hd],K 已旋转)由
        prefix_forward 给出并沿自动微分回传;只为分支位置算 q/k/v。"""
        cfg = self.cfg
        G, n, D = h.shape
        H, hd = cfg.n_heads, cfg.head_dim
        assert cfg.rope and cfg.decay_hl is None, "分支前向未接 rope=False / decay_hl"
        q, k, v = self._qkv(h)
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)

        # 前缀 K/V 不按行复制:核按位置分段读取,前缀段各行共用一份(反向时前缀的 dK/dV 按行求和)
        out = kernel.attention_split(q.to(torch.bfloat16), Kp.to(torch.bfloat16), Vp.to(torch.bfloat16),
                                     k.to(torch.bfloat16), v.to(torch.bfloat16), hd ** -0.5, index, qlo)
        h = h + self.o_proj(out.to(h.dtype).reshape(G, n, H * hd))
        h = h + self.ffn(self.ffn_norm(h))
        return h


class PTEModel(nn.Module):
    def __init__(self, cfg: PTEConfig, init: bool = True):
        """init=False 时跳过随机初始化(随后会整体加载检查点)。"""
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([Layer(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._rope_cache = {}
        if init:
            self._init_weights()

    @torch.no_grad()
    def _init_weights(self) -> None:
        """从头训练的初始化(与旧 pretrain 线一致):embedding 与全部线性层 N(0, 0.02²),
        残差支路的输出投影(o_proj、ffn.down)再乘 1/sqrt(2·n_layers);RMSNorm 增益保持 1。"""
        std = 0.02
        nn.init.normal_(self.embed.weight, mean=0.0, std=std)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        scale = 1.0 / math.sqrt(2 * self.cfg.n_layers)
        for layer in self.layers:
            layer.o_proj.weight.mul_(scale)
            layer.ffn.down.weight.mul_(scale)

    def out_weight(self) -> torch.Tensor:
        return self.embed.weight if self.cfg.tie_embeddings else self.lm_head.weight

    def rope_tables(self, L: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (L, str(device), self.cfg.yarn)
        if key not in self._rope_cache:
            hh = self.cfg.head_dim // 2
            inv = self.cfg.rope_base ** (-torch.arange(hh, device=device, dtype=torch.float32) / hh)
            mscale = 1.0
            if self.cfg.yarn is not None:
                # YaRN(Peng et al. 2023):分段 NTK 插值。波长 λ=2π/inv,r = 训练长度/λ;r<α 全部按 s 内插,
                # r>β 保持原频率,之间线性过渡(α=1, β=32);注意力温度 √(1/t)=0.1·ln s+1 乘在 cos/sin 上(q、k 各一次)
                s, L0 = self.cfg.yarn
                r = L0 * inv / (2 * math.pi)
                gamma = ((r - 1.0) / (32.0 - 1.0)).clamp(0.0, 1.0)
                inv = (1 - gamma) * inv / s + gamma * inv
                mscale = 0.1 * math.log(s) + 1.0 if s > 1 else 1.0
            ang = torch.arange(L, device=device, dtype=torch.float32)[:, None] * inv[None, :]
            self._rope_cache = {key: (torch.cos(ang) * mscale, torch.sin(ang) * mscale)}
        return self._rope_cache[key]

    @torch.compiler.disable
    def visibility_index(self, ids: torch.Tensor, doc_ids=None, n_types: int | None = None):
        """一次前向内各层共用的读取索引;attention='full' 时为 None。
        torch.compile 下整段免追踪(索引构建含 Triton 启动与排序,追踪它只会在 inductor 内部断言失败)。"""
        cfg = self.cfg
        if cfg.attention == "full":
            return None
        e = expiry(ids, cfg.window, sink=cfg.sink, win_only=cfg.win_only, seal=cfg.seal,
                   doc_ids=doc_ids if cfg.doc_isolate else None)
        maxv = None if n_types is None else n_types + cfg.window + kernel.BM + cfg.sink
        return kernel.Index(e + 1, maxv, cuda=(cfg.head_dim == 128 and cfg.decay_hl is None))

    @torch.compiler.disable
    def layer_indices(self, ids: torch.Tensor, doc_ids=None, n_types: int | None = None):
        """逐层读取索引:layer_rules 为 None 时各层共用 visibility_index;否则每种规则只建一次
        (pte:类型最近位置 ∪ 窗口;swa:只保留窗口;full:None,走 SDPA 因果注意力)。"""
        cfg = self.cfg
        if cfg.layer_rules is None:
            return [self.visibility_index(ids, doc_ids, n_types)] * cfg.n_layers
        built = {}
        for rule in set(cfg.layer_rules):
            if rule == "full":
                built[rule] = None
                continue
            e = expiry(ids, cfg.window, sink=cfg.sink, win_only=(rule == "swa"), seal=cfg.seal,
                       doc_ids=doc_ids if cfg.doc_isolate else None)
            maxv = None if n_types is None or rule == "swa" else n_types + cfg.window + kernel.BM + cfg.sink
            built[rule] = kernel.Index(e + 1, maxv, cuda=(cfg.head_dim == 128))
        return [built[r] for r in cfg.layer_rules]

    def forward(self, ids: torch.Tensor, *, doc_ids=None, n_types: int | None = None,
                return_kv: bool = False, hidden_only: bool | None = None, embeds: torch.Tensor | None = None, kv_hook=None):
        """ids [B, L] → logits [B, L, V](hidden_only 时为隐藏向量 [B, L, D])。

        n_types:本批词元种类数上界(主机可知时传入,免去一次设备同步)。
        return_kv:另返回各层 (K, V),K 已旋转,[B, L, Hkv, hd],供解码器装填;给了 kv_hook(l, k, v) 则逐层交给它、不累积
        (装填槽表时全层 K/V 暂存是 L·层数 的峰值显存,262k 词元的全注意力对照为 30 GiB,逐层交出后只留一层)。
        hidden_only:覆盖配置,只返回隐藏向量。embeds:用给定的输入嵌入 [B, L, D] 代替 embed(ids)(梯度测量用)。"""
        B, L = ids.shape
        indices = self.layer_indices(ids, doc_ids, n_types)
        cos, sin = self.rope_tables(L, ids.device)
        h = self.embed(ids) if embeds is None else embeds
        kvs = []
        for l, layer in enumerate(self.layers):
            index = indices[l]
            if self.cfg.grad_ckpt and torch.is_grad_enabled():
                out = checkpoint(layer, h, cos, sin, index, return_kv, use_reentrant=False)
            else:
                out = layer(h, cos, sin, index, return_kv)
            if return_kv:
                h, k, v = out
                if kv_hook is not None:
                    kv_hook(l, k, v); del k, v
                else:
                    kvs.append((k, v))
            else:
                h = out
        h = self.final_norm(h)
        ho = self.cfg.hidden_only if hidden_only is None else hidden_only
        out = h if ho else F.linear(h, self.out_weight())
        return (out, kvs) if return_kv else out

    def prefix_forward(self, ids: torch.Tensor, n_types: int | None = None):
        """前缀(提示)前向一次:返回末位隐藏向量 [1, D] 与各层 (K, V)(带图),供多条分支共享。"""
        h, kvs = self.forward(ids, n_types=n_types, return_kv=True, hidden_only=True)
        return h[:, -1], kvs

    @torch.compiler.disable
    def branch_indices(self, ids_full: torch.Tensor, qlo: int, n_types: int | None = None):
        """分支前向的逐层索引(每种规则建一次)。分支走分段核(共享前缀 K/V),只有 Triton 实现 ⟹ 一律按 Triton 块大小建表。
        full 规则的层也走核:全可见用 nocc_x ≡ L(e(j) = L−1)表达(分支查询只覆盖位置 ≥ qlo,SDPA 的 is_causal 对非方阵
        按左上角对齐,不能直接用)。"""
        cfg = self.cfg
        rules = cfg.layer_rules if cfg.layer_rules is not None else (cfg.attention,) * cfg.n_layers
        G, L = ids_full.shape
        built = {}
        for rule in set(rules):
            if rule == "full":
                built[rule] = kernel.Index(torch.full((G, L), L, dtype=torch.int32, device=ids_full.device), L, cuda=False,
                                           qlo=qlo, live=L)
                continue
            e = expiry(ids_full, cfg.window, sink=cfg.sink, win_only=(rule == "swa" or (cfg.layer_rules is None and cfg.win_only)), seal=cfg.seal)
            if n_types is None:
                maxv = None
            else:                                                                 # swa:窗口 + 块内 + sink;pte 另加各类型最近位置
                maxv = (0 if rule == "swa" else n_types) + cfg.window + kernel.BM + cfg.sink
            # 到 qlo 仍可读的键 ⊆ 各类型在前缀里的最后一次出现 ∪ 窗口 ∪ sink ∪ 分支位置 ⟹ 活键数 ≤ maxv + (L − qlo)
            built[rule] = kernel.Index(e + 1, maxv, cuda=False, qlo=qlo, live=None if maxv is None else maxv + L - qlo)
        return [built[r] for r in rules]

    def branch_forward(self, prefix_kvs, ids_full: torch.Tensor, qlo: int, n_types: int | None = None):
        """分支前向:ids_full [G, L] = 前缀 + 分支(前缀只用于可见性),只为位置 ≥ qlo 计算,
        返回 final_norm 后的隐藏向量 [G, L-qlo, D]。"""
        G, L = ids_full.shape
        indices = self.branch_indices(ids_full, qlo, n_types)
        cos, sin = self.rope_tables(L, ids_full.device)
        cos, sin = cos[qlo:], sin[qlo:]
        h = self.embed(ids_full[:, qlo:])
        for l, layer in enumerate(self.layers):
            Kp, Vp = prefix_kvs[l]
            if self.cfg.grad_ckpt and torch.is_grad_enabled():
                h = checkpoint(layer.forward_branch, h, cos, sin, indices[l], qlo, Kp, Vp, use_reentrant=False)
            else:
                h = layer.forward_branch(h, cos, sin, indices[l], qlo, Kp, Vp)
        return self.final_norm(h)


# ------------------------------------------------------------------------------------- LoRA
_LORA_TARGETS = {"qkv": r"\.qkv$", "o": r"\.o_proj$", "gate_up": r"\.ffn\.gate_up$", "down": r"\.ffn\.down$"}
_LORA_ALIAS = {"q": "qkv", "k": "qkv", "v": "qkv", "gate": "gate_up", "up": "gate_up"}   # 逐投影旧名 → 融合层
LORA_TARGETS_ALL = "qkv,o,gate_up,down"


class LoRALinear(nn.Module):
    """y = x W^T + (alpha/r) (x A^T) B^T。A 高斯初始化,B 零初始化:挂载瞬间输出不变。"""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        assert base.bias is None
        self.base = base
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        out_f, in_f = base.weight.shape
        self.lora_A = nn.Parameter(torch.empty(self.r, in_f, dtype=base.weight.dtype, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(out_f, self.r, dtype=base.weight.dtype, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return F.linear(x, self.base.weight) + F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scaling

    @property
    def weight(self):
        """等效权重 W + ΔW(可微),供直接读 .weight 的融合 GEMM 使用。"""
        return self.base.weight + (self.lora_B @ self.lora_A) * self.scaling


def _iter_linears(model):
    for name, mod in model.named_modules():
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and child.bias is None:
                yield mod, cname, (name + "." + cname if name else cname), child


def apply_lora(model, targets: str = LORA_TARGETS_ALL, r: int = 256, alpha: float | None = None,
               dropout: float = 0.0) -> int:
    """把目标 Linear 换成 LoRALinear,返回挂上的层数;任一目标一层都没匹配到即报错。"""
    alpha = 2.0 * r if alpha is None else alpha
    keys = list(dict.fromkeys(_LORA_ALIAS.get(t.strip(), t.strip()) for t in targets.split(",") if t.strip()))
    unknown = [t for t in keys if t not in _LORA_TARGETS]
    if unknown:
        raise ValueError("未知的 LoRA 目标 %s;可选 %s" % (unknown, sorted(_LORA_TARGETS)))
    pats = {t: re.compile(_LORA_TARGETS[t]) for t in keys}
    per = {t: 0 for t in keys}
    for parent, cname, full, lin in list(_iter_linears(model)):
        hit = [t for t in keys if pats[t].search(full)]
        if hit:
            setattr(parent, cname, LoRALinear(lin, r, alpha, dropout))
            for t in hit:
                per[t] += 1
    zero = [t for t in keys if per[t] == 0]
    if zero:
        raise RuntimeError("LoRA 目标 %s 一层都没匹配到" % zero)
    return sum(per.values())


def mark_only_lora_trainable(model) -> tuple[int, int]:
    tr = fr = 0
    for n, p in model.named_parameters():
        on = ".lora_A" in n or ".lora_B" in n
        p.requires_grad_(on)
        if on:
            tr += p.numel()
        else:
            fr += p.numel()
    return tr, fr


def lora_state_dict(model) -> dict:
    return {n: p.detach().cpu() for n, p in model.named_parameters() if ".lora_A" in n or ".lora_B" in n}


_LEGACY_KEY = [(re.compile(r"^k_projs\.(\d+)\."), r"layers.\1.k_proj."),
               (re.compile(r"^v_projs\.(\d+)\."), r"layers.\1.v_proj."),
               (re.compile(r"\.ffn\.w_gate\."), ".ffn.gate."),
               (re.compile(r"\.ffn\.w_up\."), ".ffn.up."),
               (re.compile(r"\.ffn\.w_down\."), ".ffn.down.")]


def legacy_key(k: str) -> str:
    """旧原生模型(EMAModel)的参数名 → 逐投影参数名(再由 fuse_state_dict 合成融合层)。"""
    for pat, rep in _LEGACY_KEY:
        k = pat.sub(rep, k)
    return k


def fuse_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gq: torch.Tensor, gkv: torch.Tensor) -> torch.Tensor:
    """逐投影权重 → qkv 权重:q 列乘 q 输入增益 gq,k/v 列乘 k/v 输入增益 gkv(fp32 折算)。"""
    return torch.cat([q.float() * gq.float()[None, :], k.float() * gkv.float()[None, :], v.float() * gkv.float()[None, :]], 0)


def fuse_state_dict(sd: dict, n_layers: int, gkv: dict | None = None) -> dict:
    """逐投影布局(layers.i.{attn_norm,q_proj,k_proj,v_proj}.weight、ffn.{gate,up}.weight)→ 融合布局。
    attn_norm 增益折进 q 列并存为 attn_gain;k/v 列乘 gkv[i](缺省同 attn_norm 增益,即 HF 布局)。"""
    out = {}
    for i in range(n_layers):
        p = "layers.%d." % i
        g = sd[p + "attn_norm.weight"].float()
        gk = (gkv[i] if gkv is not None else g).float()
        out[p + "qkv.weight"] = fuse_qkv(sd[p + "q_proj.weight"], sd[p + "k_proj.weight"], sd[p + "v_proj.weight"], g, gk).to(torch.bfloat16)
        out[p + "attn_gain"] = g
        out[p + "ffn.gate_up.weight"] = torch.cat([sd[p + "ffn.gate.weight"], sd[p + "ffn.up.weight"]], 0)
    used = re.compile(r"^layers\.\d+\.(attn_norm\.weight|(q|k|v)_proj\.weight|ffn\.(gate|up)\.weight)$")
    for k, v in sd.items():
        if not used.match(k):
            out[k] = v
    return out


def _fuse_legacy_adapter(sd: dict, model) -> dict:
    """逐投影 LoRA(layers.i.{q,k,v}_proj / ffn.{gate,up} 的 lora_A/B)→ 融合层的块对角 LoRA(秩相加,数值等价;
    q 的 A 右乘被折掉的输入增益 attn_gain)。已是融合布局的键原样返回。"""
    out = {}
    groups = {}
    for k, v in sd.items():
        m = re.match(r"^(layers\.(\d+)\.)(q_proj|k_proj|v_proj|ffn\.gate|ffn\.up)\.(lora_[AB])(?:\.weight)?$", k)
        if m:
            groups.setdefault((m.group(1), "qkv" if m.group(3).endswith("_proj") else "ffn.gate_up"), {})[(m.group(3), m.group(4))] = v
        else:
            out[re.sub(r"\.(lora_[AB])\.weight$", r".\1", k)] = v
    for (pre, tgt), g in groups.items():
        parts = ("q_proj", "k_proj", "v_proj") if tgt == "qkv" else ("ffn.gate", "ffn.up")
        As, Bs = [], []
        for name in parts:
            A, B = g[(name, "lora_A")].float(), g[(name, "lora_B")].float()
            if name == "q_proj":
                A = A * dict(model.named_buffers())[pre + "attn_gain"].float().cpu()[None, :]
            As.append(A); Bs.append(B)
        out[pre + tgt + ".lora_A"] = torch.cat(As, 0)
        out[pre + tgt + ".lora_B"] = torch.block_diag(*Bs)
    return out


def load_lora_state_dict(model, sd: dict, scaling: float = 2.0) -> int:
    """装载适配器:按适配器里的秩把目标 Linear 包成 LoRALinear(已包装且秩相同则复用),再拷入 A/B。
    接受旧原生名、逐投影名(自动合成融合层)与融合名。scaling = alpha/r,本包默认 2。"""
    sd = _fuse_legacy_adapter({legacy_key(k): v for k, v in sd.items()}, model)
    mods = dict(model.named_modules())
    n = 0
    for k, v in sd.items():
        if not k.endswith(".lora_A"):
            continue
        name = k[:-len(".lora_A")]; B = sd[name + ".lora_B"]; r = int(v.shape[0])
        parent, cname = mods[name.rsplit(".", 1)[0]], name.rsplit(".", 1)[1]
        cur = getattr(parent, cname)
        base = cur.base if isinstance(cur, LoRALinear) else cur
        if not isinstance(cur, LoRALinear) or cur.r != r:
            cur = LoRALinear(base, r, scaling * r); setattr(parent, cname, cur)
        if tuple(cur.lora_A.shape) != tuple(v.shape) or tuple(cur.lora_B.shape) != tuple(B.shape):
            raise RuntimeError("%s 形状不符:adapter A%s B%s vs 模型 A%s B%s" % (name, tuple(v.shape), tuple(B.shape), tuple(cur.lora_A.shape), tuple(cur.lora_B.shape)))
        with torch.no_grad():
            cur.lora_A.copy_(v.to(cur.lora_A.device, cur.lora_A.dtype)); cur.lora_B.copy_(B.to(cur.lora_B.device, cur.lora_B.dtype))
        n += 1
    if n == 0:
        raise RuntimeError("适配器里没有 lora_A/lora_B 张量")
    return n


@torch.no_grad()
def merge_lora_(model) -> int:
    """ΔW 就地加进底座权重,并把包装换回原始 Linear。"""
    n = 0
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, LoRALinear):
                child.base.weight.add_((child.lora_B @ child.lora_A) * child.scaling)
                setattr(mod, cname, child.base)
                n += 1
    return n


# ------------------------------------------------------------------------------------- 检查点
FORMAT = "pte-2"     # pte-1(逐投影布局)读取时自动合成


def save_checkpoint(model: PTEModel, path: str, **extra) -> None:
    torch.save(dict(format=FORMAT, config=model.cfg.to_dict(),
                    state_dict={k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()},
                    **extra), path)


def load_checkpoint(path: str, device="cpu", dtype=torch.bfloat16, **overrides) -> tuple[PTEModel, PTEConfig]:
    """读取 PTE 检查点或旧原生检查点(自动转换),overrides 覆盖配置字段(如 window、attention)。"""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("format") == FORMAT:
        cfg, sd = PTEConfig.from_dict(ck["config"]), ck["state_dict"]
    elif ck.get("format") == "pte-1":
        cfg = PTEConfig.from_dict(ck["config"]); sd = fuse_state_dict(ck["state_dict"], cfg.n_layers)
    else:
        from .convert import legacy_native
        cfg, sd = legacy_native(ck)
    for k, v in overrides.items():
        if k not in PTEConfig.__dataclass_fields__:
            raise ValueError("PTEConfig 没有字段 %s" % k)
        setattr(cfg, k, v)
    cfg.__post_init__()
    m = PTEModel(cfg, init=False)
    m.load_state_dict(sd, strict=True)
    return m.to(device=device, dtype=dtype), cfg
