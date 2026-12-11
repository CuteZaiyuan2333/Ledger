"""唯一解码入口。

prefill:对提示做一次并行前向,按 Frontier.seed 把存活位置的 K/V 装进槽表;
step:每行前进一个位置,返回 logits 由调用方采样。各行位置独立,可变长。

各层 K/V 槽表 [B, cap+1, Hkv, hd](K 已旋转);末列是哑槽,永不可见,只用来吸收"本步无此项"的定形写入。
layer_rules 中的整层全注意力(full)不走槽表:该层 K/V [B, max_pos, Hkv, hd] 按位置只追加,本步读取位置 ≤ t。
每步分两半:
    主机端 Frontier.plan(t, toks) 按规则算出本步的新槽、被替代的旧槽、释放的槽,连同词元与位置
    打成定形 [B, 6] 一次拷入设备(列:tok, t, new, old, dead0, dead1;缺项指向哑槽);
    设备端 _step_dev() 只读这块缓冲:写 pos/latest → 逐层 q/k/v、k/v 入槽、按可见槽做注意力 → logits
    → 旧槽撤销"最近"、释放槽清空。整段形状固定、不同步主机,默认捕获为 CUDA graph 逐步重放
    (graph=False 走逐算子路径,两条路径逐位一致,见 tests/test_decode_gpu.py)。
权重按地址读取,不复制:LoRA 等就地更新后无需重建解码器。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import _accel, kernel, kernel_cuda
from .model import PTEModel
from .visibility import Frontier

__all__ = ["Decoder"]


def _quant_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, K] 权重 → (int8 [N, K], 每行 fp32 尺度 [N]):每输出通道对称 absmax(W8A16,激活留 bf16/fp32)。"""
    wf = w.detach().float()
    sc = (wf.abs().amax(1) / 127.0).clamp_min_(1e-12)
    return (wf / sc[:, None]).round().clamp_(-127, 127).to(torch.int8).contiguous(), sc.contiguous()


def _quant_rows(x: torch.Tensor, mult: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """[n, Hkv, hd] → (int8 [n, Hkv, hd], 尺度 fp32 [n, Hkv]):每(行, 头)对称 absmax 量化(与核内做法一致);
    mult [hd] 为量化前乘的每通道因子(K 的平滑)。"""
    xf = x.float() if mult is None else x.float() * mult
    amax = xf.abs().amax(-1)
    inv = torch.where(amax > 0, 127.0 / amax, torch.zeros_like(amax))
    return (xf * inv[..., None]).round().clamp_(-127, 127).to(torch.int8), amax / 127.0


class Decoder:
    @staticmethod
    def capacity(rows: list[list[int]], window: int, max_new: int = 0, sink: int = 0) -> int:
        """槽表容量上界:存活位置 ≤ 词元种类数 + 窗口 + 起始位置,续写每步最多新增 1。"""
        return max(len(set(r)) for r in rows) + window + sink + max_new + 1

    def __init__(self, model: PTEModel, B: int, cap: int, max_pos: int = 1 << 17, ns: int | None = None,
                 graph: bool = True, kv_int8: bool = False, fused: bool | None = None, persistent: bool | None = None,
                 w_int8: bool = False, dec_cfg: dict | None = None):
        """kv_int8:K/V 槽表存 int8(每槽每 KV 头一个 fp32 尺度,K 在旋转后量化;K 先按 k_norm 增益做通道平滑、q 乘回同一因子,
        否则增益里的离群通道让逐行 int8 把其余通道压到几个量化级——tests/int8_diag.py 实测 cos 最小 0.88 → 0.997),读带宽减半;
        fused:B=1 时走 CUDA 解码核;缺省 = 满足条件时自动开(A100、head_dim 128、d_model ≤ 3072、QK 归一、无 LoRA、bf16 权重、无全注意力层)。
        persistent:fused 下把一步的全部层放进一次启动(持久核,阶段间网格栅栏);实测 A100 上慢于逐层核(软件栅栏 3 µs × 5/层、
        128 寄存器上限),缺省关,只作实验开关。
        w_int8:CUDA 路径用 int8 权重(每输出通道 fp32 尺度,构造时快照一份,之后权重就地改动不会跟随);
        dec_cfg:Triton 批量注意力核的配置覆盖(bn/warps/stages/i8bf,扫参用)。"""
        assert model.cfg.rope and model.cfg.decay_hl is None, "解码器未实现 rope=False / decay_hl"
        cfg = model.cfg
        rules = tuple(cfg.layer_rules) if cfg.layer_rules is not None else (cfg.attention,) * cfg.n_layers
        assert set(rules) <= {"pte", "full"} and "pte" in rules, "解码器服务 PTE 读取规则,可混入整层全注意力:%s" % (rules,)
        # 全注意力层不走槽表:K/V 按位置只追加(列 = 位置,容量 max_pos),本步可见 = 位置 ≤ t
        self.full = [r == "full" for r in rules]
        assert not (any(self.full) and kv_int8), "全注意力层的 int8 K/V 未实现"
        self.m, self.cfg, self.B, self.cap = model, cfg, B, cap
        self.dev = model.embed.weight.device
        H, Hkv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        dt = torch.bfloat16                                                   # 解码核只吃 bf16
        self.fr = Frontier(B, cap, cfg.window, self.dev, dummy=True)
        nc = self.fr.ncol
        self.kv_int8 = bool(kv_int8)
        kdt = torch.int8 if self.kv_int8 else dt
        self.K = [torch.zeros(B, max_pos if f else nc, Hkv, hd, device=self.dev, dtype=kdt) for f in self.full]
        self.V = [torch.zeros(B, max_pos if f else nc, Hkv, hd, device=self.dev, dtype=kdt) for f in self.full]
        self._posgrid = torch.arange(max_pos, device=self.dev) if any(self.full) else None
        self.Ks = [torch.zeros(B, nc, Hkv, device=self.dev, dtype=torch.float32) for _ in range(cfg.n_layers)] if self.kv_int8 else None
        self.Vs = [torch.zeros(B, nc, Hkv, device=self.dev, dtype=torch.float32) for _ in range(cfg.n_layers)] if self.kv_int8 else None
        if self.kv_int8:                                # K 的通道平滑因子:k_norm 增益按 RoPE 配对取大(对内两维同因子,与旋转可交换)
            self.qm, self.km = [], []
            for layer in model.layers:
                if cfg.qk_norm:
                    g = layer.k_norm.weight.detach().float().abs()
                    gp = torch.maximum(g[:hd // 2], g[hd // 2:]).clamp_min_(1e-3)
                    sm = torch.cat([gp, gp])
                else:
                    sm = torch.ones(hd, device=self.dev)
                self.qm.append(sm.contiguous()); self.km.append((1.0 / sm).contiguous())
        self.scale = hd ** -0.5
        self.rows = torch.arange(B, device=self.dev)
        self.rows2 = self.rows.repeat_interleave(2)
        # 簿记写入用的设备常量(捕获期间不能从主机标量拷贝)
        self._true = torch.ones(B, dtype=torch.bool, device=self.dev)
        self._false = torch.zeros(B, dtype=torch.bool, device=self.dev)
        self._false2 = torch.zeros(2 * B, dtype=torch.bool, device=self.dev)
        self._neg2 = torch.full((2 * B,), -1, dtype=torch.long, device=self.dev)
        self.cos, self.sin = model.rope_tables(max_pos, self.dev)
        # split-K 段数(Triton 批量路径):程序数 ≥ 2·SM,且不少于 6 段。整步实测(bench --ns):B=64 时 1→4-6 段快 13%;
        # B=8 32k 对段数非单调且逐次可复现(bf16 3/4/6 段 = 6.20/6.32/6.19 ms,int8 5.31/5.17/4.90),取 6
        sms = _accel.sms(self.dev) or 8
        self.scratch = kernel.DecodeScratch(B, Hkv, H // Hkv, hd, ns or max(6, min(64, (2 * sms) // (B * Hkv))), self.dev)
        self.qs = torch.empty(B, H, hd, device=self.dev, dtype=dt)          # 归一+旋转+乘 scale 后的 q(融合核输出)
        self.t = None                                   # [B] 主机端各行位置
        # 定形缓冲:主机(锁页)→ 设备,列 = tok, t, new, old, dead0, dead1
        self._host = torch.empty(B, 6, dtype=torch.long, pin_memory=_accel.pin_memory(self.dev))
        self._in = torch.zeros(B, 6, dtype=torch.long, device=self.dev)
        self._logits = torch.empty(B, cfg.vocab_size, device=self.dev, dtype=torch.float32)
        self._copied = _accel.Event()                   # 上一步输入拷贝完成的标记,主机缓冲复用前等待
        self.use_graph = bool(graph) and _accel.graph_available()
        if graph and not self.use_graph:
            _accel.warn_unsupported("设备图捕获", "解码器退回逐算子路径;功能一致,仅少一些启动开销")
        self._graph = None
        # B=1 融合路径
        plain = all(type(l.qkv) is torch.nn.Linear and type(l.o_proj) is torch.nn.Linear and type(l.ffn.gate_up) is torch.nn.Linear
                    and type(l.ffn.down) is torch.nn.Linear for l in model.layers)
        self.dec_cfg = dict(dec_cfg or {})
        can_p = (B == 1 and hd == 128 and cfg.d_model % 512 == 0 and cfg.d_model <= 3072 and cfg.d_ff % 512 == 0 and cfg.d_ff <= 3072
                 and (H * hd) % 512 == 0 and cfg.qk_norm and plain and self.dev.type == "cuda" and (H // Hkv) in (1, 2, 4)
                 and not any(self.full) and model.embed.weight.dtype == torch.bfloat16 and kernel_cuda.load() is not None)
        can = can_p and cfg.d_model == 1024 and cfg.d_ff % 8 == 0
        self.fused = (can or can_p) if fused is None else bool(fused)
        self.persistent = False
        self.w_int8 = bool(w_int8)
        if self.fused:
            assert can or can_p, "融合解码核条件不满足(B=1、A100、head_dim 128、d_model 1024/≤3072、QK 归一、无 LoRA)"
            self._fd = kernel_cuda.FusedDecode(self.dev)
            occ = self._fd.step_blocks(self.w_int8, self.kv_int8, H // Hkv) if can_p else 0
            want_p = False if persistent is None else bool(persistent)     # 持久核实测慢于逐层核(见 CLAUDE.md 第六轮),只作实验开关
            if want_p:
                assert can_p and occ >= 2, "持久核条件不满足(每 SM 常驻块数 %d)" % occ
            self.persistent = want_p
            if not self.persistent:
                assert can, "逐层融合核只支持 d_model 1024"
            self._w8 = []
            if self.w_int8:                                              # 权重 int8 快照(两条 CUDA 路径都用)
                for layer in model.layers:
                    self._w8.append([_quant_weight(w) for w in (layer.qkv.weight, layer.o_proj.weight, layer.ffn.gate_up.weight, layer.ffn.down.weight)])
            self.hbuf = torch.zeros(cfg.d_model, device=self.dev, dtype=dt)
            self.qkvbuf = torch.zeros((H + 2 * Hkv) * hd, device=self.dev, dtype=dt)
            self.obuf = torch.zeros(H * hd, device=self.dev, dtype=dt)
            self.abuf = torch.zeros(cfg.d_ff, device=self.dev, dtype=dt)
            # split-K 段数 = 每 SM 恰好两块(寄存器限 2 块/SM):ncu 实测按"每块 256 槽"切出 224 块 = 1.04 波,SM 活跃仅 58%(尾波)
            self.fns = max(1, min(64, (2 * sms) // Hkv))
            self.part = torch.zeros(Hkv, self.fns, H // Hkv, hd + 2, device=self.dev, dtype=torch.float32)
            self.counter = torch.zeros(Hkv, device=self.dev, dtype=torch.int32)
            if self.persistent:
                self.bar = torch.zeros(16, device=self.dev, dtype=torch.int32)   # 层次化栅栏:8 个组计数 + 顶层计数 + 代号
                rows = []
                for l, layer in enumerate(model.layers):
                    ws = [layer.qkv.weight, layer.o_proj.weight, layer.ffn.gate_up.weight, layer.ffn.down.weight]
                    if self.w_int8:
                        (wqkv, sqkv), (wo, so), (wgu, sgu), (wd, sd) = self._w8[l]
                    else:
                        wqkv, wo, wgu, wd = ws; sqkv = so = sgu = sd = layer.qkv.weight
                    K, V = self.K[l], self.V[l]
                    Ks = self.Ks[l] if self.kv_int8 else K; Vs = self.Vs[l] if self.kv_int8 else V
                    ksm = self.qm[l] if self.kv_int8 else self.cos
                    rows.append([x.data_ptr() for x in (wqkv, sqkv, layer.q_norm.weight, layer.k_norm.weight, wo, so, layer.ffn_norm.weight,
                                                          wgu, sgu, wd, sd, K, V, Ks, Vs, ksm)])
                self.lw = torch.tensor(rows, dtype=torch.int64, device=self.dev)

    PREFILL_TOKENS = 1 << 15     # 一次并行前向最多处理的词元数(行数 × 提示长),多行提示分批前向以控显存(各层 K/V 约 115 KB/词元)

    @torch.no_grad()
    def _seed(self, rows: list[list[int]], which: list[int]) -> torch.Tensor:
        """对 rows 做并行前向(按 PREFILL_TOKENS 分批),把存活位置的 K/V 装进 which 指定的行,
        返回这些行末位的 logits [len(rows), V] fp32。"""
        out = []
        Lp_all = max(len(r) for r in rows)
        per = max(1, self.PREFILL_TOKENS // Lp_all)
        for c0 in range(0, len(rows), per):
            sub, wsub = rows[c0:c0 + per], which[c0:c0 + per]
            P = len(sub); lens = [len(r) for r in sub]; Lp = max(lens)
            ids = torch.tensor([r + [r[-1]] * (Lp - len(r)) for r in sub], device=self.dev)   # 尾垫:复制末词元
            n_types = max(int(torch.unique(ids[i, :lens[i]]).numel()) for i in range(P))
            pairs = self.fr.seed(sub, wsub)                                              # 簿记只依赖词元,先于前向
            sel = [(i, b, torch.tensor([s for s, _ in pairs[i]], device=self.dev), torch.tensor([p for _, p in pairs[i]], device=self.dev))
                   for i, b in enumerate(wsub) if pairs[i]]

            def fill(l, k, v):                                                           # 逐层装填,不累积全层 K/V
                if self.full[l]:                                                         # 全注意力层:整段按位置装入
                    for i, b in enumerate(wsub):
                        self.K[l][b, :lens[i]] = k[i, :lens[i]].to(self.K[l].dtype)
                        self.V[l][b, :lens[i]] = v[i, :lens[i]].to(self.V[l].dtype)
                    return
                for i, b, ss, ps in sel:
                    if self.kv_int8:
                        k8, ks = _quant_rows(k[i, ps], self.km[l]); v8, vs = _quant_rows(v[i, ps])
                        self.K[l][b, ss] = k8; self.Ks[l][b, ss] = ks; self.V[l][b, ss] = v8; self.Vs[l][b, ss] = vs
                    else:
                        self.K[l][b, ss] = k[i, ps].to(self.K[l].dtype)
                        self.V[l][b, ss] = v[i, ps].to(self.V[l].dtype)

            hidden, _ = self.m(ids, n_types=n_types, return_kv=True, hidden_only=True, kv_hook=fill)
            last = torch.tensor(lens, device=self.dev) - 1
            out.append(F.linear(hidden[torch.arange(P, device=self.dev), last], self.m.out_weight()).float())
            for i, b in enumerate(wsub):
                self.t[b] = lens[i]
            del hidden
        return torch.cat(out, 0)

    @torch.no_grad()
    def prefill(self, rows: list[list[int]], rep: int = 1) -> torch.Tensor:
        """rows:P 行提示词元,每行复制 rep 份占 P·rep 行(组采样用),前向只算 P 行。
        返回各行末位的 logits [B, V] fp32。"""
        P = len(rows); assert P * rep == self.B
        self.t = [0] * self.B
        if rep == 1:
            return self._seed(rows, list(range(self.B)))
        logits = self._seed(rows, list(range(0, self.B, rep)))                # 每组第一行前向播种
        for src in range(P):                                                   # 其余复制槽表与簿记
            for b in range(src * rep + 1, (src + 1) * rep):
                self.fr.copy_row(src * rep, b)
                for l in range(self.cfg.n_layers):
                    self.K[l][b].copy_(self.K[l][src * rep]); self.V[l][b].copy_(self.V[l][src * rep])
                    if self.kv_int8:
                        self.Ks[l][b].copy_(self.Ks[l][src * rep]); self.Vs[l][b].copy_(self.Vs[l][src * rep])
                self.t[b] = self.t[src * rep]
        return logits.repeat_interleave(rep, dim=0)

    @torch.no_grad()
    def replace_rows(self, which: list[int], prompts: list[list[int]]) -> torch.Tensor:
        """续批:把行 which 换成新提示(各自清空簿记后重新 prefill),其余行不受影响,已捕获的图照常重放。
        返回新行末位的 logits [len(which), V] fp32。提示须满足 capacity()。"""
        for b in which:
            self.fr.reset_row(b)
        return self._seed(prompts, list(which))

    # ---- 设备端整步:只读 self._in,写 self._logits 与槽表/簿记张量 ----
    @staticmethod
    def _lin(x: torch.Tensor, lin) -> torch.Tensor:
        """线性层:B=1 时走 GEMV(CUDA 的 cuBLAS 对 M=1 的 GEMM 会挑 64 行 tile 的核,读权重慢一倍;
        XPU 上同样走 torch.mv,由 oneDNN 选 GEMV)。"""
        if x.shape[0] == 1 and not hasattr(lin, "lora_A"):
            return torch.mv(lin.weight, x[0]).view(1, -1)
        return lin(x)

    def _step_dev(self) -> None:
        if self.fused:
            return self._step_fused()
        m, cfg, B = self.m, self.cfg, self.B
        H, Hkv, hd, D = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.d_model
        lin = self._lin
        fr, rows, x = self.fr, self.rows, self._in
        tok, t, new, old, dead = x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4:6].reshape(-1)
        fr.pos[rows, new] = t
        fr.latest[rows, new] = self._true
        vis = fr.visible(t)
        visf = (self._posgrid[None, :] <= t[:, None]) if self._posgrid is not None else None   # 全注意力层:位置 ≤ t
        h = m.embed(tok)                                                       # [B, D]
        for l, layer in enumerate(m.layers):
            full = self.full[l]
            qkv = lin(F.rms_norm(h, (D,), None, cfg.rms_eps), layer.qkv).view(B, H + 2 * Hkv, hd)
            q, k, v = qkv[:, :H], qkv[:, H:H + Hkv], qkv[:, H + Hkv:]
            # 一个核完成 q/k 归一、RoPE、q 乘 scale、k/v 入槽(替代逐算子路径的二十余次启动)
            kernel.decode_prepare(q, k, v, layer.q_norm.weight if cfg.qk_norm else None,
                                  layer.k_norm.weight if cfg.qk_norm else None, self.cos, self.sin, t, t if full else new,
                                  self.K[l], self.V[l], self.qs, self.scale, cfg.rms_eps,
                                  self.Ks[l] if self.kv_int8 else None, self.Vs[l] if self.kv_int8 else None,
                                  self.qm[l] if self.kv_int8 else None, self.km[l] if self.kv_int8 else None)
            out = kernel.decode_attention(self.qs, self.K[l], self.V[l], visf if full else vis, self.scale, self.scratch, prescaled=True,
                                          Ks=self.Ks[l] if self.kv_int8 else None, Vs=self.Vs[l] if self.kv_int8 else None, **self.dec_cfg)
            h = h + lin(out.to(h.dtype).view(B, H * hd), layer.o_proj)
            x = layer.ffn_norm(h)
            g, u = lin(x, layer.ffn.gate_up).chunk(2, dim=-1)
            h = h + lin(F.silu(g) * u, layer.ffn.down)
        hf = m.final_norm(h)
        self._logits.copy_((torch.mv(m.out_weight(), hf[0]).view(1, -1) if B == 1 else F.linear(hf, m.out_weight())).float())
        fr.latest[rows, old] = self._false                                      # 同类型旧位置不再是最近位置
        fr.pos[self.rows2, dead] = self._neg2                                   # 释放(哑槽吸收空项)
        fr.latest[self.rows2, dead] = self._false2

    def _step_fused(self) -> None:
        """B=1 CUDA 解码核(pte/csrc/decode.cu)。persistent:一次启动的持久核 step_kernel 完成全部层与首尾簿记;
        否则逐层 qkv_gemv → qk_rope_slot → attn → o_proj+残差 → gate_up+SiLU → down+残差,簿记开始在第 0 层的 qk_rope_slot、
        结束由 book_end 做。嵌入、末归一化与输出头仍用 torch。"""
        m, cfg = self.m, self.cfg
        H, Hkv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        fr, x, fd = self.fr, self._in, self._fd
        in6 = x[0]                                                            # [6] long:tok, t, new, old, dead0, dead1
        self.hbuf.copy_(m.embed.weight.index_select(0, in6[0:1])[0])
        pos, latest = fr.pos[0], fr.latest[0]
        if self.persistent:                                                   # 一次启动:全部层 + 首尾簿记
            self.bar.zero_()
            K0 = self.K[0][0]
            fd.step(self.lw, cfg.n_layers, self.hbuf, self.qkvbuf, self.obuf, self.abuf, self.part, self.counter, self.bar, in6, pos, latest,
                    self.cos, self.sin, H, Hkv, cfg.d_model, cfg.d_ff, K0.stride(0), K0.stride(1), K0.shape[0], self.fns, cfg.window,
                    self.scale, cfg.rms_eps, self.w_int8, self.kv_int8, self.fns * Hkv)
            hf = m.final_norm(self.hbuf)
            self._logits.copy_(torch.mv(m.out_weight(), hf).view(1, -1).float())
            return
        for l, layer in enumerate(m.layers):
            K, V = self.K[l][0], self.V[l][0]
            Ks = self.Ks[l][0] if self.kv_int8 else K; Vs = self.Vs[l][0] if self.kv_int8 else V
            ksm = self.qm[l] if self.kv_int8 else self.cos
            if self.w_int8:
                (wqkv, sqkv), (wo, so), (wgu, sgu), (wd, sd) = self._w8[l]
            else:
                wqkv, wo, wgu, wd = layer.qkv.weight, layer.o_proj.weight, layer.ffn.gate_up.weight, layer.ffn.down.weight; sqkv = so = sgu = sd = None
            fd.qkv_gemv(self.hbuf, wqkv, self.qkvbuf, sqkv)
            fd.qk_rope_slot(self.qkvbuf, layer.q_norm.weight, layer.k_norm.weight, self.cos, self.sin, in6,
                            K, V, Ks, Vs, ksm, self.qs[0], pos, latest, H, Hkv, book=(l == 0), int8=self.kv_int8)
            fd.attn(self.qs[0], K, V, Ks, Vs, pos, latest, in6, self.part, self.counter, self.obuf, Hkv, H // Hkv,
                    K.shape[0], self.fns, cfg.window, self.scale, self.kv_int8)
            fd.gemv_res(self.hbuf, wo, self.obuf, so)
            fd.gateup_silu(self.hbuf, layer.ffn_norm.weight, wgu, self.abuf, sgu)
            fd.gemv_res(self.hbuf, wd, self.abuf, sd)
        hf = m.final_norm(self.hbuf)
        self._logits.copy_(torch.mv(m.out_weight(), hf).view(1, -1).float())
        fd.book_end(in6, pos, latest)

    def _capture(self) -> None:
        """预热三步后捕获整步。预热的写入全部指向哑槽(new/old/dead 均为哑槽),不改变真实状态;
        捕获本身不执行任何算子。"""
        d = self.fr.dummy
        self._in.copy_(torch.tensor([[0, tb, d, d, d, d] for tb in self.t], dtype=torch.long))
        s = _accel.Stream(); s.wait_stream(_accel.current_stream())
        with _accel.stream_context(s):
            for _ in range(3):
                self._step_dev()
        _accel.current_stream().wait_stream(s)
        g = _accel.graph_cls()()
        with _accel.graph_context(g):
            self._step_dev()
        self.fr.pos[:, d] = -1; self.fr.latest[:, d] = False
        self._graph = g

    @torch.no_grad()
    def step(self, toks: list[int]) -> torch.Tensor:
        """各行喂入一个词元,返回下一位置的 logits [B, V] fp32(独立副本)。"""
        assert self.t is not None, "先 prefill"
        new, old, dead = self.fr.plan(self.t, toks)
        d = self.fr.dummy
        rows = [[toks[b], self.t[b], new[b], old[b] if old[b] >= 0 else d,
                 dead[b][0] if len(dead[b]) > 0 else d, dead[b][1] if len(dead[b]) > 1 else d] for b in range(self.B)]
        if self.use_graph and self._graph is None:
            self._capture()
        self._copied.synchronize()
        self._host.copy_(torch.tensor(rows, dtype=torch.long))
        self._in.copy_(self._host, non_blocking=True)
        self._copied.record()
        if self._graph is not None:
            self._graph.replay()
        else:
            self._step_dev()
        self.t = [t + 1 for t in self.t]
        return self._logits.clone()
